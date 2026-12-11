"""Detach V5 preparation/training and monitor the persisted campaign."""
from __future__ import annotations

import argparse
import fcntl
import os
import subprocess
import sys
import time
import traceback

from ..v4 import launch as v4_launch, scheduler as v4_scheduler
from ..v4.common import REPO, now, read_json, tail_jsonl, tail_text, write_json, write_text
from .config import HOURS, Paths, code_identity, digest


def _valid_gpus(value):
    try:
        indices = tuple(int(x.strip()) for x in value.split(','))
    except ValueError as error:
        raise argparse.ArgumentTypeError('use comma-separated GPU indices, e.g. 0,1') from error
    if not indices or any(x < 0 for x in indices) or len(set(indices)) != len(indices):
        raise argparse.ArgumentTypeError('GPU indices must be distinct and nonnegative')
    return indices


def _read_state(paths):
    state = read_json(paths.campaign)
    if state is None and paths.campaign.exists():
        raise RuntimeError(f'campaign state is unreadable: {paths.campaign}')
    return state


def launch(paths, options):
    if sys.platform != 'linux':
        raise RuntimeError('V5 preparation and training require Linux CUDA')
    state = _read_state(paths)
    if state and options.hours is not None and options.hours != state['plan']['duration_hours']:
        raise RuntimeError(f"existing campaign has a fixed {state['plan']['duration_hours']}h budget")
    if v4_launch.lock_is_held(paths.lock):
        print('V5 campaign is already running. Inspect it with ./scripts/monitor_v5.sh')
        return 0
    resume_final = getattr(options, 'resume_final', False)
    if resume_final:
        if v4_launch.lock_is_held(v4_launch.bootstrap_lock(paths)):
            print('V5 launcher is already active. Inspect it with ./scripts/monitor_v5.sh')
            return 0
        if not state or state['stage'] != 'final evaluation' or state['phase'] not in ('failed', 'incomplete', 'stopped'):
            raise RuntimeError('--resume-final requires a stopped campaign at final evaluation')
    elif options.command == 'start' and state and state['phase'] in ('complete', 'failed', 'incomplete'):
        print(f"V5 is {state['phase']}: {state.get('abort_reason', '')}\nResults: {paths.paper}")
        return 0 if state['phase'] == 'complete' else 1
    if options.command == 'prepare' and v4_launch.lock_is_held(v4_launch.bootstrap_lock(paths)):
        print('V5 preparation is already in progress. Inspect it with ./scripts/monitor_v5.sh')
        return 0
    paths.state.mkdir(parents=True, exist_ok=True)
    if not v4_launch.lock_is_held(v4_launch.bootstrap_lock(paths)):
        v4_launch.bootstrap_status(paths, 'queued', f'Detached V5 {options.command} requested.')
    cmd = [v4_scheduler.python_exe(paths), '-m', 'depthModelMax.v5.launch', '_bootstrap', options.command,
           '--max-download-gib', str(options.max_download_gib)]
    if options.hours is not None:
        cmd += ['--hours', str(options.hours)]
    if options.gpus is not None:
        cmd += ['--gpus', ','.join(map(str, options.gpus))]
    if options.no_optional_baselines:
        cmd += ['--no-optional-baselines']
    if resume_final:
        cmd += ['--resume-final']
    env = {**os.environ, 'MAX_HOME': str(paths.home), 'MAX_VENV': str(paths.venv), 'MAX_RUNS': str(paths.runs),
           'MAX_DATA': str(paths.data), 'HF_HOME': str(paths.hf), 'TORCH_HOME': str(paths.torch_home),
           'PYTHONUNBUFFERED': '1', 'HF_HUB_DISABLE_TELEMETRY': '1'}
    env.pop('HF_HUB_OFFLINE', None)
    env.pop('TRANSFORMERS_OFFLINE', None)
    log_path = paths.state / 'bootstrap.log'
    with log_path.open('ab') as log:
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    action = 'final evaluation recovery' if resume_final else options.command
    print(f'V5 {action} queued in a detached session (pid {proc.pid}).')
    print(f'Log: {log_path}\nReconnect and run ./scripts/monitor_v5.sh')
    return 0


def _bootstrap(paths, options):
    if sys.platform != 'linux':
        raise RuntimeError('V5 preparation requires Linux')
    from . import preflight, scheduler
    lock_path = v4_launch.bootstrap_lock(paths)
    # A training request issued during prepare waits here in its own session, then uses its receipt.
    with lock_path.open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        state = _read_state(paths)
        if v4_launch.lock_is_held(paths.lock):
            print('V5 already running', flush=True)
            return 0
        if (paths.requests / 'stop').exists():
            (paths.requests / 'stop').unlink()
            preflight.phase(paths, 'stopped', 'A stop was requested before this launcher acquired the lock.')
            return 0
        if state and state['phase'] in ('complete', 'failed', 'incomplete') and not options.resume_final:
            return 0 if state['phase'] == 'complete' else 1
        indices = options.gpus or tuple(state['plan']['gpu_indices'] if state else (0, 1))
        hours = options.hours or (state['plan']['duration_hours'] if state else 72)
        if state and (tuple(state['plan']['gpu_indices']) != indices or state['plan']['duration_hours'] != hours):
            raise RuntimeError('resume requires the original campaign duration and GPU list')
        if state and options.mode == 'prepare':
            preflight.phase(paths, 'prepared', 'The existing campaign owns the frozen data and preflight records.')
            return 0
        try:
            if options.resume_final and (not state or not paths.python.is_file()):
                raise RuntimeError('final recovery requires the original campaign state and CUDA environment')
            if not paths.python.exists():
                preflight.phase(paths, 'preparing dependencies', 'Creating the existing project’s standard CUDA environment.')
                subprocess.run([sys.executable, '-m', 'depthModelMax.v2.cli', 'setup', '--cpu'], cwd=REPO, check=True)
                # Release this descriptor by exec. The new bootstrap rechecks the original state under the lock.
                args = [str(paths.python), '-m', 'depthModelMax.v5.launch', '_bootstrap', options.mode,
                        '--hours', str(hours), '--gpus', ','.join(map(str, indices)), '--max-download-gib', str(options.max_download_gib)]
                if options.no_optional_baselines:
                    args += ['--no-optional-baselines']
                os.execv(str(paths.python), args)
            if state:
                prepared = read_json(paths.prepared)
                code = code_identity()
                training_code = state['plan']['code_digest']
                expected_code = training_code
                if state.get('final_recoveries') and state['stage'] in ('final evaluation', 'writing paper artifacts'):
                    expected_code = state['final_recoveries'][-1]['code_digest']
                if (not prepared or not prepared.get('passed') or prepared.get('code_digest') != training_code
                        or (not options.resume_final and code != expected_code)
                        or prepared.get('data_digest') != state['plan']['data_digest']
                        or state['plan']['research_protocol_digest'] != prepared.get('research_protocol_digest')
                        or not preflight.protocol_matches(paths, prepared) or digest(state['plan']) != state['plan_digest']):
                    raise RuntimeError('existing campaign code, prepared data or frozen plan differs from the saved records')
                from .data import load_frozen
                load_frozen(paths, prepared['data_digest'])
                if prepared['hardware'] != preflight.hardware_identity(indices) or prepared['software'] != preflight.software_identity():
                    raise RuntimeError('existing campaign GPU or software identity changed')
            else:
                optional = not options.no_optional_baselines
                prepared = preflight.ready(paths, indices, optional)
                if prepared is None:
                    prepared = preflight.prepare(paths, indices, options.max_download_gib, optional)
            if not options.resume_final:
                preflight.phase(paths, 'prepared', 'V5 dataset, model, optimizer, checkpoint and resume preflight passed.')
            if options.mode == 'prepare':
                return 0
            if (paths.requests / 'stop').exists():
                raise InterruptedError('start cancelled before campaign dispatch')
            if options.resume_final:
                scheduler.resume_final(paths, state, time.time(), code)
            elif state:
                state['phase'] = 'running'
            else:
                state = scheduler.create(paths, prepared, hours, indices)
            write_json(paths.campaign, state)
            message = ('V5 final evaluation resumed from the frozen selection under the original deadline.'
                       if state.get('final_recoveries') else f'V5 campaign running with an authorized {hours}-hour wall-clock budget.')
            preflight.phase(paths, 'running', message)
            # The detached launcher can replace an abruptly terminated supervisor. V4's
            # process receipts distinguish still-running workers from interrupted work.
            for attempt in range(3):
                proc = subprocess.Popen([str(paths.python), '-m', 'depthModelMax.v5.scheduler'], cwd=REPO,
                                        stdin=subprocess.DEVNULL, start_new_session=True)
                rc = proc.wait()
                current = _read_state(paths)
                if rc >= 0 or not current or current['phase'] != 'running':
                    return rc if rc >= 0 else 1
                if time.time() >= current['deadline_ts']:
                    break
                preflight.phase(paths, 'recovering supervisor', f'Supervisor exited with signal {-rc}; recovering saved jobs.')
                time.sleep(2 ** attempt)
            preflight.phase(paths, 'failed', 'Supervisor could not be recovered automatically. The original deadline and job records are saved.')
            return 1
        except Exception as error:
            traceback.print_exc()
            stopped = isinstance(error, InterruptedError)
            if stopped:
                (paths.requests / 'stop').unlink(missing_ok=True)
            preflight.phase(paths, 'stopped' if stopped else 'failed', f'{type(error).__name__}: {error}')
            return 0 if stopped else 1


def status_text(paths):
    state = read_json(paths.campaign) or {}
    boot = read_json(paths.state / 'bootstrap.json') or {}
    lines = ['DepthModelMax V5']
    stale_running = boot.get('phase') == 'running' and state.get('phase') in ('complete', 'failed', 'incomplete', 'stopped')
    if boot and not stale_running:
        lines.append(f'[{boot.get("phase", "?")}] {boot.get("message", "")}')
    elif not boot:
        lines.append('Start preparation with ./scripts/prepare_v5.sh or start training with ./scripts/train_v5.sh.')
    if (paths.requests / 'stop').exists():
        lines.append('Stop requested.')
    if state:
        live = v4_launch.lock_is_held(paths.lock)
        pending = sum(job['state'] == 'queued' for job in state['jobs'].values())
        done = sum(job['state'] in ('done', 'failed', 'skipped', 'cancelled') for job in state['jobs'].values())
        remaining = max(0., (state['deadline_ts'] - time.time()) / 3600)
        lines.append(f'{state["phase"]} | {state["stage"]} | {remaining:.1f}h remaining | {done} finished, {pending} queued')
        if state['phase'] == 'running' and state.get('identity_uncertain_since'):
            lines.append('Checking worker process identity: ' + ', '.join(state['identity_uncertain_since']))
        if state['phase'] == 'running' and not live:
            lines.append('Supervisor exited. Rerun ./scripts/train_v5.sh to adopt live workers and resume under the saved deadline.')
        for index, device in state['gpus'].items():
            job_label = device.get('job')
            label = job_label or device.get('reason') or 'waiting'
            lines.append(f'GPU {index}  {label}')
            if job_label:
                job = state['jobs'][job_label]
                directory = paths.job(job_label.replace(':', '_'))
                info = read_json(directory / 'status.json') or {}
                if info.get('step') is not None:
                    total = f'/{info["total_steps"]}' if info.get('total_steps') else ''
                    lines.append(f'   step {info["step"]}{total}  images {info.get("images", 0)}  {info.get("state", "")}')
                    measured = next((row for row in reversed(tail_jsonl(directory / 'metrics.jsonl', 10)) if row.get('kind') == 'val'), None)
                    if measured and measured.get('score') is not None:
                        lines.append(f'   validation AbsRel score {measured["score"]:.4f}')
                lines.extend('   ' + line[:230] for line in tail_text(directory / f'attempt{job["attempts"]}.log', 2))
        for job in list(state['jobs'].values())[-80:]:
            if job['state'] in ('failed', 'skipped', 'cancelled'):
                lines.append(f'{job["state"]} {job["id"]}: {job.get("note", "")}')
        if state.get('abort_reason'):
            lines.append(f'Reason: {state["abort_reason"]}')
        if state.get('paper'):
            lines.append(f'Paper package: {paths.paper}')
    if not state or boot.get('phase') == 'failed':
        lines.extend(tail_text(paths.state / 'bootstrap.log', 9))
    return '\n'.join(lines)


def monitor(paths, once, interval):
    try:
        while True:
            if sys.stdout.isatty() and not once:
                print('\033[H\033[2J', end='')
            print(status_text(paths), flush=True)
            if once:
                return 0
            time.sleep(interval)
    except KeyboardInterrupt:
        return 0


def _arguments(parser, default_hours=None):
    parser.add_argument('--hours', type=int, choices=HOURS, default=default_hours)
    parser.add_argument('--gpus', type=_valid_gpus)
    parser.add_argument('--max-download-gib', type=int, default=160)
    parser.add_argument('--no-optional-baselines', action='store_true')


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    _arguments(sub.add_parser('prepare'))
    start = sub.add_parser('start')
    _arguments(start)
    start.add_argument('--resume-final', action='store_true', help='recover final evaluation from a stopped campaign')
    boot = sub.add_parser('_bootstrap', help=argparse.SUPPRESS)
    boot.add_argument('mode', choices=('prepare', 'start'))
    _arguments(boot)
    boot.add_argument('--resume-final', action='store_true')
    watch = sub.add_parser('monitor')
    watch.add_argument('--once', action='store_true')
    watch.add_argument('--interval', type=float, default=5.)
    sub.add_parser('stop')
    args = parser.parse_args(argv[1:argc])
    if args.command == '_bootstrap' and args.resume_final and args.mode != 'start':
        parser.error('--resume-final requires start mode')
    paths = Paths()
    try:
        if args.command == 'monitor':
            if not .5 <= args.interval <= 60.:
                raise ValueError('monitor interval must be between 0.5 and 60 seconds')
            return monitor(paths, args.once, args.interval)
        if args.command == 'stop':
            if sys.platform != 'linux':
                raise RuntimeError('stop must be run on the campaign host')
            if v4_launch.lock_is_held(v4_launch.bootstrap_lock(paths)) or v4_launch.lock_is_held(paths.lock):
                write_text(paths.requests / 'stop', f'{now()}\n')
                print('V5 stop requested. Watch ./scripts/monitor_v5.sh for shutdown.')
            else:
                print('V5 has no active launcher or supervisor.')
            return 0
        if args.max_download_gib <= 0:
            raise ValueError('download limit must be positive')
        return _bootstrap(paths, args) if args.command == '_bootstrap' else launch(paths, args)
    except (OSError, ValueError, RuntimeError) as error:
        print(f'V5: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
