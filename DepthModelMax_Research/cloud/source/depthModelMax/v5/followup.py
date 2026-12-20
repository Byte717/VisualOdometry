"""Detached, development-gated follow-up to the original V5 campaign."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import Lock

from ..v4 import gpu
from ..v4.common import FileLock, norm_uuid, sha256_file, v2_claims, v3_claims, write_json
from ..v4.scheduler import child_env
from .config import FRONTIER, STUDENTS, Paths, code_identity, digest
from .followup_data import freeze_final, freeze_internal, internal_sets
from .followup_training import ADAPTATION, PILOT_STEPS, RECIPES
from .recovery_inputs import evidence, read

HOUR = 3600
PREPARATION_HOURS = 3
PILOT_HOURS = 3
FINAL_HOURS = 16
DEFAULT_FINISH = '2026-12-16T17:00:00+00:00'
FINAL_RESERVE_HOURS = 13


def finish_timestamp(value):
    timestamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if timestamp.tzinfo is None:
        raise ValueError('absolute deadline requires a timezone')
    return timestamp.timestamp()


def phase(out, name, **values):
    write_json(out / 'status.json', {'phase': name, 'at': time.time(), **values})
    print(name, values, flush=True)


def prepare(paths, out, hours, adapt_from=None):
    from .data import load_frozen
    from .models import SPECS, verified_checkpoint
    from .tests.test_recovery_stdlib import paired_receipt_smoke

    _, saved, frozen = evidence(paths)
    load_frozen(paths, saved['selection']['data_digest'])
    paired_receipt_smoke()
    plan = read(out / 'protocol.json')
    if plan and (digest(plan['plan']) != plan['digest'] or plan['plan']['source_data'] != saved['selection']['data_digest']):
        raise ValueError('stored follow-up plan changed')
    internal = freeze_internal(frozen)
    entries = {}
    for name in (*STUDENTS.values(), *FRONTIER):
        checkpoint = verified_checkpoint(paths, name)
        entries[name] = {'sha256': SPECS[name].sha256,
                         'companions': {f: sha256_file(checkpoint.parent / f) for f in SPECS[name].hf_extra}}
    window = None
    if adapt_from:
        from .followup_window import ARCHIVES, source_run
        window = source_run(adapt_from, saved['selection']['data_digest'], internal)
        fresh = freeze_final(out, frozen, ARCHIVES, window['prior_test_hashes'])
    else:
        fresh = freeze_final(out, frozen)
    policy = {'source_selection': saved['digest'], 'source_data': saved['selection']['data_digest'],
              'code': code_identity(), 'internal': internal, 'final': fresh, 'checkpoint_identities': entries,
              'train_wall_hours': hours, 'preparation_wall_hours': PREPARATION_HOURS, 'pilot_ceiling_hours': PILOT_HOURS,
              'final_wall_hours': FINAL_HOURS, 'recipes': RECIPES, 'pilot_steps': PILOT_STEPS,
              'final_mode': 'common/unknown', 'final_known_camera_secondary': True,
              'selection': 'paired pilot and separate confirmation against unmodified initialization, pretrained fallback eligible',
              'sampling': 'fixed groups in DIODE and synthetic data; NYU groups are cache blocks',
              'final_source_overlap': 'exact RGB hashes checked against the original V5 manifest; pretraining overlap unknown'}
    if window:
        policy.update(window=window, recipes=ADAPTATION, pilot_steps=512,
                      selection='guarded pretrained-weight adaptation gated on existing development and confirmation; only new archives used for final evaluation')
    if plan and plan['plan'] != policy:
        raise ValueError('preserving a follow-up protocol with different content')
    write_json(out / 'protocol.json', {'plan': policy, 'digest': digest(policy)})


def _fresh_worker(paths, out, kind, name, deadline):
    import torch
    from . import benchmark, data
    from .followup_training import build, evaluate, qualify, train_variant
    from .worker import load_entry

    envelope = read(out / 'protocol.json')
    plan = envelope['plan']
    if digest(plan) != envelope['digest']:
        raise ValueError('follow-up protocol digest mismatch')
    frozen = data.load_frozen(paths, plan['source_data'])
    lock, info = gpu.acquire(paths)
    if lock is None:
        raise RuntimeError('follow-up requires a physical GPU lock')
    began = time.monotonic()
    try:
        device = torch.device('cuda:0')
        if norm_uuid(str(torch.cuda.get_device_properties(device).uuid)) != info['uuid']:
            raise RuntimeError('CUDA device differs from GPU lock')
        torch.set_num_threads(1)
        if kind == 'final':
            from .followup_final import evaluate_final
            return evaluate_final(paths, out, frozen, plan, name, device, info, deadline)
        if kind == 'profile':
            from .followup_final import development_profiles
            return development_profiles(paths, out, frozen, plan, device, info, deadline)
        stop = lambda: time.time() >= deadline
        capacity = name.split('.')[0]
        training = list(internal_sets(frozen, plan, 'train'))
        dev = list(internal_sets(frozen, plan, 'pilot'))
        confirm = list(internal_sets(frozen, plan, 'confirmation'))
        ref_file = out / 'development' / (capacity + '.json')
        reference = read(ref_file)
        if kind == 'pilot' and not reference:
            model = STUDENTS[capacity]
            entry = {'id': f'A.{capacity}', 'kind': 'pretrained', 'model': model, **plan['checkpoint_identities'][model]}
            est = load_entry(paths, entry, device, 'common')
            first, _ = dev[0]
            rgb, _, _ = benchmark.sample(first)
            identity = benchmark.pipeline(est, rgb, None, 'common', device)
            reference = {'pilot': evaluate(est, dev, device, stop), 'confirmation': evaluate(est, confirm, device, stop),
                         'entry': entry}
            del est
            init, _, _ = build(paths, capacity, 'scale', device)
            candidate = benchmark.pipeline(init, rgb, None, 'common', device)
            if (not torch.equal(candidate[1], identity[1]) or not bool(identity[1].any())
                    or not torch.allclose(candidate[0][identity[1]], identity[0][identity[1]], rtol=.002, atol=.001)):
                raise RuntimeError('zero-initialized correction differs from the official base')
            del init, candidate, identity
            write_json(ref_file, reference)
        if not reference:
            raise RuntimeError('no matching pretrained development reference')
        if any(v.get('status') != 'ok' for role in ('pilot', 'confirmation') for v in reference[role].values()):
            # There is no complete paired reference to establish a promotion. Keep the pretrained entry eligible.
            print(f'{capacity}: reference has incomplete development coverage', flush=True)
            return 0
        arguments = (training, dev, reference['pilot'], device, deadline)
        confirmation = (confirm, reference['confirmation'])
        if kind == 'adapt':
            task = read(out / 'window_jobs' / f'{name}.json')
            if capacity != 'vitl' or task['method'] not in ADAPTATION or task['name'] != name:
                raise ValueError('invalid full-window ViT-L job')
            run = out / 'sustained' / name
            if not (run / 'result.json').exists():
                train_variant(paths, run, capacity, task['method'], task['seed'], *arguments, confirm=confirmation,
                              parent=task['parent'], window=task)
        elif kind == 'pilot':
            for method in RECIPES:
                if stop():
                    break
                run = out / 'pilots' / f'{capacity}.{method}.s0'
                if not (run / 'result.json').is_file():
                    result = train_variant(paths, run, capacity, method, 0, *arguments, confirm=confirmation)
                    if result['development'] is not None:
                        print(f'{run.name}: {result["development"]["point"]:+.2%} on pilot', flush=True)
        else:
            task = read(out / 'admitted.json')[capacity + '.sustained']
            if not task['development']['passed'] or not task['confirmation']['passed']:
                raise RuntimeError('sustained optimization requires both development gates')
            method = task['method']
            replica = name.endswith('.replicate')
            run = out / ('pilots' if replica else 'sustained') / (f'{capacity}.{method}.s1' if replica else name)
            if not (run / 'result.json').exists():
                train_variant(paths, run, capacity, method, int(replica), *arguments, confirm=confirmation,
                              parent=None if replica else task['checkpoint'])
        return 0
    finally:
        try:
            file = out / 'accounting' / (kind + '-' + name + '.json')
            previous = read(file, {}).get('gpu_seconds', 0)
            write_json(file, {'worker': name, 'kind': kind, 'gpu': info,
                              'gpu_seconds': previous + time.monotonic() - began})
        finally:
            lock.release()


def schedule(paths, out, kind, jobs, indices, deadline, refill=None):
    """Work stealing across available devices with shared process and GPU locks."""
    from .recovery_env import ADAPTER_DEPS

    queue = list(jobs)
    gate = Lock()

    def device_worker(idx):
        while time.time() < deadline:
            with gate:
                if not queue and refill is None:
                    return
            available = gpu.snapshot([idx])[idx]
            if available['status'] == 'unknown':
                raise RuntimeError(available['reason'])
            claims = {**v2_claims(paths), **v3_claims(paths)}
            if available['status'] != 'free' or idx in claims:
                time.sleep(15)
                continue
            with gate:
                name = queue.pop(0) if queue else refill() if refill is not None else None
                if name is None:
                    return
            env = child_env(paths, idx, available['uuid'])
            env.update(CUDA_VISIBLE_DEVICES='GPU-' + available['uuid'], PYTHONDONTWRITEBYTECODE='1', WANDB_MODE='disabled')
            python = paths.python
            if kind == 'final' and name in ADAPTER_DEPS:
                python = paths.runs / '_v5_recovery' / 'envs' / name / 'bin/python'
            log = out / 'logs' / f'{kind}-{name}.log'
            attempts_file = out / 'attempts' / f'{kind}-{name}.json'
            attempts = read(attempts_file, {'runs': 0})
            if attempts.get('succeeded') or attempts['runs'] >= 2:
                continue
            attempts['runs'] += 1
            write_json(attempts_file, attempts)
            print(f'{kind} {name} on GPU {idx}. Log {log}', flush=True)
            cmd = [str(python), '-m', 'depthModelMax.v5.followup', '--output', str(out), '--worker',
                   kind, name, '--deadline', str(deadline)]
            with log.open('a') as stream:
                try:
                    rc = subprocess.call(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                         timeout=max(1., deadline - time.time()) + 30)
                except subprocess.TimeoutExpired:
                    rc = 75
            if rc == 6:
                attempts['runs'] -= 1
                write_json(attempts_file, attempts)
                with gate:
                    queue.insert(0, name)
                time.sleep(5)
            elif rc:
                write_json(out / 'failures' / f'{kind}-{name}.json', {'exit': rc, 'log': str(log)})
                if attempts['runs'] < 2 and time.time() + 30 < deadline:
                    with gate:
                        queue.append(name)
                    time.sleep(15)
            else:
                write_json(attempts_file, {**attempts, 'succeeded': True})
    (out / 'logs').mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(indices)) as pool:
        list(pool.map(device_worker, indices))
    for name in queue:
        write_json(out / 'failures' / f'{kind}-{name}.json', {'reason': 'phase ceiling reached before GPU assignment'})


def select(paths, out, protocol):
    from .statistics import score

    roster, finalists = {}, []
    for capacity, model in STUDENTS.items():
        ref = read(out / 'development' / (capacity + '.json'), {})
        entry = {'id': f'A.{capacity}', 'kind': 'pretrained', 'model': model,
                 **protocol['plan']['checkpoint_identities'][model]}
        roster[entry['id']] = entry
        values = ref.get('confirmation', {})
        finalists.append((score(values, tuple(values)) if values else None, entry['id']))
    results = [read(p) for sub in ('pilots', 'sustained') for p in sorted((out / sub).glob('*/result.json'))]
    if window := protocol['plan'].get('window'):
        from .followup_window import shortlist
        results = shortlist(out, results)
        calibration = window['calibration']
        calibrated = {**calibration, 'id': 'V5-calibration-reference'}
        roster[calibrated['id']] = calibrated
        values = read(Path(window['run']) / 'pilots' / calibration['id'] / 'confirmation.json')
        finalists.append((score(values, tuple(values)), calibrated['id']))
    for result in results:
        folder = out / ('sustained' if result.get('window') or result['name'].endswith('.sustained') else 'pilots') / result['name']
        file = Path(result['checkpoint']) if result['checkpoint'] else folder / 'latest.pt'
        if not file.is_file():
            continue
        name = result['name']
        roster[name] = {'id': name, 'kind': 'guarded', 'capacity': result['capacity'], 'method': result['method'],
                        'checkpoint': str(file), 'sha256': sha256_file(file), 'seed': result['seed'],
                        'step': result['selected_step'] if result['checkpoint'] else result['latest_validated_step']}
        if result['confirmation'] and result['confirmation']['passed']:
            values = read(folder / 'confirmation.json')
            finalists.append((score(values, tuple(values)), name))
    for name in FRONTIER:
        roster[name] = {'id': name, 'kind': 'frontier', 'model': name,
                        **protocol['plan']['checkpoint_identities'][name]}
    target = paths.runs / '_v4' / 'exports' / 'accuracy_A1'
    if (target / 'model.pt').is_file():
        roster['V4-A1'] = {'id': 'V4-A1', 'kind': 'a1', 'directory': str(target),
                           'sha256': sha256_file(target / 'model.pt')}
    scored = [(s, n) for s, n in finalists if s is not None]
    # A missing reference leaves the official pretrained capacity eligible as a fallback.
    chosen = min(scored)[1] if scored else 'A.vitl'
    selected = {'protocol': protocol['digest'], 'selection_source': 'untouched confirmation cohort',
                'accuracy': chosen, 'eligible': dict((name, val) for val, name in finalists), 'roster': roster}
    if window:
        adapted = [(val, name) for val, name in scored if roster[name].get('method') in ADAPTATION]
        selected['pretrained_weight_adaptation'] = min(adapted)[1] if adapted else None
    return {'selection': selected, 'digest': digest(selected)}


def run(paths, out, indices, hours, finish_by=None, adapt_from=None):
    from .followup_final import summarize

    recovery = paths.runs / '_v5_recovery'
    recovered = read(recovery / 'recovery_status.json', {})
    official = ('da3_metric_large', 'unidepth_v2_vitl14', 'metric3d_v2_vit_large')
    if (not recovered.get('counts') or recovered['counts'].get('missing')
            or any(not (recovery / 'parity' / (name + '.json')).is_file() for name in official)):
        raise RuntimeError('waiting for the complete V5 recovery receipts before follow-up preparation')
    timeline_path = out / 'timeline.json'
    timeline = read(timeline_path, {'started': time.time()})
    if finish_by is not None:
        if timeline.setdefault('finish_by', finish_by) != finish_by:
            raise ValueError('the persisted absolute deadline is immutable')
    finish = timeline.get('finish_by', float('inf'))
    began = timeline['started']
    write_json(timeline_path, timeline)
    protocol = read(out / 'protocol.json')
    if not protocol:
        phase(out, 'preparation', started=began)
        remaining = min(began + PREPARATION_HOURS * HOUR, finish - FINAL_RESERVE_HOURS * HOUR) - time.time()
        if remaining <= 0:
            raise InterruptedError('preparation allowance exhausted')
        cmd = [str(paths.python), '-m', 'depthModelMax.v5.followup', '--output', str(out), '--prepare', '--hours', str(hours)]
        if adapt_from:
            cmd.extend(('--adapt-from', str(adapt_from)))
        subprocess.run(cmd, timeout=remaining, check=True)
        protocol = read(out / 'protocol.json')
    if (digest(protocol['plan']) != protocol['digest'] or protocol['plan']['code'] != code_identity()
            or protocol['plan']['train_wall_hours'] != hours):
        raise ValueError('the frozen follow-up protocol or its implementation changed')
    trained_began = timeline.setdefault('training_started', time.time())
    write_json(timeline_path, timeline)
    train_deadline = min(trained_began + hours * HOUR, finish - FINAL_RESERVE_HOURS * HOUR)
    final_deadline = finish - 600
    frozen_path = out / 'selection.json'
    measured = read(frozen_path)
    if measured is None:
        if protocol['plan'].get('window'):
            from .followup_window import next_window, reuse_development, wait_for_existing
            reuse_development(out, protocol)
            wait_for_existing(out, protocol['plan'], train_deadline, phase)
            phase(out, 'sustained training', recipe='guarded ViT-L pretrained-weight adaptation', deadline=train_deadline)
            queued = [p.stem for p in sorted((out / 'window_jobs').glob('*.json'))
                      if not (out / 'sustained' / p.stem / 'result.json').exists()]
            schedule(paths, out, 'adapt', queued, indices, train_deadline,
                     refill=lambda: next_window(out, protocol['plan'], train_deadline))
        else:
            pilot_deadline = min(train_deadline, trained_began + PILOT_HOURS * HOUR)
            phase(out, 'short GPU pilots', deadline=pilot_deadline, train_deadline=train_deadline, finish_by=timeline.get('finish_by'))
            schedule(paths, out, 'pilot', STUDENTS, indices, pilot_deadline)
            admitted = {}
            for capacity in STUDENTS:
                results = [read(path) for path in sorted((out / 'pilots').glob(f'{capacity}.*.s0/result.json'))]
                good = [r for r in results if r['development'] and r['confirmation']
                        and r['development']['passed'] and r['confirmation']['passed']]
                if good:
                    admitted[capacity + '.sustained'] = min(good, key=lambda row: (row['development']['point'], row['name']))
            write_json(out / 'admitted.json', admitted)
            if admitted:
                phase(out, 'sustained training', admitted=list(admitted), deadline=train_deadline)
                jobs = [*admitted, *(c.replace('.sustained', '.replicate') for c in admitted)]
                schedule(paths, out, 'sustain', jobs, indices, train_deadline)
            else:
                phase(out, 'retained pretrained fallback', sustained_jobs=0)
        measured = select(paths, out, protocol)
        write_json(out / 'provisional_selection.json', measured)
        profiling_deadline = min(final_deadline, time.time() + 900)
        if time.time() < profiling_deadline:
            phase(out, 'development inference profiling', deadline=profiling_deadline)
            schedule(paths, out, 'profile', ['selection'], indices, profiling_deadline)
        proof = read(out / 'development_profiles.json', {})
        selection = measured['selection']
        best = selection['eligible'][selection['accuracy']]
        within_margin = [name for name, value in selection['eligible'].items()
                         if value is not None and best is not None and value <= 1.05 * best]
        valid_profiles = {name: p['latency_ms_median'] for name, p in proof.get('models', {}).items()
                          if name in within_margin and p.get('status') == 'ok'}
        selection['efficiency'] = min(valid_profiles, key=lambda n: (valid_profiles[n], n)) if valid_profiles else None
        measured = {'selection': selection, 'digest': digest(selection)}
        write_json(frozen_path, measured)
    elif digest(measured['selection']) != measured['digest'] or measured['selection']['protocol'] != protocol['digest']:
        raise ValueError('the frozen selection no longer matches the follow-up protocol')
    final_began = timeline.setdefault('final_started', time.time())
    write_json(timeline_path, timeline)
    phase(out, 'reserved final evaluation', selection=measured['selection']['accuracy'], finish_by=timeline.get('finish_by'))
    schedule(paths, out, 'final', measured['selection']['roster'], indices, min(final_began + FINAL_HOURS * HOUR, final_deadline))
    result = summarize(out, protocol, measured, began, trained_began, final_began)
    phase(out, 'finished' if result == 0 else 'finished with incomplete coverage', report=str(out / 'REPORT.md'))
    return result


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--hours', type=int, choices=(60,), default=60, help='training wall-clock budget')
    parser.add_argument('--finish-by', default=DEFAULT_FINISH, help='absolute completion deadline in ISO 8601')
    parser.add_argument('--adapt-from', type=Path, help='verified calibration run for a separate full training window')
    parser.add_argument('--prepare', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--worker', nargs=2, help=argparse.SUPPRESS)
    parser.add_argument('--deadline', type=float, help=argparse.SUPPRESS)
    args = parser.parse_args(argv[1:argc])
    if sys.platform != 'linux':
        parser.error('follow-up runs on Lambda')
    paths = Paths()
    out = args.output.resolve()
    prior = args.adapt_from.resolve() if args.adapt_from else None
    if prior and (out.is_relative_to(prior) or prior.is_relative_to(out)):
        parser.error('the new adaptation directory must be separate from its calibration initialization')
    protected = [(paths.runs / name).resolve() for name in ('_v4', '_v5', '_v5_recovery')]
    if any(out.is_relative_to(root) or root.is_relative_to(out) for root in protected):
        parser.error('use a separate follow-up run directory')
    out.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        prepare(paths, out, args.hours, prior)
        return 0
    if args.worker:
        try:
            return _fresh_worker(paths, out, *args.worker, args.deadline)
        except gpu.GpuBusy:
            return 6
    indices = tuple(int(g) for g in args.gpus.split(','))
    if not indices or min(indices) < 0 or len(set(indices)) != len(indices):
        parser.error('expected unique physical GPU indices')
    lock = FileLock(out / 'controller.lock')
    if not lock.acquire():
        raise RuntimeError('follow-up controller already running')
    try:
        write_json(out / 'supervisor.json', {'pid': os.getpid(), 'session': os.getsid(0), 'started': time.time(),
                                             'finish_by': args.finish_by, 'gpus': indices})
        return run(paths, out, indices, args.hours, finish_timestamp(args.finish_by), prior)
    finally:
        lock.release()


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
