"""Read-only terminal dashboard for the V5 follow-up."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import select
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

STAGES = (
    ('Prepare', ('preparation',)),
    ('Pilot', ('short GPU pilots', 'waiting for previous final evaluation')),
    ('Train', ('sustained training', 'retained pretrained fallback')),
    ('Profile', ('development inference profiling',)),
    ('Evaluate', ('reserved final evaluation',)),
    ('Report', ('finished', 'finished with incomplete coverage')),
)
SPINNER = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'
STYLES = {'head': '1;37', 'accent': '1;36', 'good': '1;32', 'warn': '1;33', 'bad': '1;31', 'muted': '2;37'}
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
LAUNCH = re.compile(r'^(pilot|sustain|adapt|profile|final) (\S+) on GPU (\d+)\b')
EVAL = re.compile(r'^(\S+) (?:common|native)/(?:known|unknown): (\d+)/(\d+)')
EXCEPTION = re.compile(r'(?:^Traceback\b|\b[A-Za-z]+Error:|exited [1-9]|\bfail(?:ed|ure)\b)', re.I)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def tail(path, limit=24576):
    try:
        with path.open('rb') as stream:
            size = stream.seek(0, 2)
            offset = max(0, size - limit)
            stream.seek(offset)
            if offset:
                stream.readline()
            return stream.read().decode('utf-8', errors='replace').splitlines()
    except OSError:
        return []


def clean(value):
    return ''.join(c for c in ANSI.sub('', str(value)) if c.isprintable())


def age(path, now):
    try:
        return max(0, now - path.stat().st_mtime)
    except OSError:
        return None


def duration(seconds):
    if seconds is None:
        return '—'
    hours, remainder = divmod(max(0, int(seconds)), 3600)
    minutes, secs = divmod(remainder, 60)
    return f'{hours:d}h {minutes:02d}m' if hours else f'{minutes:d}m {secs:02d}s'


def clock(ts):
    return datetime.fromtimestamp(ts).astimezone().strftime('%a %H:%M %Z') if ts else '—'


def bar(used, total, count=13):
    if not total:
        return '░' * count
    filled = min(count, max(0, round(count * used / total)))
    return '━' * filled + '─' * (count - filled)


def run_command(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=2, check=True)
        return result.stdout
    except (OSError, subprocess.SubprocessError):
        return ''


def gpu_inventory():
    fields = 'index,name,utilization.gpu,memory.used,memory.total,temperature.gpu'
    rows = run_command(['nvidia-smi', '--query-gpu=' + fields, '--format=csv,noheader,nounits'])
    records = {}
    for row in csv.reader(rows.splitlines(), skipinitialspace=True):
        try:
            index, name, load, memory, capacity, temp = row
            records[int(index)] = (name.removeprefix('NVIDIA GeForce '), int(load), int(memory), int(capacity), temp)
        except ValueError:
            continue
    return records


def controller_workers(supervisor):
    pid = supervisor.get('pid')
    session = supervisor.get('session')
    if not isinstance(pid, int) or not isinstance(session, int):
        return False, []
    try:
        if os.getsid(pid) != session:
            return False, []
        command = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        if b'depthModelMax.v5.followup' not in command or b'--worker' in command:
            return False, []
    except OSError:
        return False, []
    workers = []
    for line in run_command(['ps', '-ww', '--ppid', str(pid), '-o', 'pid=,args=']).splitlines():
        parts = line.strip().split()
        if '--worker' in parts:
            at = parts.index('--worker')
            if at + 2 < len(parts):
                workers.append((parts[at + 1], parts[at + 2], parts[0]))
    return True, workers


def training_log(root, kind, job, admitted):
    if kind == 'pilot':
        files = list((root / 'pilots').glob(f'{job}.*.s0/training.jsonl'))
        return min(files, key=lambda p: age(p, time.time()) or 0) if files else None
    if kind == 'sustain' and job.endswith('.replicate'):
        capacity = job.split('.')[0]
        method = admitted.get(f'{capacity}.sustained', {}).get('method')
        return root / 'pilots' / f'{capacity}.{method}.s1' / 'training.jsonl' if method else None
    if kind in ('sustain', 'adapt'):
        return root / 'sustained' / job / 'training.jsonl'
    return None


def training_status(log, target, now):
    items = []
    for line in tail(log):
        try:
            items.append(json.loads(line))
        except ValueError:
            continue
    if not items:
        return ''
    last = items[-1]
    steps = [row for row in items if row.get('kind') == 'train']
    gate = next((row.get('gate', {}) for row in reversed(items) if row.get('kind') == 'validation'), {})
    step = last.get('step', 0)
    progress = f'{bar(step, target, 10)} {step}/{target}' if target else f'step {step:,}'
    last_train = steps[-1] if steps else {}
    details = [progress]
    if (loss := last_train.get('mean_loss')) is not None:
        details.append(f'loss {loss:.3f}')
    if len(steps) >= 2:
        elapsed = steps[-1]['t'] - steps[-2]['t']
        if elapsed > 0:
            details.append(f'{(steps[-1]["step"] - steps[-2]["step"]) / elapsed:.1f} steps/s')
    if (point := gate.get('point')) is not None:
        details.append(f'dev AbsRel {point:+.1%} {"PASS" if gate.get("passed") else "HOLD"}')
    if (logged := age(log, now)) is not None:
        details.append(f'{int(logged)}s ago')
    return '  ·  '.join(details)


def worker_status(log, job, domains):
    for line in reversed(tail(log)[-25:]):
        line = clean(line)
        if match := EVAL.match(line):
            domain, done, total = match.groups()
            label = domain.removesuffix('_reserved').upper()
            return f'{label}  {bar(int(done), int(total), 10)} {done}/{total} images'
        parts = line.split()
        if len(parts) == 3 and parts[0] == job and parts[1] in ('unknown', 'known') and parts[2] in domains:
            label = parts[2].removesuffix('_reserved').upper()
            return f'{label}  ·  {parts[1]} camera  ·  starting'
        if line.startswith('Validating '):
            return line
        if line.startswith('{"shape":'):
            try:
                output = json.loads(line)
            except ValueError:
                continue
            if 'valid_pixels' in output:
                return f'Standalone inference  ·  {output["valid_pixels"]:,} valid pixels'
        if EXCEPTION.search(line):
            return line
    return 'loading checkpoint or preparing inputs'


def events(root, campaign_lines, workers, now):
    visible = []
    elapsed = age(root / 'campaign.log', now) or 0
    for line in reversed(campaign_lines):
        if match := LAUNCH.match(line):
            kind, job, gpu = match.groups()
            visible.append((f'GPU {gpu}  →  {kind} {job}', elapsed))
        elif EXCEPTION.search(line) or line.startswith(('preparation', 'Preparing ', 'finished ')):
            visible.append((line, elapsed))
    for kind, job, _ in workers:
        log = root / 'logs' / f'{kind}-{job}.log'
        lines = [clean(x) for x in tail(log)[-18:]]
        for line in reversed(lines):
            if EVAL.match(line) or line.startswith(('Validating ', 'Preparing ')) or EXCEPTION.search(line):
                visible.append((f'{job}  {line}', age(log, now) or 0))
                break
    failures = sorted((root / 'failures').glob('*.json'), key=lambda p: age(p, now) or 0)[:2]
    for failure in failures:
        record = read_json(failure)
        detail = record.get('reason') or record.get('error') or f'worker exit {record.get("exit", "unknown")}'
        visible.append((f'{failure.stem}  {detail}', age(failure, now) or 0))
    return list(dict.fromkeys(line for line, _ in sorted(visible, key=lambda pair: pair[1])))[:4]


def dashboard(root, frame, width, height, color, now, live=True):
    def paint(text, style):
        return f'\033[{STYLES[style]}m{text}\033[0m' if color else text

    status = read_json(root / 'status.json')
    supervisor = read_json(root / 'supervisor.json')
    timeline = read_json(root / 'timeline.json')
    protocol = read_json(root / 'protocol.json').get('plan', {})
    admitted = read_json(root / 'admitted.json')
    selection = read_json(root / 'selection.json').get('selection', {})
    summary = read_json(root / 'summary.json')
    phase = status.get('phase', 'waiting for startup')
    phase_index = next((i for i, (_, keys) in enumerate(STAGES) if phase in keys), -1)
    alive, workers = controller_workers(supervisor)
    work_root = root
    predecessor = status.get('previous') if phase == 'waiting for previous final evaluation' else None
    if predecessor:
        work_root = Path(predecessor)
        _, workers = controller_workers(read_json(work_root / 'supervisor.json'))
    complete = phase.startswith('finished')
    badge = 'DONE' if complete else 'RUNNING' if alive else 'OFFLINE'
    marker = SPINNER[frame % len(SPINNER)] if alive else '●'
    lines = [
        paint(f' {marker}  V5 FOLLOW-UP', 'head') + '  ' + paint(badge, 'good' if (alive or complete) else 'warn')
        + '  ' + paint(datetime.fromtimestamp(now).strftime('%H:%M:%S'), 'muted'),
        '  '.join(paint(f'{"✓" if i < phase_index or complete else "●" if i == phase_index else "○"} {label}',
                        'good' if i < phase_index or complete else 'accent' if i == phase_index else 'muted')
                  for i, (label, _) in enumerate(STAGES)),
        paint('─' * width, 'muted'),
    ]
    began = timeline.get('started')
    deadline = timeline.get('finish_by')
    cutoff = status.get('train_deadline') or (status.get('deadline') if phase == 'sustained training' else None)
    lines.append(paint(clean(phase.upper()), 'accent')
                 + f'  ·  elapsed {duration(now - began) if began else "—"}'
                 + f'  ·  supervisor {supervisor.get("pid", "—")}')
    lines.append(f'Hard deadline {clock(deadline)}'
                 + (f'  ·  {duration(deadline - now)} left' if deadline and not complete else '')
                 + (f'  ·  training cutoff {clock(cutoff)}' if cutoff else ''))
    if began is None:
        lines.append(paint('No campaign state found at this run directory.', 'warn'))
    lines.append('')

    recent_log = [clean(line) for line in tail(work_root / 'campaign.log')]
    assignments = {}
    for line in recent_log:
        if match := LAUNCH.match(line):
            kind, job, gpu = match.groups()
            assignments[kind, job] = int(gpu)
    gpus = gpu_inventory()
    for idx in supervisor.get('gpus') or sorted(gpus):
        active = [(kind, job, pid) for kind, job, pid in workers if assignments.get((kind, job)) == idx]
        title = '  ·  '.join(f'{job}  [PID {pid}]' for _, job, pid in active) or 'no campaign worker assigned'
        lines.append(paint(f'GPU {idx}', 'head') + '  ' + paint(title, 'accent' if active else 'muted'))
        if idx in gpus:
            name, load, memory, capacity, temp = gpus[idx]
            style = 'good' if load >= 25 else 'muted'
            lines.append(f'  {name}  ' + paint(bar(load, 100), style)
                         + f' {load:>3}%  ·  VRAM {memory / 1024:.1f}/{capacity / 1024:.1f} GiB  ·  {temp}°C')
        else:
            lines.append(paint('  GPU telemetry unavailable', 'warn'))
        for kind, job, _ in active:
            log = training_log(work_root, kind, job, admitted)
            goal = protocol.get('pilot_steps') if kind == 'pilot' or job.endswith('.replicate') else None
            detail = training_status(log, goal, now) if log else ''
            detail = detail or worker_status(work_root / 'logs' / f'{kind}-{job}.log', job, protocol.get('final', {}))
            lines.append(f'  {detail}')
    if not (supervisor.get('gpus') or gpus):
        lines.append(paint('GPU telemetry unavailable', 'warn'))
    for kind, job, pid in workers:
        if (kind, job) not in assignments:
            lines.append(f'  {kind} {job}  [PID {pid}]')

    lines.append('')
    if predecessor:
        previous_selection = read_json(work_root / 'selection.json').get('selection', {})
        domains = read_json(work_root / 'protocol.json').get('plan', {}).get('final', {})
        expected = len(previous_selection.get('roster', {})) * len(domains) * 2
        receipts = sum(1 for _ in (work_root / 'final').glob('*/*/*.json'))
        lines.append(paint('PRIOR BENCHMARKS', 'accent') + f'  {bar(receipts, expected)} {receipts}/{expected} receipts')
        early = read_json(root / 'early_pilot.json')
        if name := early.get('name'):
            detail = training_status(root / 'sustained' / name / 'training.jsonl', protocol.get('pilot_steps'), now)
            lines.append(paint('DECODER PILOT', 'accent') + '  ' + (detail or clean(early.get('status', ''))))
    if phase_index == 0:
        for archive in sorted((root / 'assets').rglob('*.zip*')):
            if not archive.name.endswith(('.zip', '.zip.part')):
                continue
            try:
                size = archive.stat().st_size / 2**20
            except OSError:
                continue
            name = archive.name.removesuffix('.part')
            state = 'downloading' if archive.suffix == '.part' else 'on disk'
            lines.append(f'{name}  ·  {size:.0f} MiB  ·  {state}')
    if admitted:
        gains = [f'{job.split(".")[0].upper()} {cell["confirmation"]["point"]:+.1%}' for job, cell in admitted.items()
                 if isinstance(cell.get('confirmation', {}).get('point'), (int, float))]
        if gains:
            lines.append(paint('PROMOTED', 'good') + '  confirmation AbsRel  ' + '  ·  '.join(gains))
    if selection.get('roster'):
        total = len(selection['roster']) * len(protocol.get('final', {})) * 2
        receipts = sum(1 for _ in (root / 'final').glob('*/*/*.json'))
        lines.append(paint('BENCHMARKS', 'accent') + f'  {bar(receipts, total)} {receipts}/{total} receipts'
                     + f'  ·  accuracy {selection.get("accuracy", "—")}'
                     + f'  ·  efficiency {selection.get("efficiency") or "—"}')
    if summary:
        hours = summary.get('total_worker_gpu_hours')
        cost = f'  ·  {hours:.2f} worker GPU-hours' if hours is not None else ''
        lines.append(paint('RESULTS', 'accent') + f'  {len(summary.get("incomplete", []))} incomplete cells' + cost)
    if (root / 'paper_artifacts' / 'REPORT.md').is_file():
        lines.append(paint('REPORT READY', 'good') + '  paper_artifacts/REPORT.md')

    recent = events(work_root, recent_log[-24:], workers, now)
    if recent and len(lines) + 3 < height:
        lines += ['', paint('LATEST ACTIVITY', 'head')]
        for line in recent[:max(0, height - len(lines) - 2)]:
            lines.append(paint(f'  {line}', 'warn' if EXCEPTION.search(line) else 'muted'))
    prefix = 'q quit  ·  live refresh' if live else 'snapshot'
    footer = f' {prefix}  ·  {clean(root.name if height < 28 else root)}'
    if len(lines) >= height:
        lines = lines[:height - 2]
    lines.extend(['', paint(footer, 'muted')])
    return '\n'.join(trim(line, width) for line in lines)


def trim(line, width):
    # Clip visible cells and always close any styling that was open at the right edge.
    if len(ANSI.sub('', line)) <= width:
        return line
    count, at = 0, 0
    while count < width - 1 and at < len(line):
        marker = ANSI.match(line, at)
        if marker:
            at = marker.end()
        else:
            at += 1
            count += 1
    return line[:at] + '…' + ('\033[0m' if '\033[' in line else '')


def latest_run():
    home = Path(os.environ.get('MAX_HOME') or Path.home() / 'vo_max')
    runs = Path(os.environ.get('MAX_RUNS') or home / 'runs')
    active = [p for p in runs.glob('_v5_followup*') if (p / 'status.json').is_file()]
    return max(active, key=lambda p: (p / 'status.json').stat().st_mtime) if active else runs / '_v5_followup'


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, nargs='?', help='run directory (default: most recently updated V5 follow-up)')
    parser.add_argument('--interval', type=float, default=2, help='seconds between updates (default: 2)')
    parser.add_argument('--once', action='store_true', help='print one snapshot and exit')
    parser.add_argument('--color', choices=('auto', 'always', 'never'), default='auto')
    options = parser.parse_args(argv[1:argc])
    if not 0.25 <= options.interval <= 60:
        parser.error('--interval must be from 0.25 to 60 seconds')
    root = options.run.expanduser() if options.run else latest_run()
    tty = sys.stdout.isatty() and os.environ.get('TERM', 'dumb') != 'dumb'
    color = options.color == 'always' or (options.color == 'auto' and tty and 'NO_COLOR' not in os.environ)
    if options.once or not tty:
        print(dashboard(root, 0, max(55, shutil.get_terminal_size((100, 32)).columns), 60, color, time.time(), live=False))
        return 0

    import termios
    import tty as terminal_io

    saved = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
    try:
        if saved is not None:
            terminal_io.setcbreak(sys.stdin.fileno())
        print('\033[?1049h\033[?25l', end='', flush=True)
        frame = 0
        while True:
            cols, rows = shutil.get_terminal_size((100, 32))
            view = dashboard(root, frame, max(20, cols - 1), max(8, rows), color, time.time())
            print('\033[H' + view.replace('\n', '\033[K\n') + '\033[K\033[J', end='', flush=True)
            frame += 1
            if saved is None:
                time.sleep(options.interval)
            elif select.select([sys.stdin], [], [], options.interval)[0]:
                if sys.stdin.read(1).lower() in ('q', ''):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if saved is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, saved)
        print('\033[?25h\033[?1049l', end='', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
