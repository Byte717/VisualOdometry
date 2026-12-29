"""Wait for the next thing worth acting on in the runs on the GPU machine, say what it is, and exit.

    python3 research_reset/match/remote/watch.py [--every 120] [--also RUN ...]

Exits when a training run or a check finishes (short re-scoring jobs only if named in --also) or any run fails, a queue has stopped with runs left, a running job has not logged for 15 minutes, or
the machine cannot be reached for 20 minutes.  Reads only (through progress.py).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import time
from pathlib import Path

STALE = 15 * 60


def load_progress():
    spec = importlib.util.spec_from_file_location('progress', Path(__file__).resolve().with_name('progress.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def states(data: dict) -> dict:
    return {(q['title'], j['run']): j['status'] for q in data['queues'] for j in q['jobs']}


def minor(run: str) -> bool:
    """Re-scoring of saved weights: minutes long, nothing to decide."""
    return 'centred' in run or run.startswith('reference_fit')


def troubles(data: dict) -> list:
    found = []
    for q in data['queues']:
        left = [j for j in q['jobs'] if j['status'] != 'done']
        if left and q['begun'] and not (q['alive'] or q['starting']):
            found.append('queue "%s" stopped with %d runs left' % (q['title'], len(left)))
        found += ['run %s has not logged for %d min' % (j['run'], j['age'] // 60) for j in q['jobs']
                  if j['status'] == 'running' and j.get('age', 0) > STALE]
        found += ['run %s has a loss that is not a number' % j['run'] for j in q['jobs'] if j.get('bad_loss')]
    return found


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--every', type=int, default=120)
    ap.add_argument('--also', nargs='*', default=[], help='short jobs whose end should be reported too')
    a = ap.parse_args(argv[1:])
    progress = load_progress()
    config = progress.settings()
    before, seen, unreachable = None, set(), 0
    while True:
        try:
            data = progress.fetch(config)
            unreachable = 0
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            unreachable += 1
            if unreachable * a.every >= 20 * 60:
                print('the GPU machine cannot be reached:', error)
                return 0
            time.sleep(a.every)
            continue
        now = states(data)
        if before is None:
            before, seen = now, set(troubles(data))      # trouble already known at the start does not wake again
        ended = ['%s / %s is now %s' % (queue, run, status) for (queue, run), status in now.items()
                 if status in ('done', 'failed') and before.get((queue, run)) != status
                 and (status == 'failed' or not minor(run) or run in a.also)]
        new = [t for t in troubles(data) if t.split(' has not logged')[0] not in {s.split(' has not logged')[0] for s in seen}]
        if new:
            time.sleep(a.every)                          # a queue changing over looks stopped for a moment
            try:
                new = [t for t in troubles(progress.fetch(config)) if t in new or 'has not logged' in t]
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
        if ended or new:
            print(json.dumps({'time': time.strftime('%F %H:%M'), 'finished': ended, 'trouble': new}))
            return 0
        time.sleep(a.every)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
