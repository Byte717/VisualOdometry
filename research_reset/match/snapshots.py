"""Keep weights-only copies of long runs at fixed steps, so their learning curves can be scored afterwards.

    python -m research_reset.match.snapshots            # leaves by itself when no queue is running

It only reads last.pt (written atomically by train.py) and never touches the run.
"""
from __future__ import annotations

import json
import os
import subprocess
import time

import torch

from research_reset.match.bench import SCRATCH
from research_reset.match.train import CAMPAIGN, RUNS

MILESTONES = (1000, 2000, 4000, 6000)
OUT = SCRATCH / 'snapshots'


def reached(run: str) -> int:
    log = CAMPAIGN / 'experiments' / run / 'train.jsonl'
    if not log.exists():
        return 0
    lines = log.read_text().splitlines()
    try:
        return json.loads(lines[-1])['step'] if lines else 0
    except json.JSONDecodeError:                                   # half a line while it is being written
        return 0


def sweep() -> None:
    for folder in sorted(RUNS.glob('*__long')):
        step = reached(folder.name)
        for mark in MILESTONES:
            target = OUT / folder.name / f'm{mark}.pt'
            missed = step >= mark + 1000                           # too late: last.pt no longer resembles that step
            if step < mark or missed or target.exists() or not (folder / 'last.pt').exists():
                continue
            ck = torch.load(folder / 'last.pt', map_location='cpu', weights_only=True)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix('.tmp')
            torch.save({'model': ck['model'], 'step': ck['step']}, tmp)
            os.replace(tmp, target)
            print(json.dumps({'t': time.strftime('%F %T'), 'run': folder.name, 'mark': mark, 'step': ck['step'],
                              'bytes': target.stat().st_size}), flush=True)


def main(argc: int, *argv: str) -> int:
    while True:
        sweep()
        if subprocess.run(['pgrep', '-f', r'research_reset\.match\.queue'], capture_output=True).returncode != 0:
            return 0
        time.sleep(120)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
