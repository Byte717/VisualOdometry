"""Run a list of training jobs, N at a time, each in its own process with its own log.  Every job is handed to train.py, which
checks a finished run against what is asked before skipping it.  Exit status 1 if any job did not complete.

  python -m research_reset.jepa_r2.runqueue jobs.json --workers 1
jobs.json: [{"name": "...", "arm": "...", "args": ["--labelled", "train_scarce"]}, ...]; the file is re-read before every new
job, so jobs can be added or reordered while the queue runs."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from research_reset.jepa_r2 import config


def status(name):
    f = config.CAMPAIGN / 'experiments' / name / 'result.json'
    return json.loads(f.read_text()).get('status') if f.exists() else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs')
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args(argv)
    if a.workers < 1:
        ap.error('--workers must be at least 1')
    logs = config.CAMPAIGN / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    events = config.CAMPAIGN / 'events.jsonl'
    running, tried, exits = {}, set(), {}

    def note(**kw):
        with open(events, 'a') as f:
            f.write(json.dumps({'t': time.strftime('%F %T'), **kw}) + '\n')
        print(kw, flush=True)

    while True:
        jobs = json.loads(Path(a.jobs).read_text())
        for job in jobs:
            if len(running) >= a.workers:
                break
            name = job['name']
            if name in tried or name in running:
                continue
            tried.add(name)
            out = open(logs / f'{name}.log', 'a')
            cmd = [sys.executable, '-u', '-m', 'research_reset.jepa_r2.train', '--arm', job['arm'], '--name', name, *job.get('args', [])]
            running[name] = (subprocess.Popen(cmd, cwd=config.REPO, stdout=out, stderr=subprocess.STDOUT), out, time.time())
            note(event='job_start', name=name, cmd=' '.join(cmd[2:]))
        if not running:
            break
        time.sleep(15)
        for name, (p, out, began) in list(running.items()):
            if p.poll() is not None:
                out.close()
                del running[name]
                exits[name] = p.returncode
                note(event='job_end', name=name, exit=p.returncode, minutes=round((time.time() - began) / 60, 1), status=status(name))
    jobs = json.loads(Path(a.jobs).read_text())
    unresolved = {j['name']: exits.get(j['name']) for j in jobs if exits.get(j['name']) != 0 or status(j['name']) != 'complete'}
    note(event='queue_done', jobs=len(jobs), unresolved=unresolved)
    return 1 if unresolved else 0


if __name__ == '__main__':
    raise SystemExit(main())
