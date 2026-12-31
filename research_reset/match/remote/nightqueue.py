"""queue.py for a list that grows while it runs: the list is read again before every job.

    MATCH_CAMPAIGN=FOLDER python -m research_reset.match.remote.nightqueue FOLDER/manifests/jobs.json

Takes the first job with no result and no earlier attempt, runs it, and repeats; ends when none is left.  A failed job
is recorded and not tried again.  Jobs that have not started may be added, removed or reordered at any time.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

from research_reset.match import bench, queue


def attempted() -> set:
    try:
        lines = (queue.CAMPAIGN / 'events.jsonl').read_text().splitlines()
    except OSError:
        return set()
    return {e['run'] for e in map(json.loads, lines) if e.get('event') == 'job_end'}


def complete(run: str) -> bool:
    result = queue.CAMPAIGN / 'experiments' / run / 'result.json'
    return result.exists() and json.loads(result.read_text()).get('status') == 'complete'


def main(argc: int, *argv: str) -> int:
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONWARNINGS': 'ignore'}
    (queue.CAMPAIGN / 'logs').mkdir(parents=True, exist_ok=True)
    while True:
        with open(argv[1]) as f:
            jobs = json.load(f)
        done = attempted()
        job = next((j for j in jobs if j['run'] not in done and not complete(j['run'])), None)
        if job is None:
            queue.event(event='queue_done')
            return 0
        while queue.busy():
            time.sleep(120)
        began = time.time()
        queue.event(event='job_start', run=job['run'], args=job['args'])
        with open(queue.CAMPAIGN / 'logs' / (job['run'] + '.log'), 'a') as log:
            code = subprocess.run([sys.executable, '-u', '-m', 'research_reset.match.' + job.get('module', 'train'),
                                   '--run', job['run'], *job['args']],
                                  cwd=bench.REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        queue.event(event='job_end', run=job['run'], exit=code, minutes=round((time.time() - began) / 60, 1))


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
