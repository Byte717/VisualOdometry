"""queue.py for a list that grows while it runs: the list is read again before every job.

    MATCH_CAMPAIGN=FOLDER python -m research_reset.match.remote.nightqueue FOLDER/manifests/jobs.json

Takes the first job with no result and no earlier attempt, runs it, and repeats; ends when none is left.  A failed job
is diagnosed from the end of its log (event "job_diagnosis": what kind of failure, the last lines) and, when the kind is one
that a second try can cure (the process was killed, memory was short, a file or the machine hiccuped, the cause is unknown), tried
once more under the same run name, so training resumes from its last checkpoint; a failure that a retry would only repeat (a
non-finite loss, a failed assertion, a missing package) is not retried, and nothing is tried more than twice.  Jobs that have not
started may be added, removed or reordered at any time.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

from research_reset.match import bench, queue


MAX_TRIES = 2
RETRY = ('killed', 'out_of_memory', 'file_or_device', 'unknown')          # a second try can cure these
NO_RETRY = ('non_finite', 'assertion', 'import_error')                    # a second try would repeat them


def classify(tail: str, code: int) -> str:
    """The kind of a failure, from the last lines of the job's log and its exit code."""
    low = tail.lower()
    if 'out of memory' in low or 'outofmemoryerror' in low:
        return 'out_of_memory'
    if code in (-9, 137, -15, 143):
        return 'killed'
    if 'non-finite' in low or 'nan loss' in low or 'loss is nan' in low or 'loss is inf' in low:
        return 'non_finite'
    if 'modulenotfounderror' in low or 'importerror' in low:
        return 'import_error'
    if 'assertionerror' in low:
        return 'assertion'
    if 'filenotfounderror' in low or 'ioerror' in low or 'oserror' in low or 'cuda error' in low or 'device-side' in low:
        return 'file_or_device'
    return 'unknown'


def settled(events: list) -> set:
    """Runs not to start again: one that ended well, one whose failure a retry cannot cure, one that has had MAX_TRIES tries."""
    ends, kind = {}, {}
    for e in events:
        if e.get('event') == 'job_end':
            ends.setdefault(e['run'], []).append(e.get('exit'))
        elif e.get('event') == 'job_diagnosis':
            kind[e['run']] = e.get('kind')
    return {run for run, codes in ends.items()
            if 0 in codes or len(codes) >= MAX_TRIES or kind.get(run) not in RETRY}


def attempted() -> set:
    try:
        lines = (queue.CAMPAIGN / 'events.jsonl').read_text().splitlines()
    except OSError:
        return set()
    return settled([json.loads(x) for x in lines if x.strip()])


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
        if code != 0:
            try:
                tail = '\n'.join((queue.CAMPAIGN / 'logs' / (job['run'] + '.log')).read_text(errors='replace').splitlines()[-40:])
            except OSError:
                tail = ''
            queue.event(event='job_diagnosis', run=job['run'], kind=classify(tail, code), exit=code, last_lines=tail.splitlines()[-6:])


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
