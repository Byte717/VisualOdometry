"""Run training jobs one at a time, each only when the originals are not being scored and memory allows.

    python -m research_reset.match.queue <jobs.json>        # [{"run": "moge_s__s0", "args": ["--model", "moge_s", ...]}, ...]

A job may name another module of this package under "module".  A job whose result.json says complete is skipped; a failed one is recorded and the next starts.  Each job resumes from its
own checkpoint if the queue is restarted.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time

from research_reset.match import bench
from research_reset.match.train import CAMPAIGN

MIN_FREE_PERCENT = 25


def event(**kw):
    kw = {'t': time.strftime('%Y-%m-%d %H:%M:%S'), **kw}
    with open(CAMPAIGN / 'events.jsonl', 'a') as f:
        f.write(json.dumps(kw) + '\n')
    print(json.dumps(kw), flush=True)


def free_percent():
    """Free system memory in percent, on macOS or Linux; None if neither way of asking works."""
    if shutil.which('memory_pressure'):
        found = re.search(r'free percentage: (\d+)%', subprocess.run(['memory_pressure', '-Q'], capture_output=True, text=True).stdout)
        return int(found.group(1)) if found else None
    try:
        with open('/proc/meminfo') as f:
            kb = {line.split(':')[0]: int(line.split()[1]) for line in f}
        return 100 * kb['MemAvailable'] // kb['MemTotal']
    except (OSError, KeyError, IndexError, ValueError):
        return None


def busy() -> str:
    if subprocess.run(['pgrep', '-f', r'research_reset\.match\.originals'], capture_output=True).returncode == 0:
        return 'the originals are being scored'
    free = free_percent()
    if free is not None and free < MIN_FREE_PERCENT:
        return f'only {free} % of memory free'
    return ''


def main(argv) -> int:
    jobs = json.loads(open(argv[0]).read())
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONWARNINGS': 'ignore', 'OMP_NUM_THREADS': '4',
           'PYTHONPATH': str(bench.REPO / 'DepthModelMax_Research/.scratch/jepa_mac_20261227/pydeps'),
           # 0.6 is 15 GiB (MoGe holds 8.4); a second queue beside another one is given less through MATCH_MPS_HIGH/LOW
           'PYTORCH_MPS_HIGH_WATERMARK_RATIO': os.environ.get('MATCH_MPS_HIGH', '0.6'),
           'PYTORCH_MPS_LOW_WATERMARK_RATIO': os.environ.get('MATCH_MPS_LOW', '0.5')}
    (CAMPAIGN / 'logs').mkdir(parents=True, exist_ok=True)
    for job in jobs:
        result = CAMPAIGN / 'experiments' / job['run'] / 'result.json'
        if result.exists() and json.loads(result.read_text()).get('status') == 'complete':
            continue
        why, waited = busy(), False
        while why:
            if not waited:
                event(event='waiting', run=job['run'], because=why)
                waited = True
            time.sleep(120)
            why = busy()
        began = time.time()
        event(event='job_start', run=job['run'], args=job['args'])
        with open(CAMPAIGN / 'logs' / f"{job['run']}.log", 'a') as log:
            code = subprocess.run([sys.executable, '-u', '-m', 'research_reset.match.' + job.get('module', 'train'), '--run', job['run'], *job['args']],
                                  cwd=bench.REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        event(event='job_end', run=job['run'], exit=code, minutes=round((time.time() - began) / 60, 1))
    event(event='queue_done')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
