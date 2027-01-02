"""Moves promising variants forward by the rules written in PREREG, without a person: screens -> seeds 1 and 2 -> ViT-B.

    python -m research_reset.match.remote.advance --rules CAMPAIGN/advance_rules.json [--once] [--dry-run] [--interval 300]

Every 5 minutes (or once): reads the results in MATCH_CAMPAIGN/experiments, applies the registered rule to every arm whose runs are
complete, appends the follow-up jobs to manifests/jobs.json (atomic replace; the queue reads the list before every job, so nothing that
runs is touched) and writes each decision once to advance/decisions.jsonl with the numbers it rested on.  It never removes or reorders
a job, never opens the sealed set, and stops deciding an arm it has decided.

The rules (shared by stages 27-29; the numbers are those of PREREG stage 27, written before any run of it), metrics = the mean of the
two development sets' means, camera guessed (U):
  screen (seed 0 against the baseline's seed 0):  pass if no metric is worse than the baseline by more than 2 % (the guard) and one of
      shape <= 0.95 x baseline and raw <= 1.02 x,   or   raw <= 0.95 x baseline,   or   size <= 0.92 x baseline.
  verified (three seeds against the baseline's three-seed means, the same thresholds): the three-seed mean passes, and for the metric
      that passes it no more than one of the three paired (arm - baseline, same seed) differences is on the wrong side.
  ViT-B: a verified arm is queued on ViT-B for three seeds; the same rule against the ViT-B baseline's seeds gives "confirmed".
  unused: a looped arm whose every gate stayed below 0.05 (its scan result) is recorded as "unused", not advanced.
Stage-specific parts (names of runs, arms, extra jobs) are in the rules file.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

SETS = ('arkit_dev', 'hypersim_dev')
METRICS = ('absrel_si', 'absrel', 'size')                  # shape, raw, size
NAMES = {'absrel_si': 'shape', 'absrel': 'raw', 'size': 'size'}
FACTOR = {'primary': 0.95, 'size': 0.92, 'guard': 1.02, 'hurt': 1.03}


def metrics(result: dict) -> Optional[Dict[str, float]]:
    if not result or result.get('status') != 'complete':
        return None
    try:
        return {m: sum(result['splits']['%s_U' % s][m] for s in SETS) / len(SETS) for m in METRICS}
    except KeyError:
        return None


def thresholds(base: Dict[str, float]) -> dict:
    return {'shape': FACTOR['primary'] * base['absrel_si'], 'raw': FACTOR['primary'] * base['absrel'], 'size': FACTOR['size'] * base['size'],
            'guard': {m: FACTOR['guard'] * base[m] for m in METRICS}}


def screen(base: Dict[str, float], arm: Dict[str, float]) -> dict:
    """Does the arm pass against the baseline numbers `base` (one seed, or the three-seed means)?"""
    t = thresholds(base)
    guard = all(arm[m] <= t['guard'][m] for m in METRICS)
    rules = {'shape_and_raw_ok': arm['absrel_si'] <= t['shape'] and arm['absrel'] <= t['guard']['absrel'],
             'raw': arm['absrel'] <= t['raw'],
             'size': arm['size'] <= t['size']}
    passed = guard and any(rules.values())
    gained = [name for name, key in (('shape', 'shape_and_raw_ok'), ('raw', 'raw'), ('size', 'size')) if rules[key]]
    return {'pass': bool(passed), 'guard_ok': bool(guard), 'rules': rules, 'gained': gained if guard else [], 'thresholds': t,
            'change_pct': {NAMES[m]: round(100 * (arm[m] / base[m] - 1), 2) for m in METRICS},
            'hurt': [NAMES[m] for m in METRICS if arm[m] > FACTOR['hurt'] * base[m]]}


def verify(bases: List[Dict[str, float]], arms: List[Dict[str, float]]) -> dict:
    """Three (or more) paired seeds: the mean passes the screen's bar, and the paired differences agree on the metric that passes."""
    mean = lambda rows: {m: sum(r[m] for r in rows) / len(rows) for m in METRICS}
    out = screen(mean(bases), mean(arms))
    wrong = {NAMES[m]: sum(1 for b, a in zip(bases, arms) if a[m] > b[m]) for m in METRICS}
    key = {'shape': 'absrel_si', 'raw': 'absrel', 'size': 'size'}
    agree = [g for g in out['gained'] if wrong[g] <= 1]
    out.update({'wrong_side_by_metric': wrong, 'gained_and_consistent': agree, 'verified': bool(out['pass'] and agree and len(arms) >= 3)})
    out['paired_difference'] = {NAMES[m]: [round(a[m] - b[m], 4) for b, a in zip(bases, arms)] for m in METRICS}
    return out


def load(folder: Path, run: str) -> Optional[dict]:
    try:
        return json.loads((folder / 'experiments' / run / 'result.json').read_text())
    except (OSError, ValueError):
        return None


def decided(folder: Path) -> List[dict]:
    try:
        return [json.loads(x) for x in (folder / 'advance' / 'decisions.jsonl').read_text().splitlines() if x.strip()]
    except OSError:
        return []


def seed_name(template: str, seed: int) -> str:
    return template.replace('{seed}', '' if seed == 0 else '_s%d' % seed)


def job_for(stage: dict, arm: dict, seed: int, wide: bool) -> dict:
    model = (stage['wide_prefix'] if wide else stage['prefix']) + arm['key']
    template = stage['wide_run'] if wide else stage['run']
    run = seed_name(template.replace('{key}', arm['key']), seed)
    args = ['--model', model] + stage['args'] + ['--seed', str(seed)]
    if stage.get('ema', True):
        args += ['--ema-run', run.replace('_all_still_rooms', '_all_still_rooms_ema', 1)]
    return {'run': run, 'module': stage['module'], 'args': args}


def scan_job(stage: dict, key: str) -> Optional[dict]:
    """The evaluation-only job that follows an arm's seed-0 run (the iteration scan, or the routing report)."""
    scan = stage.get('scan')
    if not scan:
        return None
    run0 = job_for(stage, {'key': key}, 0, False)['run']
    return {'run': scan['run'].replace('{key}', key), 'module': scan.get('module', 'remote.loopscan'), 'args': ['--source', run0]}


def follow_up_jobs(stage: dict, arm: dict) -> List[dict]:
    """`on_advance` of an arm: other arms of the stage (its controls, its next round) queued when it passes its screen.  Each item
    {key, seeds}: those seeds of that arm, and its scan job when seed 0 is among them."""
    out = []
    for item in arm.get('on_advance', []):
        for seed in item.get('seeds', [0]):
            out.append(job_for(stage, {'key': item['key']}, seed, False))
            if seed == 0 and scan_job(stage, item['key']):
                out.append(scan_job(stage, item['key']))
    return out


def extra_jobs(stage: dict, arm: dict, when: str) -> List[dict]:
    """Jobs the stage's rules attach to an event (`on_verified`): {key}, {arm_runs} and {base_runs} are filled in."""
    arm_runs = ','.join(job_for(stage, arm, s, False)['run'] for s in (0, 1, 2))
    base_runs = ','.join(seed_name(stage['baseline'], s) for s in (0, 1, 2))
    out = []
    for job in stage.get(when, []):
        fill = lambda x: x.replace('{key}', arm['key']).replace('{arm_runs}', arm_runs).replace('{base_runs}', base_runs)
        out.append({'run': fill(job['run']), 'module': job['module'], 'args': [fill(a) for a in job['args']]})
    return out


def add_jobs(folder: Path, new: List[dict], dry: bool) -> List[str]:
    """Appends the jobs whose run is not in the list yet; returns the runs added."""
    path = folder / 'manifests' / 'jobs.json'
    jobs = json.loads(path.read_text())
    have = {j['run'] for j in jobs}
    added = [j for j in new if j['run'] not in have]
    if added and not dry:
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(jobs + added, indent=1) + '\n')
        os.replace(tmp, path)
    return [j['run'] for j in added]


def record(folder: Path, entry: dict, dry: bool):
    entry = {'t': time.strftime('%Y-%m-%d %H:%M:%S'), **entry}
    print(json.dumps(entry), flush=True)
    if dry:
        return
    (folder / 'advance').mkdir(exist_ok=True)
    with open(folder / 'advance' / 'decisions.jsonl', 'a') as f:
        f.write(json.dumps(entry) + '\n')
    with open(folder / 'events.jsonl', 'a') as f:
        f.write(json.dumps({'t': entry['t'], 'event': 'advance', 'stage': entry.get('stage'), 'arm': entry.get('arm'), 'decision': entry.get('decision')}) + '\n')


def failed(folder: Path, run: str) -> bool:
    """A job that ended badly and will not be tried again."""
    from research_reset.match.remote import nightqueue
    try:
        events = [json.loads(x) for x in (folder / 'events.jsonl').read_text().splitlines() if x.strip()]
    except OSError:
        return False
    complete = metrics(load(folder, run)) is not None
    return run in nightqueue.settled(events) and not complete and any(e.get('event') == 'job_end' and e['run'] == run and e.get('exit') for e in events)


def step(folder: Path, rules: dict, dry: bool = False) -> List[dict]:
    made, known = [], {(d['stage'], d['arm'], d['level']) for d in decided(folder)}
    for stage in rules['stages']:
        for arm in stage['arms']:
            key = arm['key']
            base0 = metrics(load(folder, seed_name(stage['baseline'], 0)))
            run0 = job_for(stage, arm, 0, False)['run']
            if ('%s' % stage['stage'], key, 'screen') not in known:
                mine = metrics(load(folder, run0))
                if mine is None:
                    if failed(folder, run0):
                        made.append({'stage': stage['stage'], 'arm': key, 'level': 'screen', 'decision': 'failed', 'run': run0})
                    continue
                scan = stage.get('scan')
                unused = None
                if scan:
                    scanned = load(folder, scan['run'].replace('{key}', key))
                    if not scanned or scanned.get('status') != 'complete':
                        if not failed(folder, scan['run'].replace('{key}', key)):
                            continue                                    # wait for the scan: it says whether the loop was used
                    else:
                        unused = max(abs(g) for g in scanned.get('gates', [1.0])) < scan.get('min_gate', 0.05)
                result = screen(base0, mine)
                decision = 'unused' if unused else ('advance' if result['pass'] else 'stop')
                new = []
                if decision == 'advance':
                    new = [job_for(stage, arm, s, False) for s in (1, 2)] + follow_up_jobs(stage, arm)
                made.append({'stage': stage['stage'], 'arm': key, 'level': 'screen', 'decision': decision, 'run': run0, 'metrics': mine,
                             'baseline': base0, 'result': result, 'added': add_jobs(folder, new, dry)})
                continue
            if ('%s' % stage['stage'], key, 'verify') not in known:
                before = [d for d in decided(folder) if (d['stage'], d['arm'], d['level']) == ('%s' % stage['stage'], key, 'screen')]
                if not before or before[-1]['decision'] != 'advance':
                    continue                                            # a stopped, unused or failed arm gets no more seeds
                arms = [metrics(load(folder, job_for(stage, arm, s, False)['run'])) for s in (0, 1, 2)]
                bases = [metrics(load(folder, seed_name(stage['baseline'], s))) for s in (0, 1, 2)]
                if any(x is None for x in arms):
                    if any(failed(folder, job_for(stage, arm, s, False)['run']) for s in (1, 2)):
                        made.append({'stage': stage['stage'], 'arm': key, 'level': 'verify', 'decision': 'failed'})
                    continue
                result = verify(bases, arms)
                new = [job_for(stage, arm, s, True) for s in (0, 1, 2)] if result['verified'] and stage.get('wide_run') else []
                if result['verified']:
                    new += extra_jobs(stage, arm, 'on_verified')
                made.append({'stage': stage['stage'], 'arm': key, 'level': 'verify', 'decision': 'verified' if result['verified'] else 'not_verified',
                             'result': result, 'added': add_jobs(folder, new, dry)})
                continue
            if stage.get('wide_run') and ('%s' % stage['stage'], key, 'confirm') not in known:
                decisions = [d for d in decided(folder) if (d['stage'], d['arm'], d['level']) == (stage['stage'], key, 'verify')]
                if not decisions or decisions[-1]['decision'] != 'verified':
                    continue
                arms = [metrics(load(folder, job_for(stage, arm, s, True)['run'])) for s in (0, 1, 2)]
                bases = [metrics(load(folder, seed_name(stage['wide_baseline'], s))) for s in (0, 1, 2)]
                if any(x is None for x in arms):
                    continue
                result = verify(bases, arms)
                made.append({'stage': stage['stage'], 'arm': key, 'level': 'confirm', 'decision': 'confirmed' if result['verified'] else 'not_confirmed',
                             'result': result})
    for entry in made:
        record(folder, entry, dry)
    return made


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--rules', required=True)
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--interval', type=int, default=300)
    a = ap.parse_args(argv[1:])
    from research_reset.match import train
    folder = Path(train.CAMPAIGN)
    while True:
        step(folder, json.loads(Path(a.rules).read_text()), a.dry_run)
        if a.once:
            return 0
        time.sleep(a.interval)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
