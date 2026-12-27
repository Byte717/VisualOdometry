"""VOD-E033 gate G33c (Amendment 33 section 5): checks of the new plan, and after the fetch, of the new frames.

Usage: g33c_plan.py PLAN OLD_FRAMES OUT_JSON [NEW_FRAMES]
Plan checks: families exactly ARKitScenes and Argoverse2; train picks only (no dev_select / dev_estimate); the
train_unexposed pool sizes equal the registered counts (51, 65); ARKitScenes 51 groups x 2 frames, Argoverse2 40 x 1;
every picked group has vod1 bucket < 80, is not in the old frames.jsonl, is unexposed in the a1 candidates manifest and
carries no exposure record; projected bytes <= 431,000,000. Fetch checks (NEW_FRAMES given): every frame row is role
'train' from a picked group; no group of the old cohort; frames per group as planned (shortfalls listed, not hidden);
cumulative ledger bytes <= 5,400,000,000. Exit 0 = pass, 1 = fail (reasons printed and written).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/Users/Shared/Code/Projects/VisualOdometry')
CAND = ROOT / 'DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/vod_cohort_plan_a1.candidates.jsonl'
LEDGER = ROOT / 'DepthModelMax_Research/.scratch/v5_macos_20261216/vod/downloads.jsonl'
POOL = {'ARKitScenes': 51, 'Argoverse2': 65}
DESIGN = {'ARKitScenes': (51, 2), 'Argoverse2': (40, 1)}
BYTE_LIMIT = 431_000_000
DOWNLOAD_CAP = 5_400_000_000


def main(argc: int, *argv: str) -> int:
    if argc not in (4, 5):
        print(__doc__)
        return 2
    plan = json.loads(Path(argv[1]).read_text())
    old = {(r['dataset'], str(r['group'])) for r in map(json.loads, open(argv[2]))}
    cand = {(r['dataset'], str(r['group'])): r for r in map(json.loads, open(CAND))}
    problems, out = [], {}
    # families the plan actually planned (an unrequested family is listed with status 'not run' and no groups)
    fams = sorted(f for f, sec in plan['families'].items() if sec.get('status') != 'not run')
    if fams != sorted(POOL) or {g['dataset'] for g in plan['groups']} != set(POOL):
        problems.append(f'planned families {fams}, group families {sorted({g["dataset"] for g in plan["groups"]})}')
    groups = plan['groups']
    roles = Counter(g['role'] for g in groups)
    if set(roles) != {'train'}:
        problems.append(f'roles {dict(roles)}')
    for f in POOL:
        sec = plan['families'].get(f, {})
        pool = (sec.get('eligible') or {}).get('train')
        out[f'{f}_train_pool'] = pool
        if pool != POOL[f]:
            problems.append(f'{f} train_unexposed pool {pool} != registered {POOL[f]}')
        if (sec.get('policy') or {}).get('train_unexposed') is not True:
            problems.append(f'{f} plan policy lacks train_unexposed')
        picked = [g for g in groups if g['dataset'] == f]
        n, k = DESIGN[f]
        out[f'{f}_groups'] = len(picked)
        out[f'{f}_frames_planned'] = sum(int(g['frames']) for g in picked)
        if len(picked) != n or any(int(g['frames']) != k for g in picked):
            problems.append(f'{f}: {len(picked)} groups, frames/group {sorted(Counter(int(g["frames"]) for g in picked).items())} != {n} x {k}')
        for g in picked:
            key = (f, str(g['group']))
            if int(g['bucket']) >= 80:
                problems.append(f'{key} bucket {g["bucket"]}')
            if key in old:
                problems.append(f'{key} in the old cohort')
            c = cand.get(key)
            if c is None or c['exposed'] or c['role'] != 'train':
                problems.append(f'{key} candidates record {c}')
            if g.get('exposure'):
                problems.append(f'{key} exposure {g["exposure"]}')
    est = sum(int(g['est_bytes']) for g in groups)
    out['projected_bytes'] = est
    if est > BYTE_LIMIT:
        problems.append(f'projected bytes {est} > {BYTE_LIMIT}')
    if argc == 5:
        rows = [json.loads(line) for line in open(argv[4])]
        picks = {(g['dataset'], str(g['group'])): int(g['frames']) for g in groups}
        per = defaultdict(int)
        for r in rows:
            key = (r['dataset'], str(r['group']))
            per[key] += 1
            if key not in picks:
                problems.append(f'frame {r["id"]} from unplanned group {key}')
            if key in old:
                problems.append(f'frame {r["id"]} from the old cohort {key}')
            if r.get('role', r.get('split')) != 'train' or r.get('split', 'train') != 'train':
                problems.append(f'frame {r["id"]} role/split {r.get("role")}/{r.get("split")}')
        short = {f'{k[0]}:{k[1]}': (picks[k], per.get(k, 0)) for k in picks if per.get(k, 0) != picks[k]}
        out['frames_fetched'] = len(rows)
        out['groups_fetched'] = {f: sum(1 for k in per if k[0] == f) for f in POOL}
        out['shortfall'] = short          # recorded, not a failure by itself (Amendment 33 section 2)
        total = sum(int(r.get('bytes') or 0) for r in map(json.loads, open(LEDGER)))
        out['ledger_bytes_total'] = total
        if total > DOWNLOAD_CAP:
            problems.append(f'ledger bytes {total} > {DOWNLOAD_CAP}')
    out['problems'] = problems
    out['pass'] = not problems
    Path(argv[3]).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if not problems else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
