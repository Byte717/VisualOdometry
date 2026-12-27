import json, collections
from pathlib import Path
base = Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216')
plan = json.loads((base/'manifests/vod_cohort_plan_a1.json').read_text())
print('top keys', list(plan.keys()))
fams = plan.get('families') or {}
if isinstance(fams, dict):
    for fam, sec in fams.items():
        print('==', fam, 'keys', list(sec.keys()) if isinstance(sec, dict) else type(sec))
        for k in ('eligible', 'buckets', 'exposed', 'facts', 'policy', 'shortfall', 'trim', 'projected_bytes', 'caps'):
            if isinstance(sec, dict) and k in sec:
                v = sec[k]
                s = json.dumps(v)
                print('  ', k, s[:600])
        p = sec.get('picks') if isinstance(sec, dict) else None
        if p:
            for r, v in p.items():
                print('   picks', r, {kk: vv for kk, vv in v.items() if not isinstance(vv, list)} if isinstance(v, dict) else v)
        sk = sec.get('skipped') if isinstance(sec, dict) else None
        if sk:
            print('   skipped', len(sk), collections.Counter((x.get('role'), x.get('reason')[:80]) for x in sk).most_common(6))
for k in plan:
    if k != 'families':
        s = json.dumps(plan[k]); print('#', k, s[:700])
