"""Count rows (kind C) from raw records: X22 photo counts and stored sizes, X17 photo counts, runs not re-run."""
import collections
import json

import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from load import load, X17, MODELS, SETS6

out = {}
data, recs, runs, z = load()

# --- X22 whole photos
W = [r for r in recs if r['frame'] == 'W' and r['model'] in MODELS]
photos = set((r['set'], r['id']) for r in W)
out['n_whole_photos'] = len(photos)
out['n_whole_sets'] = len(set(s for s, _ in photos))
out['whole_sets'] = sorted(set(s for s, _ in photos))
per_set = collections.Counter(s for s, _ in photos)
out['whole_per_set'] = dict(per_set)
# every model x cam covers every photo?
cov = collections.Counter((r['model'], r['cam']) for r in W)
out['whole_cov_model_cam'] = {'%s/%s' % k: v for k, v in cov.items() if k[1] in ('U', 'K')}

# stored size: the 'fed' field of frame W (H, W) - checked to be identical across models and cameras
fed = collections.defaultdict(set)
for r in W:
    fed[(r['set'], r['id'])].add(tuple(r['fed']))
multi = sum(1 for v in fed.values() if len(v) > 1)
out['W_fed_inconsistent_photos'] = multi
nyu = collections.Counter(next(iter(fed[p])) for p in photos if p[0] == 'NYUv2')
ddad = collections.Counter(next(iter(fed[p])) for p in photos if p[0] == 'DDAD')
out['NYUv2_fed_HW'] = {str(k): v for k, v in nyu.items()}
out['DDAD_fed_HW'] = {str(k): v for k, v in ddad.items()}
ddad_rows = collections.Counter(next(iter(fed[p]))[0] for p in photos if p[0] == 'DDAD')
out['DDAD_rows'] = {str(k): v for k, v in ddad_rows.items()}
out['DDAD_n'] = sum(ddad_rows.values())
out['DDAD_790_or_973'] = ddad_rows.get(790, 0) + ddad_rows.get(973, 0)
out['DDAD_1216'] = ddad_rows.get(1216, 0)

# --- loader-cut subsample (frame L)
L = [r for r in recs if r['frame'] == 'L' and r['model'] in MODELS]
Lsets = collections.defaultdict(set)
for r in L:
    Lsets[(r['model'], r['cam'])].add((r['set'], r['id']))
sizes = {'%s/%s' % k: len(v) for k, v in Lsets.items()}
out['L_per_model_cam'] = sizes
allL = set.union(*Lsets.values())
same = all(v == allL for v in Lsets.values())
out['L_n_photos'] = len(allL)
out['L_same_for_all'] = same
out['L_per_set'] = dict(collections.Counter(s for s, _ in allL))

# --- runs of section 5.5: published runs other than MoGe-2 with both an unknown- and a true-camera version
base = sorted(set(r for r in runs if not r.endswith('_withK')))
both = [r for r in base if r + '_withK' in runs and r != 'moge2']
out['published_runs_both_cams_excl_moge2'] = both
out['n_18'] = len(both)
rerun = [m for m in MODELS if m != 'moge2' and m in both]
out['rerun_in_x22'] = rerun
out['not_rerun'] = len(both) - len(rerun)

# --- X17
X = [json.loads(l) for l in open(X17)]
out['x17_n_ids'] = len(set(r['id'] for r in X))
out['x17_L_ids'] = len(set(r['id'] for r in X if r['frame'] == 'L'))
out['x17_W_ids'] = len(set(r['id'] for r in X if r['frame'] == 'W'))
out['x17_ids_with_old'] = len(set(r['id'] for r in X if r.get('old') is not None))
out['x17_drives'] = len(set(r['scene'] for r in X))
x17ids = set(r['id'] for r in X)
# all KITTI? (ids look like KITTI drive paths; check they are among KITTI photos of the benchmark)
kit = set(data['KITTI']['fn'])
out['x17_ids_in_KITTI_benchmark'] = len(x17ids & kit)
mn = set(r['id'] for r in recs if r['model'] == 'moge2_normal' and r['frame'] == 'W')
out['x22_moge2_normal_W_ids'] = len(mn)
out['x22_moge2_normal_same_as_x17'] = (mn == x17ids)

print(json.dumps(out, indent=1, default=str))
json.dump(out, open('counts.json', 'w'), indent=1, default=str)
