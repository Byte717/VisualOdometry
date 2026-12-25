"""M639.8 / M639.w1: NYUv2, ETH3D, DIODE uncut (E020), true camera, constant .0407:
how often the 95% interval lies below 0, by number of draws B and seeds."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import draws, CONST, RA
REPO = os.path.dirname(RA)
E020 = os.path.join(REPO, 'research_reset/experiments/E020_camera_consistency')
coh = json.load(open(os.path.join(REPO, 'DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json')))['domains']
rows = {}
for line in open(os.path.join(E020, 'records_moge2_vitl.jsonl')):
    r = json.loads(line)
    dom, k = r['sample_id'].rsplit('_', 1)
    src = coh[dom]['entries'][int(k)]['source']
    s = {'nyu': 'NYUv2', 'kitti': 'KITTI', 'eth3d': 'ETH3D', 'diode_indoor': 'DIODE', 'diode_outdoor': 'DIODE'}[dom]
    if s == 'NYUv2':
        place = 'b%d' % (int(src) // 8)
    elif s == 'DIODE':
        place = '/'.join(src.split('/')[1:4])
    else:
        place = src.split('/')[0]
    rows.setdefault(s, []).append((place, r['full_K']['log_scale']))
out = {}
for s in ('NYUv2', 'ETH3D', 'DIODE'):
    places = sorted(set(p for p, _ in rows[s]))
    pi = np.array([places.index(p) for p, _ in rows[s]])
    e = np.array([x for _, x in rows[s]])
    n = len(places)
    c = np.bincount(pi, minlength=n)
    ref = np.bincount(pi, weights=np.abs(e), minlength=n) / c
    mod = np.bincount(pi, weights=np.abs(e + CONST), minlength=n) / c
    res = {}
    for B in (1000, 2000, 4000, 10000):
        his, los = [], []
        for sd in range(1000, 1200):
            C = draws({'x': n}, ['x'], sd * 7 + B, B)['x']
            g = 100 * (1 - (C @ mod) / (C @ ref))
            lo, hi = np.percentile(g, [2.5, 97.5])
            his.append(hi); los.append(lo)
        his = np.array(his); los = np.array(los)
        first20 = int(np.sum(his[:20] < 0) + np.sum(los[:20] > 0))
        res[B] = {'p_excl0': float(np.mean((his < 0) | (los > 0))), 'expected_of20': float(20 * np.mean((his < 0) | (los > 0))),
                  'first20_count': first20, 'hi_mean': float(his.mean()), 'hi_sd': float(his.std(ddof=1)),
                  'lo_mean': float(los.mean()), 'lo_sd': float(los.std(ddof=1)),
                  'counts_in_10_groups_of_20': [int(np.sum((his[i:i+20] < 0) | (los[i:i+20] > 0))) for i in range(0, 200, 20)]}
    out[s] = {'n_places': n, 'n_photos': len(e), 'byB': res}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's6_seeds_out.json'), 'w'), indent=1)
for s, v in out.items():
    print(s, v['n_places'], v['n_photos'])
    for B, r in v['byB'].items():
        print('  B', B, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items()})
