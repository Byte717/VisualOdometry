import sys; sys.path.insert(0, '/private/tmp/claude-501/s/183973490038/scratchpad/tb1_review')
import numpy as np, json, gzip
from common import *
Z = json.load(gzip.open(tb.ODDS, 'rt')); z = np.load(tb.NPZ); runs = [str(r) for r in z['runs']]
for s in ['DDAD','KITTI','NYUv2','iBims-1','HAMMER','DIODE','ETH3D']:
    e = np.array(Z['sets'][s]['e']); E = z['E'][z['ds'] == s]
    d = np.abs(E[:, [runs.index(m) for m in tb.FIVE]].T - e)
    # would a shuffled order also pass? check the second-best alignment: any row with a near-duplicate value
    print(s, 'max |diff|', f'{d.max():.2e}', 'rows', e.shape[1])
# camera labels and eligibility table, compact
D, X = data()
names, _ = place_means(*D['KITTI'])
print('U:', [n for n in names if tb.camera(n)=='U'])
print('K:', [n for n in names if tb.camera(n)=='K'])
print('V5 (U):', [n for n in names if tb.camera(n)=='U' and tb.verified_five(n)])
