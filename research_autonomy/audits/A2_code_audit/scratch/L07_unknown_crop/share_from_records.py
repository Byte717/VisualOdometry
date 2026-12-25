"""L07: share of the field kept by the loader, from X22 records (fov_true of frame W and L, moge2, U), split into shape and turn. Assumes fx = fy (square pixels)."""
import json, math, collections, sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
SIZE = dict(NYUv2=(640, 480), KITTI=(750, 375), ETH3D=(2048, 1365), DDAD=(1400, 700), HAMMER=(1664, 832)) | {'iBims-1': (640, 480)}
R = {}
for f in ('moge2_1', 'moge2_2'):
    for r in map(json.loads, open(f'{RA}/results/x22/{f}.jsonl')):
        if r['cam'] == 'U': R[r['set'], r['id'], r['frame']] = r
out = collections.defaultdict(list)
for (s, i, fr), r in R.items():
    if fr != 'L': continue
    w = R[s, i, 'W']; rows, cols = w['fed']; Hf = 2*math.tan(math.radians(w['fov_true'])/2); Vf = Hf*rows/cols; a = SIZE[s][0]/SIZE[s][1]
    th = 2*math.tan(math.radians(r['fov_true'])/2); share = th*th/a/(Hf*Vf); s0 = min(Hf, Vf*a)**2/a/(Hf*Vf)
    out[s].append((share, s0, share/s0, rows))
for s, v in out.items():
    v = np.array(v); print(f'{s}: {len(v)} photos with L; share kept middle {np.median(v[:,0]):.3f} (min {v[:,0].min():.3f}); shape alone middle {np.median(v[:,1]):.3f}; turn part middle {np.median(v[:,2]):.3f}; rows {collections.Counter(v[:,3].astype(int).tolist())}')
    if s == 'DDAD':
        for r_ in sorted(set(v[:,3])): k = v[:,3] == r_; print(f'   rows {int(r_)}: n {k.sum()}, share {np.median(v[k,0]):.3f}, shape {np.median(v[k,1]):.3f}, turn {np.median(v[k,2]):.3f}')
