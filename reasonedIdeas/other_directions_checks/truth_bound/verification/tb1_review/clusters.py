"""Item 4: are Table 4's place units a threat to the redraw-based upper end U?
(i) cluster redraw: same places and same SD_r, but redraw coarser groups of places (all places of a drawn group kept);
(ii) coarser places: place means, S and U all recomputed on coarser units."""
import sys; sys.path.insert(0, '/private/tmp/claude-501/s/183973490038/scratchpad/tb1_review')
import numpy as np
from common import *
D, X = data()
B = 20000

def groupings(s, place, fn, pl):
    labs = np.unique(place)
    first = {j: np.flatnonzero(place == j)[0] for j in labs}
    G = {}
    if s == 'NYUv2':
        num = np.array([int(f) for f in fn])
        for k in (16, 32, 64, 128):
            G[f'photo//{k}'] = num // k
    if s == 'DDAD':
        num = np.array([int(f.split('/')[1]) for f in fn])
        for k in (160, 400, 800):
            G[f'frame//{k}'] = num // k
    if s == 'KITTI':
        G['day'] = np.array([p[:10] for p in pl])
        G['day, 09_26 split in 4 by drive order'] = np.array([p[:10] + ('' if not p.startswith('2011_09_26') else str(sorted(set(q for q in pl if q.startswith('2011_09_26'))).index(p) * 4 // 21)) for p in pl])
    if s == 'iBims-1':
        G['room type'] = np.array([f.rsplit('_', 1)[0] for f in fn])
    if s == 'ZEDD':
        num = np.array([int(f.split('_')[1]) for f in fn])
        for k in (2, 3, 5, 10):
            G[f'id//{k}'] = num // k
    # map photo-level grouping to place-level cluster ids (check that places nest in groups)
    out = {}
    for name, gphoto in G.items():
        cl = []
        ok = True
        for j in labs:
            u = np.unique(gphoto[place == j])
            if len(u) > 1: ok = False
            cl.append(u[0])
        out[name] = (np.array(cl), gphoto, ok)
    return out

for s in ['DDAD', 'KITTI', 'NYUv2', 'iBims-1', 'ZEDD']:
    P, place = D[s]
    names, M = place_means(P, place)
    S, V, cp = S_V(names, M)
    sel = eligible(s, names, 'U')
    Ms = M[sel]
    g = np.random.default_rng(20261224)
    U0, i0 = U_place(Ms, g, B)
    print(f'== {s}: {M.shape[1]} places, S {S:.4f}, camera unknown R={len(sel)}: U place redraw {U0:.4f} ({names[sel[i0]]}) -> {"PASS" if U0 < S else "no pass"}')
    for name, (cl, gphoto, ok) in groupings(s, place, X[s]['fn'], X[s]['pl']).items():
        k = len(np.unique(cl))
        g = np.random.default_rng(20261224)
        Uc, ic = U_cluster(Ms, cl, g, B)
        # (ii) recompute on coarser places
        names2, M2 = place_means(P, gphoto)
        S2, V2, cp2 = S_V(names2, M2)
        sel2 = eligible(s, names2, 'U')
        sd2 = M2[sel2].std(axis=1)
        g = np.random.default_rng(20261224)
        U2, i2 = U_place(M2[sel2], g, B) if M2.shape[1] >= 3 else (float('nan'), 0)
        print(f'   {name:38s} {k:3d} groups{"" if ok else " (places not nested!)"} | (i) cluster redraw U {Uc:.4f} ({names[sel[ic]]}) -> {"PASS" if Uc < S else "no pass"}'
              f' | (ii) coarser places: S {S2:.4f}, c_place {cp2:.2f}, min SD {sd2.min():.4f} ({names2[sel2[int(sd2.argmin())]]}), U {U2:.4f} -> {"PASS" if U2 < S2 else "no pass"}')
