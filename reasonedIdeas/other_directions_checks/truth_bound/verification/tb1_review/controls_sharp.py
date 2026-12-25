"""Item 2: is the positive control a real test? Reproduce it, then sharper versions:
 lam  = model part shrunk: rows = mean_r + lam*(row_r - mean_r) - delta  (lam=1 is the PREREG control)
 kind = iid per place (PREREG), clustered (one delta per coarser group), heavy-tailed (t3 scaled to SD S)
Coverage: U >= realised SD of delta over places. Also 'could pass' = share of plants with U < S."""
import sys; sys.path.insert(0, '/private/tmp/claude-501/s/183973490038/scratchpad/tb1_review')
import numpy as np
from common import *
D, X = data()
N, B = 200, 2000

def clus(s, place, fn, pl):
    labs = np.unique(place); first = [np.flatnonzero(place == j)[0] for j in labs]
    if s == 'KITTI': g = np.array([pl[i][:10] for i in first])
    elif s == 'NYUv2': g = np.array([int(fn[i]) // 64 for i in first])
    elif s == 'DDAD': g = np.array([int(fn[i].split('/')[1]) // 400 for i in first])
    elif s == 'iBims-1': g = np.array([fn[i].rsplit('_', 1)[0] for i in first])
    elif s == 'ZEDD': g = np.array([int(fn[i].split('_')[1]) // 5 for i in first])
    return np.unique(g, return_inverse=True)[1]

for s in ['DDAD', 'KITTI', 'NYUv2', 'iBims-1', 'ZEDD']:
    P, place = D[s]
    names, M = place_means(P, place)
    S, V, cp = S_V(names, M)
    sel = eligible(s, names, 'U'); Ms = M[sel]; R = len(sel); n = Ms.shape[1]
    cl = clus(s, place, X[s]['fn'], X[s]['pl']); k = cl.max() + 1
    mu = Ms.mean(axis=1, keepdims=True)
    print(f'== {s}: n={n}, S={S:.4f}, R={R}, smallest SD {Ms.std(axis=1).min():.4f}, clusters for "clustered": {k}')
    for kind in ('iid', 'clustered', 'heavy'):
        for lam in (1.0, 0.5, 0.25):
            g = np.random.default_rng(7)
            cov = 0; could = 0; ratios = []
            for p in range(N):
                if kind == 'iid': d = g.normal(0, S, n)
                elif kind == 'clustered': d = g.normal(0, S, k)[cl]
                else: d = g.standard_t(3, n) * S / np.sqrt(3)
                rows = mu + lam * (Ms - mu) - d
                Uk = float(tb.boot_upper(rows, g.integers(n, size=(B, n)), 1 - .05 / R).min())
                cov += Uk >= d.std(); could += Uk < S; ratios.append(Uk / d.std())
            print(f'   {kind:9s} lam {lam:4.2f}: covered {cov:3d}/200 {"ok" if cov >= 190 else "FAILS"}; U/planted SD min {min(ratios):.2f}; plants with U < S (a PASS would be printed): {could}')
