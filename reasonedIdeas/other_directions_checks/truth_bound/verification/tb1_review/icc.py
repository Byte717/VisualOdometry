"""Item 4, is grouping real? Share of place-mean variance between coarser groups (eta^2) vs its permutation distribution."""
import sys; sys.path.insert(0, '/private/tmp/claude-501/s/183973490038/scratchpad/tb1_review')
import numpy as np
from common import *
D, X = data()
def groups(s, place, fn, pl, spec):
    labs = np.unique(place); first = [np.flatnonzero(place == j)[0] for j in labs]
    if s == 'KITTI': g = [pl[i][:10] for i in first]
    elif s == 'NYUv2': g = [int(fn[i]) // spec for i in first]
    elif s == 'DDAD': g = [int(fn[i].split('/')[1]) // spec for i in first]
    elif s == 'iBims-1': g = [fn[i].rsplit('_', 1)[0] for i in first]
    elif s == 'ZEDD': g = [int(fn[i].split('_')[1]) // spec for i in first]
    return np.unique(np.array(g), return_inverse=True)[1]
def eta2(x, g):
    k = g.max() + 1; m = x.mean()
    ssb = sum(((x[g == j].mean() - m) ** 2) * (g == j).sum() for j in range(k))
    return ssb / ((x - m) ** 2).sum()
rng = np.random.default_rng(1)
for s, specs in (('DDAD', (160, 400)), ('KITTI', (0,)), ('NYUv2', (16, 64)), ('iBims-1', (0,)), ('ZEDD', (2, 3, 5))):
    P, place = D[s]; names, M = place_means(P, place)
    sel = eligible(s, names, 'U'); best = sel[int(M[sel].std(axis=1).argmin())]
    for spec in specs:
        g = groups(s, place, X[s]['fn'], X[s]['pl'], spec)
        line = []
        for nm in ('MoGe line', 'Uni line', names[best]):
            x = M[names.index(nm)]
            e = eta2(x, g); perm = np.array([eta2(x, rng.permutation(g)) for _ in range(2000)])
            line.append(f'{nm} eta2 {e:.2f} (perm. mean {perm.mean():.2f}, p {np.mean(perm >= e):.3f})')
        print(f'{s} groups={g.max()+1} spec={spec}: ' + '; '.join(line))
