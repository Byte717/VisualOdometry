"""One table: development raw as is, centred on un-zoomed training photos, and centred plus the -0.045 that Test A measured as the
score's own preference on 360 rooms no model had seen (old-photo models).  Paired change with rooms and scenes resampled."""
import numpy as np
import common as C
from verify import constants
d = np.load(C.HERE / 'clean.npz')
src, grp = d['source'], d['group']
sets = ('arkit_dev', 'hypersim_dev')
rng = np.random.default_rng(0)
def dev(x):
    return np.mean([x[src == n].mean() for n in sets])
def change(x):
    per = [np.array([x[(src == n) & (grp == g)].mean() for g in np.unique(grp[src == n])]) for n in sets]
    b = [np.mean([rng.choice(p, len(p)).mean() for p in per]) for _ in range(10000)]
    return np.mean([p.mean() for p in per]), np.percentile(b, 2.5), np.percentile(b, 97.5)
arms = {'as is': [], 'centred': [], 'centred - .045': []}
for m in C.OURS:
    size, focal = constants(m)
    q = d[m + '_q'].astype(float)
    arms['as is'].append(C.absrel(q))
    arms['centred'].append(C.absrel(q, -size - focal))
    arms['centred - .045'].append(C.absrel(q, -size - focal - .045))
for k, v in arms.items():
    x = np.mean(v, 0) - np.mean(arms['as is'], 0)
    print('%-15s seeds %s mean %.4f sd %.4f | change %+.4f (%+.4f to %+.4f)' % (k, np.round([dev(a) for a in v], 4), np.mean([dev(a) for a in v]), np.std([dev(a) for a in v], ddof=1), *change(x)))
# how much of the constant is needed: stability with 2 photos per room
s = {m: np.median(d[m + '_q'].astype(float), 1) for m in C.OURS}
for m in C.OURS:
    got = []
    for r in range(200):
        per = []
        for n in ('arkit', 'hypersim'):
            i = np.flatnonzero(src == n)
            g = grp[i]
            order = rng.permutation(len(i))
            first = {}
            for j in order:
                first.setdefault(g[j], [])
                if len(first[g[j]]) < 2:
                    first[g[j]].append(s[m][i[j]])
            per.append(np.mean([np.mean(v) for v in first.values()]))
        got.append(np.mean(per))
    print(m, 'constant from 2 photos per room: mean %+.4f, sd over draws %.4f' % (-np.mean(got), np.std(got)))
