"""Reads clean.npz: where the lean sits (training against development photos), what one or two constants fitted on training photos do
to development, how much of the per-photo size error the seeds share.  No model runs here."""
import numpy as np

import common as C

d = np.load(C.HERE / 'clean.npz')
src, grp = d['source'], d['group']
SETS = ('arkit', 'hypersim', 'arkit_dev', 'hypersim_dev')
S = ('s0', 's1', 's2')
q = {m: d[m + '_q'].astype(np.float64) for m in S}
df = {m: d[m + '_df'].astype(np.float64) for m in S}
s = {m: np.median(q[m], 1) for m in S}
k = {m: s[m] - df[m] for m in S}


def by_room(v, i):
    g = grp[i]
    r = np.array([v[i][g == x].mean() for x in np.unique(g)])
    return r.mean(), r.std(ddof=1) / len(r) ** .5


def dev(shift, m, known=False):
    """Development raw: mean of the two sets, after adding `shift` (one number, or one per photo) to log depth."""
    out = []
    for name in ('arkit_dev', 'hypersim_dev'):
        i = src == name
        base = q[m][i] - (df[m][i][:, None] if known else 0)
        out.append(C.absrel(base, shift[i] if np.ndim(shift) else shift).mean())
    return out + [float(np.mean(out))]


print('LEAN (mean over rooms, standard error over rooms): size with camera guessed | focal guess | size with camera given; |s| guessed / given')
for name in SETS:
    i = src == name
    for m in S:
        print('%-13s n%4d %s  sU %+.3f +-%.3f   df %+.3f +-%.3f   sK %+.3f +-%.3f   |sU| %.3f |sK| %.3f sd %.3f raw %.4f' % (
            name, i.sum(), m, *by_room(s[m], i), *by_room(df[m], i), *by_room(k[m], i), np.abs(s[m][i]).mean(), np.abs(k[m][i]).mean(), s[m][i].std(), C.absrel(q[m][i]).mean()))

grid = np.arange(-.3, .2001, .005)


def best(i, m, weights=None):
    """constant with the lowest raw on photos i, rooms weighted equally"""
    g = grp[i]
    w = np.array([1 / (g == x).sum() for x in g])
    curve = [np.average(C.absrel(q[m][i], c), weights=w) for c in grid]
    return float(grid[int(np.argmin(curve))])


print('\nCONSTANTS fitted on training photos (clean, equal weight per room; sets weighted equally), applied to development')
for m in S:
    a, h = src == 'arkit', src == 'hypersim'
    lean = -(by_room(s[m], a)[0] + by_room(s[m], h)[0]) / 2
    ga = np.array([np.mean([C.absrel(q[m][a & (grp == x)], c).mean() for x in np.unique(grp[a])]) for c in grid[20:61:2]])
    gh = np.array([np.mean([C.absrel(q[m][h & (grp == x)], c).mean() for x in np.unique(grp[h])]) for c in grid[20:61:2]])
    score = float(grid[20:61:2][int(np.argmin(ga + gh))])
    oracle = [float(grid[int(np.argmin([dev(c, m)[j] for c in grid]))]) for j in range(3)]
    foc = -(by_room(df[m], a)[0] + by_room(df[m], h)[0]) / 2
    print(m, 'as is %.4f %.4f = %.4f' % tuple(dev(0., m)), '| minus training lean %+.3f: %.4f %.4f = %.4f' % (lean, *dev(lean, m)),
          '| score constant from training %+.3f: %.4f' % (score, dev(score, m)[2]), '| focal only %+.3f: %.4f' % (foc, dev(foc, m)[2]),
          '| dev oracle constant %+.3f: %.4f' % (oracle[2], dev(oracle[2], m)[2]), '| camera given %.4f' % dev(0., m, True)[2])

print('\nPER-PHOTO ERROR shared between seeds (development)')
for name in ('arkit_dev', 'hypersim_dev'):
    i = src == name
    c = np.corrcoef([s[m][i] for m in S])
    ck = np.corrcoef([k[m][i] for m in S])
    mean = np.mean([s[m][i] - s[m][i].mean() for m in S], 0)
    single = np.mean([np.abs(s[m][i] - s[m][i].mean()).mean() for m in S])
    print(name, 'corr between seeds U %.2f %.2f %.2f, K %.2f %.2f %.2f' % (c[0, 1], c[0, 2], c[1, 2], ck[0, 1], ck[0, 2], ck[1, 2]),
          '| |s| without lean: single %.3f, average of the three seeds %.3f' % (single, np.abs(mean).mean()))
for m in S:
    centred = np.mean([s[n] for n in S], 0)
    print(m, 'raw with this seed\'s shape and the three seeds\' mean size: %.4f %.4f = %.4f' % tuple(dev(centred - s[m], m)))
