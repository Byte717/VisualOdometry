"""Last look at cached numbers: lean per lens group, development lean after centring, and ours (3 seeds) against the copy (2 seeds) under
each treatment, every treatment fitted on un-zoomed training photos only."""
import numpy as np
import common as C
from verify import constants
d = np.load(C.HERE / 'clean.npz')
src, grp, fx = d['source'], d['group'], d['fx']
sets = ('arkit_dev', 'hypersim_dev')
def rooms(x, i):
    return np.mean([x[i & (grp == g)].mean() for g in np.unique(grp[i])])
print('lens groups (fx over width): size lean / focal lean, camera guessed')
wide = fx < 1.0
for m in C.OURS:
    s, df = np.median(d[m + '_q'].astype(float), 1), d[m + '_df'].astype(float)
    print(m, ' '.join('%s %s %+.3f/%+.3f |' % (n, t, rooms(s, (src == n) & w), rooms(df, (src == n) & w)) for n in ('arkit', 'arkit_dev') for t, w in (('landscape', wide), ('upright', ~wide))))
print('development lean after centring')
for m in C.OURS:
    size, focal = constants(m)
    s = np.median(d[m + '_q'].astype(float), 1) - size - focal
    print(m, ' '.join('%s %+.3f' % (n, s[src == n].mean()) for n in sets))
v, t = np.load(C.HERE / 'copy_dev.npz'), np.load(C.HERE / 'copy_train.npz')
at = {i: j for j, i in enumerate(d['id'])}
at = [at[i] for i in v['id']]
dsrc, dgrp, tsrc, tgrp, k = v['source'], v['group'], t['source'], t['group'], list(t['zooms']).index(1.0)
grid = np.arange(-.2, .1501, .01)
def two(x, a, b, names):
    return np.mean([np.mean([x[(a == n) & (b == g)].mean() for g in np.unique(b[a == n])]) for n in names])
def treat(qtrain, a, b, q):
    lean = two(np.median(qtrain, 1), a, b, ('arkit', 'hypersim'))
    best = grid[int(np.argmin([two(C.absrel(qtrain, c), a, b, ('arkit', 'hypersim')) for c in grid]))]
    return {'as is': C.absrel(q), 'centred': C.absrel(q, -lean), 'lowest raw on training': C.absrel(q, best)}
fit = np.isin(src, ('arkit', 'hypersim'))
ours = [treat(d[m + '_q'][fit].astype(float), src[fit], grp[fit], d[m + '_q'][at].astype(float)) for m in C.OURS]
rng = np.random.default_rng(0)
for r in ('own', 'fit'):
    copy = [treat(t['%s_%s_q' % (m, r)][:, k].astype(float), tsrc, tgrp, v['%s_%s_q' % (m, r)][:, 0].astype(float)) for m in ('c0', 'c1')]
    for name in ours[0]:
        a, b = [x[name] for x in ours], [x[name] for x in copy]
        dev = lambda x: np.mean([x[dsrc == n].mean() for n in sets])
        x = np.mean(a, 0) - np.mean(b, 0)
        per = [np.array([x[(dsrc == n) & (dgrp == g)].mean() for g in np.unique(dgrp[dsrc == n])]) for n in sets]
        boot = [np.mean([rng.choice(y, len(y)).mean() for y in per]) for _ in range(5000)]
        print('copy %s, %-22s: ours %.4f (%s) copy %.4f (%s) difference %+.4f (%+.4f to %+.4f)' % (r, name, np.mean([dev(y) for y in a]), ' '.join('%.4f' % dev(y) for y in a),
              np.mean([dev(y) for y in b]), ' '.join('%.4f' % dev(y) for y in b), np.mean([y.mean() for y in per]), *np.percentile(boot, [2.5, 97.5])))
