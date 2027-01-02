"""The MoGe-2 copy: does its size jump at the border too, and what does the same constant do for it?  Then ours against the copy, both centred."""
import numpy as np
import common as C
from verify import constants
t, v = np.load(C.HERE / 'copy_train.npz'), np.load(C.HERE / 'copy_dev.npz')
z = list(t['zooms'])
src, grp = t['source'], t['group']
def rooms(x, i):
    ok = i & np.isfinite(x)
    return np.mean([x[ok & (grp == g)].mean() for g in np.unique(grp[ok])])
def both(x):
    return rooms(x, src == 'arkit'), rooms(x, src == 'hypersim')
dsrc, dgrp = v['source'], v['group']
def dev(q, shift):
    return [C.absrel(q[dsrc == n], shift).mean() for n in ('arkit_dev', 'hypersim_dev')]
store = {}
for m in ('c0', 'c1'):
    for r in ('own', 'fit'):
        q, df = t['%s_%s_q' % (m, r)].astype(float), t['%s_%s_df' % (m, r)].astype(float)
        s = np.median(q, 2)
        line = ' '.join('z%.2f size %+.3f/%+.3f focal %+.3f/%+.3f |' % (zz, *both(s[:, k]), *both(df[:, k])) for k, zz in enumerate(z) for _ in [0])
        print(m, r, 'training photos (ARKit/Hypersim):', line)
        a, b = z.index(1.0), z.index(.99)
        for n, x in (('size', s), ('focal', df)):
            j = x[:, a] - x[:, b]
            j = j[np.isfinite(j)]
            print('     jump at the border, %s: %+.4f +- %.4f' % (n, j.mean(), j.std() / len(j) ** .5))
        lean = np.mean(both(s[:, a]))
        grid = np.arange(-.2, .1501, .01)
        curve = [np.mean(both(C.absrel(q[:, a], c))) for c in grid]
        score = grid[int(np.argmin(curve))]
        p = v['%s_%s_q' % (m, r)][:, 0].astype(float)
        res = {'as is': dev(p, 0), 'lean %+.3f' % -lean: dev(p, -lean), 'score constant %+.2f' % score: dev(p, score), 'lean and -.045': dev(p, -lean - .045)}
        orc = min((np.mean(dev(p, c)), c) for c in grid)
        print('     dev:', ' | '.join('%s %.4f %.4f = %.4f' % (k, *x, np.mean(x)) for k, x in res.items()), '| dev oracle %+.2f %.4f' % (orc[1], orc[0]))
        store[m, r] = {'raw': C.absrel(p), 'lean': C.absrel(p, -lean), 'less': C.absrel(p, -lean - .045)}
d = np.load(C.HERE / 'clean.npz')
ids = {i: j for j, i in enumerate(d['id'])}
at = [ids[i] for i in v['id']]
ours = {}
for m in ('s0', 's1', 's2'):
    size, focal = constants(m)
    q = d[m + '_q'][at].astype(float)
    ours[m] = {'raw': C.absrel(q), 'lean': C.absrel(q, -size - focal), 'less': C.absrel(q, -size - focal - .045)}
rng = np.random.default_rng(0)
print('\nOURS minus COPY, seeds 0 and 1, rooms resampled')
for r in ('own', 'fit'):
    for k in ('raw', 'lean', 'less'):
        x = np.mean([ours['s0'][k] - store['c0', r][k], ours['s1'][k] - store['c1', r][k]], 0)
        per = [np.array([x[(dsrc == n) & (dgrp == g)].mean() for g in np.unique(dgrp[dsrc == n])]) for n in ('arkit_dev', 'hypersim_dev')]
        boot = [np.mean([rng.choice(y, len(y)).mean() for y in per]) for _ in range(5000)]
        one = [np.mean([y[dsrc == n].mean() for n in ('arkit_dev', 'hypersim_dev')]) for y in (ours['s0'][k] - store['c0', r][k], ours['s1'][k] - store['c1', r][k])]
        print('copy readout %s, %-4s: %+.4f (%+.4f to %+.4f), by seed %+.4f %+.4f' % (r, k, np.mean([y.mean() for y in per]), *np.percentile(boot, [2.5, 97.5]), *one))
