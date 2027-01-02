"""Development photos seen plain, with a 3-pixel and a 13-pixel grey margin, and mirrored: raw, and the size averaged over views."""
import numpy as np
import common as C
v = {n: np.load(C.HERE / f) for n, f in (('clean', 'clean.npz'), ('z0.99', 'dev_z0.99.npz'), ('z0.96', 'dev_z0.96.npz'), ('flip', 'dev_flip.npz'))}
order = {n: {i: j for j, i in enumerate(d['id'])} for n, d in v.items()}
ids = [i for i, s in zip(v['clean']['id'], v['clean']['source']) if s.endswith('_dev')]
src = np.array([v['clean']['source'][order['clean'][i]] for i in ids])
grp = np.array([v['clean']['group'][order['clean'][i]] for i in ids])
at = {n: [order[n][i] for i in ids] for n in v}
def dev(x):
    return [x[src == s].mean() for s in ('arkit_dev', 'hypersim_dev')]
table = {}
for m in ('s0', 's1', 's2'):
    q = {n: d[m + '_q'][at[n]].astype(np.float64) for n, d in v.items()}
    s = {n: np.median(x, 1) for n, x in q.items()}
    arms = {n: C.absrel(q[n]) for n in q}
    # sizes averaged over views, on the plain photo's own shape
    arms['size: plain + z0.99'] = C.absrel(q['clean'], (s['z0.99'] - s['clean']) / 2)
    arms['size: plain + mirror'] = C.absrel(q['clean'], (s['flip'] - s['clean']) / 2)
    arms['size: all four'] = C.absrel(q['clean'], (s['z0.99'] + s['z0.96'] + s['flip'] - 3 * s['clean']) / 4)
    arms['size of z0.99, plain shape'] = C.absrel(q['clean'], s['z0.99'] - s['clean'])
    for k, x in arms.items():
        table.setdefault(k, []).append(x)
    print(m, {k: round(float(np.mean(dev(x))), 4) for k, x in arms.items()})
rng = np.random.default_rng(0)
base = np.mean(table['clean'], 0)
for k, x in table.items():
    x = np.mean(x, 0)
    boot = []
    per = {s: np.array([(x - base)[(src == s) & (grp == g)].mean() for g in np.unique(grp[src == s])]) for s in ('arkit_dev', 'hypersim_dev')}
    boot = [np.mean([rng.choice(p, len(p)).mean() for p in per.values()]) for _ in range(5000)]
    print('%-28s ARKit %.4f Hypersim %.4f mean %.4f  change %+.4f (rooms 95%%: %+.4f to %+.4f)' % (k, *dev(x), np.mean(dev(x)), np.mean(dev(x)) - np.mean(dev(base)), *np.percentile(boot, [2.5, 97.5])))
