"""What the per-photo size error is made of on development photos (camera given: sK, so the focal guess plays no part; and guessed: sU)."""
import numpy as np
import common as C
d = np.load(C.HERE / 'clean.npz')
src, grp, true, fx = d['source'], d['group'], d['true'], d['fx']
S = ('s0', 's1', 's2')
s = {m: np.median(d[m + '_q'], 1).astype(float) for m in S}
k = {m: s[m] - d[m + '_df'] for m in S}
raw = {m: C.absrel(d[m + '_q'].astype(float)) for m in S}
u = np.mean([s[m] for m in S], 0); v = np.mean([k[m] for m in S], 0); r = np.mean([raw[m] for m in S], 0)
for name in ('arkit', 'arkit_dev', 'hypersim', 'hypersim_dev'):
    i = src == name
    g = grp[i]
    rooms = np.unique(g)
    mean = np.array([v[i][g == x].mean() for x in rooms]); n = np.array([(g == x).sum() for x in rooms])
    within = np.average([v[i][g == x].var(ddof=1) for x in rooms if (g == x).sum() > 1], weights=n[n > 1] - 1)
    between = max(0, mean.var(ddof=1) - within / n.mean())
    print('%-13s sK total sd %.3f = rooms %.3f, photos inside a room %.3f' % (name, v[i].std(), between ** .5, within ** .5))
    lt = np.log(true[i]); lp = lt + v[i]
    a, b = np.polyfit(lt, v[i], 1), np.polyfit(lp, v[i], 1)
    print('    true median depth: mean log %.3f sd %.3f; slope of error on true %+.2f, on predicted %+.2f' % (lt.mean(), lt.std(), a[0], b[0]))
    edges = [0, .5, .75, 1, 1.5, 2, 3, 20]
    print('    by true distance  ', ' '.join('%s-%s m n%d s %+.2f raw %.2f |' % (lo, hi, ((true[i] >= lo) & (true[i] < hi)).sum(), u[i][(true[i] >= lo) & (true[i] < hi)].mean() if ((true[i] >= lo) & (true[i] < hi)).any() else np.nan, r[i][(true[i] >= lo) & (true[i] < hi)].mean() if ((true[i] >= lo) & (true[i] < hi)).any() else np.nan) for lo, hi in zip(edges, edges[1:])))
    p = np.exp(lp)
    print('    by predicted dist ', ' '.join('%s-%s m n%d s %+.2f |' % (lo, hi, ((p >= lo) & (p < hi)).sum(), u[i][(p >= lo) & (p < hi)].mean() if ((p >= lo) & (p < hi)).any() else np.nan) for lo, hi in zip(edges, edges[1:])))
    o = np.sort(r[i])[::-1]
    print('    raw %.3f; the worst tenth of photos carry %.0f %% of it; worst 5 photos %.1f %%' % (r[i].mean(), 100 * o[:len(o) // 10].sum() / o.sum(), 100 * o[:5].sum() / o.sum()))
# focal errors on development by lens
for name in ('arkit', 'arkit_dev', 'hypersim_dev'):
    for tag, j in (('landscape', fx < .97), ('upright', fx >= .97)):
        i = (src == name) & j
        if i.any():
            print(name, tag, i.sum(), ' '.join('%s focal %+.3f sd %.3f |' % (m, d[m + '_df'][i].mean(), d[m + '_df'][i].std()) for m in S))
