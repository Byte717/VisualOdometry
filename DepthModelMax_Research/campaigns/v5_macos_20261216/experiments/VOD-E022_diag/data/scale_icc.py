import csv, math, collections, sys
import numpy as np
path = sys.argv[1]
rows = [r for r in csv.DictReader(open(path)) if r['mode'] == 'U' and r['status'] == 'ok']
print('U ok rows', len(rows), 'groups', len({(r['family'], r['group']) for r in rows}))
def icc(vals_by_group):
    # one-way ANOVA ICC(1) with unequal group sizes
    groups = [np.asarray(v, float) for v in vals_by_group.values() if len(v) > 0]
    N = sum(len(g) for g in groups); k = len(groups)
    grand = np.concatenate(groups).mean()
    ssb = sum(len(g)*(g.mean()-grand)**2 for g in groups); ssw = sum(((g-g.mean())**2).sum() for g in groups)
    msb = ssb/(k-1); msw = ssw/(N-k)
    n0 = (N - sum(len(g)**2 for g in groups)/N)/(k-1)
    r = (msb-msw)/(msb+(n0-1)*msw)
    m = N/k
    neff = N/(1+(m-1)*max(r, 0))
    return dict(N=N, k=k, icc=round(r, 3), sd_between=round(math.sqrt(max((msb-msw)/n0, 0)), 4), sd_within=round(math.sqrt(msw), 4), n_eff=round(neff, 1))
for col, f in (('log_metric_scale', lambda v: float(v)), ('pred_fx_n', lambda v: math.log(float(v)))):
    allg = collections.defaultdict(list); fam = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        try: v = f(r[col])
        except Exception: continue
        if not math.isfinite(v): continue
        allg[(r['family'], r['group'])].append(v); fam[r['family']][r['group']].append(v)
    print(col, '(log)' if col == 'pred_fx_n' else '', 'pooled', icc(allg))
    for fa, g in sorted(fam.items()): print('   ', fa, icc(g))
