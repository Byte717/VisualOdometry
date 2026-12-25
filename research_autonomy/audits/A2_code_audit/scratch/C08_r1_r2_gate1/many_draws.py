"""Gate 1 percentile intervals with many draws (same counting as gates.py: photos equal in site, sites in family, families equal)."""
import json, collections, numpy as np
def sites(fams, a, b):
    out = {}
    for f in fams:
        S = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in map(json.loads, open(f'g1/{f}/arms.jsonl')):
            if r['arm'] in (a, b): S[r['scene']][r['arm']].append(abs(r['e_med']))
        out[f] = np.array([[np.mean(v[a]), np.mean(v[b])] for v in S.values()])
    return out
g = np.random.default_rng(1)
def ci(X, n=200000):
    pt = [x.mean(0) for x in X.values()]; P = np.mean(pt, 0)
    D = np.mean([ (g.multinomial(len(x), np.full(len(x), 1/len(x)), size=n)/len(x)) @ x for x in X.values()], 0)
    f = lambda M: 100*(1-M[..., 0]/M[..., 1]); return round(float(f(P)), 2), [round(float(v), 2) for v in np.percentile(f(D), [2.5, 97.5])]
for name, fams, b in [('Table1 ALL', ['zedd','rellis','fiord'], 'metricanything_pointmap/U'), ('without RELLIS', ['zedd','fiord'], 'metricanything_pointmap/U'), ('without ZEDD', ['rellis','fiord'], 'metricanything_pointmap/U'),
                      ('vs unik3d', ['zedd','rellis','fiord'], 'unik3d/U'), ('ZEDD only', ['zedd'], 'metricanything_pointmap/U')]:
    print(name, ci(sites(fams, 'ensemble/U', b)))
