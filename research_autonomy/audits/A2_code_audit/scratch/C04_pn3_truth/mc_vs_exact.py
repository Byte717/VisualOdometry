"""Replicates part A of paper_numbers_3.py draw for draw (same seed, same order) and prints the Monte Carlo 'at most' value beside its closed form 2 r^2 / (var a + var b)."""
import json, gzip, numpy as np
R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
TABLE4 = {'iBims-1': (100, .69, .73), 'DDAD': (50, .61, .49), 'HAMMER': (7, .60, .77), 'FIORD': (4, .60, .41), 'ZEDD': (46, .55, .71), 'NYUv2': (157, .40, .77), 'DIODE': (20, .30, .14), 'ETH3D': (10, .09, .20), 'RELLIS-3D': (20, -.24, .35), 'KITTI': (28, -.32, .69)}
c_of = lambda a, b: 2*np.mean(a*b)/(np.mean(a*a)+np.mean(b*b)); alone = lambda a, b: float(np.sqrt(max(np.mean((a-a.mean())*(b-b.mean())), 0))); calm = lambda a, b: float(min(a.std(), b.std()))
Z, g = json.load(gzip.open(f'{R}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))['sets'], np.random.default_rng(20261224)
for s, (n, c, cp) in TABLE4.items():
    e, p = np.array(Z[s]['e']), np.array(Z[s]['place']); X = np.array([[e[:2, p == j].mean(), e[2:4, p == j].mean()] for j in np.unique(p)]); a, b = X.T
    w = alone(a, b)
    B = np.array([(alone(*Y.T), calm(*Y.T)) for Y in (X[g.integers(n, size=n)] for _ in range(10000))]); r = min(w, calm(a, b)); z = g.standard_normal(400000)*r; u, v = (z+g.standard_normal(400000)*np.sqrt(max(k.var()-r*r, 0)) for k in (a, b))
    exact = 2*r*r/(a.var()+b.var())
    # MC spread: rerun 200 times with fresh seeds
    h = np.random.default_rng(1); sims = []
    for _ in range(200):
        zz = h.standard_normal(400000)*r; uu, vv = (zz+h.standard_normal(400000)*np.sqrt(max(k.var()-r*r, 0)) for k in (a, b)); sims.append(c_of(uu, vv))
    sims = np.array(sims)
    print(f'{s:10s} MC as run {c_of(u, v):.5f} | exact {exact:.5f} | MC sd {sims.std():.5f} | share of fresh MC runs that round like the exact value {np.mean(np.round(sims+1e-12, 2) == np.round(exact, 2)):.2f} | needed>calm {w > calm(a, b)}')
