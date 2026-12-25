import numpy as np
z = np.load('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz')
E, runs, ds, pl = z['E'], z['runs'].astype(str), z['ds'].astype(str), z['pl'].astype(str)
k = ds == 'HAMMER'; u = np.unique(pl[k])
h = {r: np.mean([E[k & (pl == q), j].mean() for q in u]) for j, r in enumerate(runs)}
K23 = [r for r in runs if r.endswith('_withK')]
K25 = K23 + ['metric3d_v2', 'metricanything_depthmap']
for name, S in (('23 by suffix', K23), ('25 incl. suffix-less K runs', K25)):
    v = np.array([h[r] for r in S]); print(name, len(S), 'too far', int((v > 0).sum()), 'smallest %+.3f' % v.min(), 'middle %+.3f' % np.median(v))
