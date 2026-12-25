import numpy as np
z = np.load('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz')
E, runs, ds, pl = z['E'], list(z['runs'].astype(str)), z['ds'].astype(str), z['pl'].astype(str)
k = ds == 'HAMMER'
for r in ('metricanything_depthmap', 'metric3d_v2', 'metricanything_pointmap_withK'):
    j = runs.index(r); print(r, {q: round(float(E[k & (pl == q), j].mean()), 3) for q in np.unique(pl[k])})
