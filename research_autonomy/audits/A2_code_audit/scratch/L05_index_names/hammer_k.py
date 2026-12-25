import numpy as np
z = np.load('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz')
E, runs, ds, pl = z['E'], z['runs'].astype(str), z['ds'].astype(str), z['pl'].astype(str)
k = ds == 'HAMMER'; u = np.unique(pl[k])
for j, r in enumerate(runs):
    v = np.mean([E[k & (pl == q), j].mean() for q in u])
    tag = 'K' if r.endswith('_withK') or r in ('metric3d_v2', 'metricanything_depthmap') else 'U'
    print(f'{r:32s} {tag} HAMMER mean signed (places equal) {v:+.3f}')
