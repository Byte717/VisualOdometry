import numpy as np, collections
z = np.load('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz')
E, runs, ds, pl, fn = z['E'], z['runs'].astype(str), z['ds'].astype(str), z['pl'].astype(str), z['fn'].astype(str)
print(E.shape, collections.Counter(ds))
bad = ~np.isfinite(E)
for j, r in enumerate(runs):
    if bad[:, j].any():
        print(r, dict(collections.Counter(ds[bad[:, j]])))
ok = np.isfinite(E).all(1)
print('photos with all 44:', ok.sum(), 'dropped', (~ok).sum(), dict(collections.Counter(ds[~ok])))
# nonpositive or inf?
print('nonfinite count', bad.sum())
