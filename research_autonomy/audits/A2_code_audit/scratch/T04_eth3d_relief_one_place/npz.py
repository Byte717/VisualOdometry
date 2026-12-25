import numpy as np, collections
z=np.load('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz')
print(z.files)
ds,fn,pl=z['ds'].astype(str),z['fn'].astype(str),z['pl'].astype(str)
k=ds=='ETH3D'; print(collections.Counter(pl[k])); print(fn[k][:3]); print(z['E'].shape, np.isfinite(z['E'][k]).all(1).sum())
