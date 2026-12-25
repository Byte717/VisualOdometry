import numpy as np, collections
z=np.load('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz')
ds=z['ds'].astype(str); pl=z['pl'].astype(str); fn=z['fn'].astype(str)
for s in sorted(set(ds)):
    k=ds==s; print(s, k.sum(), 'places', len(set(pl[k])), list(pl[k][:2]), list(fn[k][:2]))
print(list(z['runs']))
