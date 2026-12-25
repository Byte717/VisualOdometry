import numpy as np, collections
z = np.load('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz')
ds, fn, pl = z['ds'].astype(str), z['fn'].astype(str), z['pl'].astype(str)
print(list(z['runs']))
for s in ['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']:
    k = ds==s
    print(s, k.sum(), 'places', len(set(pl[k])), 'fn', fn[k][:3], 'pl', pl[k][:3])
k = ds=='DIODE'
print(sorted(set(pl[k])))
print(np.isfinite(z['E']).all(1).sum())
