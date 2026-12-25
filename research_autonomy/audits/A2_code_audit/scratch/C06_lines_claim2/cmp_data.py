import numpy as np
A = np.load('/private/tmp/claude-501/s/926784174036/scratchpad/lines_A/e.npz')
Z = np.load('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz')
print(A.files, A['E'].shape, len(A['runs']))
print('runsA', list(A['runs']))
ra = A['runs'].tolist(); rz = Z['runs'].tolist()
ka = [s+'|'+n for s, n in zip(A['sets'], A['names'])]
kz = [s+'|'+n for s, n in zip(Z['ds'], Z['fn'])]
print('n photos', len(ka), len(kz), 'same set', set(ka)==set(kz))
iz = {k:i for i,k in enumerate(kz)}
idx = np.array([iz[k] for k in ka])
common = [r for r in ra if r in rz]
d = max(np.nanmax(np.abs(A['E'][:, ra.index(r)] - Z['E'][idx, rz.index(r)])) for r in common)
print('max diff common runs', d, len(common))
print('nan A', np.isnan(A['E']).sum(), 'nan Z', np.isnan(Z['E']).sum())
# places per set
for s in ['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']:
    i = A['sets']==s
    print(s, i.sum(), len(np.unique(A['places'][i])), A['places'][i][:2])
