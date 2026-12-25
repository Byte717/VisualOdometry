import sys; sys.path.insert(0,'/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/x12')
import numpy as np, e28_without_diode as D
E, ds, pl, own, bad = D.read_public()
print('bad', bad, 'n', len(ds), 'runs', len(E))
for s in D.SEVEN:
    k = ds==s; print(s, k.sum(), 'block places', len(np.unique(pl[k])), 'own', len(np.unique(own[k])), 'eg', pl[k][:2], own[k][:2])
