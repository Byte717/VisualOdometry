import numpy as np, collections, re
R='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
z=np.load(f'{R}/results/dimed_errors/errors_44runs.npz')
ds,fn,pl=z['ds'].astype(str),z['fn'].astype(str),z['pl'].astype(str)
print(list(z['runs'].astype(str)))
for s in ['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']:
    k=ds==s; print(s,k.sum(),'places',len(set(pl[k])),'fn ex',fn[k][:3],'pl ex',pl[k][:3])
    # same as fn?
    print('   pl==fn',np.mean(pl[k]==fn[k]))
