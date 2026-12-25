import numpy as np
Z = np.load('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz'); E, runs, ds, fn = Z['E'], Z['runs'].tolist(), Z['ds'], Z['fn']
i = ds == 'NYUv2'
for sfx in ('', '_withK'):
    c = lambda m: E[i, runs.index(m+sfx)]
    a = (c('moge2')+c('metricanything_pointmap'))/2; b = (c('unidepth_v2')+c('unik3d'))/2
    ac, bc = a-a.mean(), b-b.mean()
    site = np.array([int(f)//8 for f in fn[i]]); u, s = np.unique(site, return_inverse=True)
    pa, pb = np.bincount(s, a)/np.bincount(s), np.bincount(s, b)/np.bincount(s)
    print(sfx or 'U', 'per photo centred', repr(np.sqrt(np.mean(ac*bc))), 'per photo raw', round(np.sqrt(np.mean(a*b)), 4), 'per place centred', round(np.sqrt(np.mean((pa-pa.mean())*(pb-pb.mean()))), 4))
