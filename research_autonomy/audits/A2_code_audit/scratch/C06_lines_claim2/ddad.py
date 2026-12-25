import json, numpy as np
R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
Z = np.load(R+'/results/dimed_errors/errors_44runs.npz'); E, runs, ds, fn = Z['E'], Z['runs'].tolist(), Z['ds'], Z['fn']
J = json.load(open(R+'/experiments/X6_claim1/evidence/recount_x7/recount_seed0.json'))
for s in ('DDAD', 'NYUv2'):
    i = np.flatnonzero(ds == s)
    plc = np.array([int(f.split('/')[1])//80 if s == 'DDAD' else int(f)//8 for f in fn[i]])
    u, k = np.unique(plc, return_inverse=True)
    a = np.mean([E[i, runs.index(m)] for m in ('moge2', 'metricanything_pointmap')], 0); b = np.mean([E[i, runs.index(m)] for m in ('unidepth_v2', 'unik3d')], 0)
    pa, pb = np.bincount(k, a)/np.bincount(k), np.bincount(k, b)/np.bincount(k)
    c = 2*np.mean(pa*pb)/(np.mean(pa**2)+np.mean(pb**2)); x, y = pa-pa.mean(), pb-pb.mean(); cp = 2*np.mean(x*y)/(np.mean(x*x)+np.mean(y*y))
    print(s, 'c %.5f c_place %.5f' % (c, cp), 'recount json:', J['lines'][s]['U']['c'][0], J['lines'][s]['U']['c_place'][0])
