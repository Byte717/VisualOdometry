import numpy as np, itertools, sys
sys.argv = ['x']
exec(open('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A2_code_audit/scratch/C01_pn1/check2.py').read().split('# part 4')[0])
use = ['moge2', 'moge3', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'depth_pro', 'depthpro2']
E = {m: load(m) for m in use}; K = sorted(set.intersection(*map(set, E.values())))
for a, b in [('moge2', 'unik3d'), ('foundationgeo', 'depthpro2'), ('moge2', 'foundationgeo')]:
    for s in SEVEN:
        ks = [k for k in K if k[0] == s]; x = np.array([E[a][k] for k in ks]); y = np.array([E[b][k] for k in ks])
        pl = np.array([str(site(s, k[1])) for k in ks]); u, inv, cnt = np.unique(pl, return_inverse=True, return_counts=True)
        w = 1/cnt[inv]/len(u); mx, my = w@x, w@y; rp = (w@((x-mx)*(y-my)))/np.sqrt((w@((x-mx)**2))*(w@((y-my)**2)))
        print(a, b, s, len(u), round(np.corrcoef(x, y)[0, 1], 4), round(rp, 4))
