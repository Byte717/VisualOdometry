"""Section 3.2 encoder-family correlations (.44/.47 U 8 models; .46/.51 K 8; .47/.43 K 12): photos equal in a set (as coded) vs photos weighted 1/n_place (places equal) vs correlation of place means."""
import itertools, os, sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x12'); os.chdir(RA)
import e28_without_diode as D
E, ds, pl, own, _ = D.read_public()
enc = dict(moge2='v2', moge3='v2', metricanything_pointmap='v2', foundationgeo='v3', unidepth_v2='v2', unik3d='v2', depth_pro='v2', depthpro2='v3', metricanything_depthmap='v3', metric3d_v2='v2', da3_metric='v2', depthvlm='other')
ln = dict(moge2='M', moge3='M', metricanything_pointmap='M', foundationgeo='F', unidepth_v2='U', unik3d='U', depth_pro='D', depthpro2='D', metricanything_depthmap='M', metric3d_v2='3', da3_metric='T', depthvlm='V')
K = lambda m: E[m] if m in ('metric3d_v2', 'metricanything_depthmap') else E[m+'_withK']
def wcorr(x, y, w):
    w = w/w.sum(); mx, my = w@x, w@y; return (w@((x-mx)*(y-my)))/np.sqrt((w@(x-mx)**2)*(w@(y-my)**2))
for what, use, col in (('U 8', list(enc)[:8], lambda m: E[m]), ('K 8', list(enc)[:8], K), ('K 12', list(enc), K)):
    out = {}
    for mode in ('photo', 'placewt', 'placemean'):
        O = {True: [], False: []}
        for a, b in itertools.combinations(use, 2):
            if ln[a] == ln[b]: continue
            r = []
            for s in D.SEVEN:
                k = ds == s; x, y, p = col(a)[k], col(b)[k], pl[k]
                if mode == 'photo': r.append(np.corrcoef(x, y)[0, 1])
                elif mode == 'placewt': u, j, c = np.unique(p, return_inverse=True, return_counts=True); r.append(wcorr(x, y, 1/c[j]))
                else: u = np.unique(p); r.append(np.corrcoef([x[p == q].mean() for q in u], [y[p == q].mean() for q in u])[0, 1])
            O[enc[a] == enc[b]].append(np.mean(r))
        out[mode] = f'same {np.mean(O[True]):.3f} ({len(O[True])}) other {np.mean(O[False]):.3f} ({len(O[False])})'
    print(what, out)
