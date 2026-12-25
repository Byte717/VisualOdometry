import itertools, re
import numpy as np
Z = np.load('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz')
E, runs, ds, pl, fn = Z['E'], Z['runs'].tolist(), Z['ds'], Z['pl'], Z['fn']
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
col = lambda r: E[:, runs.index(r)]
# show pl definitions per set
for s in SEVEN:
    i = ds == s; print(s, i.sum(), len(np.unique(pl[i])), pl[i][:3], fn[i][:3])
def place_T(s, f, p):   # Table 3 counting: NYUv2, DDAD photos are places
    return f if s in ('NYUv2', 'DDAD') else p
def err(x, placefun):
    out = []
    for s in SEVEN:
        i = np.flatnonzero(ds == s); d = {}
        for j in i: d.setdefault(placefun(s, fn[j], pl[j]), []).append(abs(x[j]))
        out.append(np.mean([np.mean(v) for v in d.values()]))
    return np.mean(out)
LINES = {'MoGe': ['moge2', 'moge3', 'metricanything_pointmap'], 'Uni': ['unidepth_v2', 'unik3d'], 'FG': ['foundationgeo'], 'DP': ['depth_pro', 'depthpro2']}
la = {n: np.mean([col(r) for r in v], 0) for n, v in LINES.items()}
cur = []
for k in range(1, 5):
    cur.append(np.mean([err(np.mean([la[n] for n in c], 0), place_T) for c in itertools.combinations(la, k)]))
print('Table 3 curve', np.round(cur, 4), 'gains', [round(100*(1-cur[k]/cur[k-1]), 2) for k in range(1, 4)])
print('MA alone T', round(err(col('metricanything_pointmap'), place_T), 4), 'DP2h alone', round(err(col('depthpro2_h'), place_T), 4))
# Table 5, places as in c1 (pl field)
P = lambda s, f, p: p
m2u, m2k = err(col('moge2'), P), err(col('moge2_withK'), P)
print('moge2 U/K', round(m2u, 4), round(m2k, 4))
sh_u, sh_k = err(col('moge2')+.0407, P), err(col('moge2_withK')+.0407, P)
print('shift U gain', round(100*(1-sh_u/m2u), 2), 'shift K gain', round(100*(1-sh_k/m2k), 2))
for m in ['depthpro2_h', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2', 'unidepth_v2']:
    u, k = err(col(m), P), err(col(m+'_withK'), P)
    print(m, 'U', round(100*(1-u/m2u), 1), 'Ushift', round(100*(1-u/sh_u), 1), 'K', round(100*(1-k/m2k), 1))
print('--- c1 places')
def P2(s, f, p):
    if s == 'NYUv2': return int(f)//8
    if s == 'DDAD': return int(f.split('/')[1])//80
    return p
m2u, m2k = err(col('moge2'), P2), err(col('moge2_withK'), P2)
sh_u, sh_k = err(col('moge2')+.0407, P2), err(col('moge2_withK')+.0407, P2)
print('moge2 U/K', round(m2u, 4), round(m2k, 4), 'shift U gain', round(100*(1-sh_u/m2u), 2), 'shift K gain', round(100*(1-sh_k/m2k), 2))
for m in ['depthpro2_h', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2', 'unidepth_v2', 'moge2_vitl_normal', 'moge3', 'moge3_vitg', 'depth_pro']:
    u, k = err(col(m), P2), err(col(m+'_withK'), P2)
    print(m, 'U', round(100*(1-u/m2u), 1), 'Ushift', round(100*(1-u/sh_u), 1), 'K', round(100*(1-k/m2k), 1))
ddn = sorted(set(int(f.split('/')[1]) for f in fn[ds == 'DDAD'])); print('DDAD ids range', ddn[0], ddn[-1], len(ddn))
print('metric3d_v2 == vitg_withK?', np.abs(col('metric3d_v2')-col('metric3d_v2_vitg_withK')).max())
