"""G02 part 3: DIODE scenes as places with scans equal within a scene (alternative weighting)."""
import json, sys
import numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G02_sec55_cut')
from engine import SETS7, load_npz, place_labels, draws
OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G02_sec55_cut'
SEEDS = list(range(1, 11)); B = 1000; K = 0.0407
E, runs, ds, pl, fn = load_npz(); R = {r: i for i, r in enumerate(runs)}
RUNS18 = ['depthpro2_h', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2', 'unidepth_v2',
          'moge2_vitl_normal', 'moge3', 'moge3_vitg', 'depth_pro', 'depthpro2_b', 'depthpro2_s', 'moge2_vitb',
          'moge2_vits', 'unidepth_v2_vitb', 'unidepth_v2_vits', 'unik3d_vitb', 'unik3d_vits']
lab = place_labels(ds, pl, fn, 'scenes')
# photo weights inside a place: std = 1/n_photos(place); DIODE scan-equal = 1/(n_scans(scene) * n_photos(scan))
w = np.zeros(len(ds)); placeidx = {}; P = {}
for s in SETS7:
    ii = np.where(ds == s)[0]
    u, inv = np.unique(lab[ii], return_inverse=True)
    placeidx[s] = (ii, inv); P[s] = len(u)
    if s == 'DIODE':
        for p in range(len(u)):
            jj = ii[inv == p]
            scans = pl[jj]
            su, sinv = np.unique(scans, return_inverse=True)
            ns = np.bincount(sinv)
            w[jj] = 1.0 / (len(su) * ns[sinv])
    else:
        n = np.bincount(inv)
        w[ii] = 1.0 / n[inv]
def pm(e, s):
    ii, inv = placeidx[s]
    return np.bincount(inv, weights=w[ii] * np.abs(e[ii]), minlength=P[s])
out = {}
def gain(ea, er, cam):
    pa = np.mean([pm(ea, s).mean() for s in SETS7]); pr = np.mean([pm(er, s).mean() for s in SETS7])
    los, his = [], []
    for sd in SEEDS:
        Ma = 0; Mr = 0
        for j, s in enumerate(SETS7):
            C = draws(P[s], B, np.random.default_rng([sd, j, 7]))
            Ma = Ma + (C @ pm(ea, s)) / P[s] / len(SETS7); Mr = Mr + (C @ pm(er, s)) / P[s] / len(SETS7)
        g = 100 * (1 - Ma / Mr)
        los.append(np.percentile(g, 2.5)); his.append(np.percentile(g, 97.5))
    return dict(point=float(100 * (1 - pa / pr)), lo=float(np.mean(los)), hi=float(np.mean(his)),
                lo_sd=float(np.std(los, ddof=1)), hi_sd=float(np.std(his, ddof=1)), n_seeds=10, B=B)
mo = E[:, R['moge2']]; moK = E[:, R['moge2_withK']]
for m in RUNS18:
    out[m] = {'U_over_moge2': gain(E[:, R[m]], mo, 'U'), 'U_over_moge2c': gain(E[:, R[m]], mo + K, 'U'),
              'K_over_moge2K': gain(E[:, R[m + '_withK']], moK, 'K')}
cnt = {k: sorted([m for m in RUNS18 if out[m][k]['lo'] > 0]) for k in ['U_over_moge2', 'U_over_moge2c', 'K_over_moge2K']}
json.dump({'rows': out, 'counts': cnt}, open(OUT + '/raw_results3.json', 'w'), indent=1)
for m in ['foundationgeo', 'unidepth_v2', 'moge2_vitb']:
    g = out[m]['U_over_moge2']; print(m, '%.1f [%.1f, %.1f] sd %.2f %.2f' % (g['point'], g['lo'], g['hi'], g['lo_sd'], g['hi_sd']))
print(cnt)
