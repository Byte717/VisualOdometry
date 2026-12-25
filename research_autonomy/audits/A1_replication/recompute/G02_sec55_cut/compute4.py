"""G02 part 4: width correction with the opposite sign (alternative reading), average of five and 19 verdicts."""
import json, math, sys
import numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G02_sec55_cut')
from engine import SETS7, load_npz, place_labels, Design, draws
OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G02_sec55_cut'
SEEDS = list(range(1, 11)); B = 1000; K = 0.0407
E, runs, ds, pl, fn = load_npz(); R = {r: i for i, r in enumerate(runs)}
isD = ds == 'DIODE'
DELTA = -math.log(1336 / 1321)
AVG5_K = ['moge2_withK', 'foundationgeo_withK', 'depthpro2_withK', 'unidepth_v2_withK', 'unik3d_withK']
RUNS18 = ['depthpro2_h', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2', 'unidepth_v2',
          'moge2_vitl_normal', 'moge3', 'moge3_vitg', 'depth_pro', 'depthpro2_b', 'depthpro2_s', 'moge2_vitb',
          'moge2_vits', 'unidepth_v2_vitb', 'unidepth_v2_vits', 'unik3d_vitb', 'unik3d_vits']
avgK = np.mean([E[:, R[m]] for m in AVG5_K], axis=0); moK = E[:, R['moge2_withK']]
print('DIODE true camera mean signed e: moge2 %.4f, avg5 %.4f; share of photos e<0: moge2 %.2f avg5 %.2f' % (
    moK[isD].mean(), avgK[isD].mean(), (moK[isD] < 0).mean(), (avgK[isD] < 0).mean()))
def sh(e, lam):
    o = e.copy(); o[isD] += lam * DELTA; return o
def design_draws(mode):
    d = Design(ds, place_labels(ds, pl, fn, mode), SETS7)
    dr = {sd: {s: draws(d.P[s], B, np.random.default_rng([sd, j, {'std': 0, 's5': 1}[mode]])) for j, s in enumerate(SETS7)} for sd in SEEDS}
    return d, dr
def gain(d, dr, ea, er, weighting):
    def setm(e, s, C=None):
        S = np.bincount(d.pidx[s], weights=np.abs(e[d.idx[s]]), minlength=d.P[s]); n = d.npl[s]
        if weighting == 'place':
            A = S / n
            return A.mean() if C is None else (C @ A) / C.sum(1)
        return S.sum() / n.sum() if C is None else (C @ S) / (C @ n)
    pt = 100 * (1 - np.mean([setm(ea, s) for s in SETS7]) / np.mean([setm(er, s) for s in SETS7]))
    los, his, allg = [], [], []
    for sd in SEEDS:
        Ma = np.mean([setm(ea, s, dr[sd][s]) for s in SETS7], axis=0); Mr = np.mean([setm(er, s, dr[sd][s]) for s in SETS7], axis=0)
        g = 100 * (1 - Ma / Mr); allg.append(g)
        los.append(np.percentile(g, 2.5)); his.append(np.percentile(g, 97.5))
    allg = np.concatenate(allg)
    return dict(point=float(pt), lo=float(np.mean(los)), hi=float(np.mean(his)), lo_seeds=[float(x) for x in los],
                lo_pooled=float(np.percentile(allg, 2.5)))
LAMS = [0.1 * i for i in range(11)]
d5, dr5 = design_draws('s5')
res = {'avg_common': {}, 'avg_first': {}}
for L in LAMS:
    res['avg_common']['%.1f' % L] = gain(d5, dr5, sh(avgK, L), sh(moK, L), 'photo')
    res['avg_first']['%.1f' % L] = gain(d5, dr5, sh(avgK, L), moK, 'photo')
ds_, drs = design_draws('std')
def v(g): return 'above' if g['lo'] > 0 else ('below' if g['hi'] < 0 else 'open')
changes = set(); base = {}
for L in LAMS:
    for m in RUNS18 + ['_const']:
        ea = (moK + K) if m == '_const' else E[:, R[m + '_withK']]
        g = gain(ds_, drs, sh(ea, L), sh(moK, L), 'place')
        if L == 0: base[m] = v(g)
        elif v(g) != base[m]: changes.add(m)
res['verdict_changes_neg'] = sorted(changes)
ac = res['avg_common']; af = res['avg_first']
summ = {'gain_range': [min(g['point'] for g in ac.values()), max(g['point'] for g in ac.values())],
        'pooled_lo_range': [min(g['lo_pooled'] for g in ac.values()), max(g['lo_pooled'] for g in ac.values())],
        'single_lo_range': [min(x for g in ac.values() for x in g['lo_seeds']), max(x for g in ac.values() for x in g['lo_seeds'])],
        'first_single_lo_range': [min(x for g in af.values() for x in g['lo_seeds']), max(x for g in af.values() for x in g['lo_seeds'])],
        'first_full_single_lo_range': [min(af['1.0']['lo_seeds']), max(af['1.0']['lo_seeds'])],
        'verdict_changes': len(changes)}
res['summary'] = summ
json.dump(res, open(OUT + '/raw_results4.json', 'w'), indent=1)
print(json.dumps(summ, indent=1))
