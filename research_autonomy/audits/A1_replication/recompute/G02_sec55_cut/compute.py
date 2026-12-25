"""G02_sec55_cut: recompute section 5.5 / S5 / S6 rows from raw per-photo errors.
Written by the blind replicator. Reads only:
  results/dimed_errors/errors_44runs.npz (published per-photo e of 44 runs, cut photos)
  results/x22/records.jsonl.gz (our whole-photo run, per photo)
  experiments/R2/gate1_records/{zedd,rellis,rellis_nocomp,fiord}.jsonl.gz (per photo, ZEDD/RELLIS-3D/FIORD)
Outputs raw intermediate results to raw_results.json in this folder.
"""
import gzip
import itertools
import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G02_sec55_cut')
from engine import ROOT, SETS7, load_npz, place_labels, Design, draws  # noqa: E402

OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G02_sec55_cut'
SEEDS = list(range(1, 11))
B = 1000
K0407 = 0.0407
DELTA = math.log(1336.0 / 1321.0)   # full width shortfall in ln units (primary)
LAMS = [round(0.1 * i, 1) for i in range(11)]

E, runs, ds, pl, fn = load_npz()
R = {r: i for i, r in enumerate(runs)}
NPH = len(ds)

# 18 published runs (unknown camera name -> true camera name); MoGe-2 is the reference
RUNS18 = ['depthpro2_h', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2', 'unidepth_v2',
          'moge2_vitl_normal', 'moge3', 'moge3_vitg', 'depth_pro',
          'depthpro2_b', 'depthpro2_s', 'moge2_vitb', 'moge2_vits', 'unidepth_v2_vitb', 'unidepth_v2_vits',
          'unik3d_vitb', 'unik3d_vits']
assert len(RUNS18) == 18 and all(r in R and r + '_withK' in R for r in RUNS18)
FIVE = ['depthpro2_h', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2']  # five leads (by L291.w1)
AVG5_U = ['moge2', 'foundationgeo', 'depthpro2', 'unidepth_v2', 'unik3d']
AVG5_K = [m + '_withK' for m in AVG5_U]


def col(name):
    return E[:, R[name]].copy()


# ---------------------------------------------------------------- variants (per-photo signed e)
V = {}
V['moge2'] = col('moge2')
V['moge2+c'] = col('moge2') + K0407
V['moge2_withK'] = col('moge2_withK')
V['moge2_withK+c'] = col('moge2_withK') + K0407
for m in RUNS18:
    V[m] = col(m)
    V[m + '_withK'] = col(m + '_withK')
V['avg5_U'] = np.mean([col(m) for m in AVG5_U], axis=0)
V['avg5_K'] = np.mean([col(m) for m in AVG5_K], axis=0)

isD = (ds == 'DIODE')


def shifted(e, lam, delta=DELTA):
    out = e.copy()
    out[isD] = out[isD] + lam * delta
    return out


# lambda variants (true camera): common share for all models (primary)
for lam in LAMS:
    for m in ['moge2_withK', 'moge2_withK+c', 'avg5_K'] + [r + '_withK' for r in RUNS18]:
        V['%s@%.1f' % (m, lam)] = shifted(V[m], lam)
# per-model shares for the average (alternative): avg with MoGe-2 at lm and the other four at lo
for lm in [0.0, 0.25, 0.5, 0.75, 1.0]:
    for lo in [0.0, 0.25, 0.5, 0.75, 1.0]:
        V['avg5_K@m%.2f_o%.2f' % (lm, lo)] = V['avg5_K'] + 0.0
        V['avg5_K@m%.2f_o%.2f' % (lm, lo)][isD] += DELTA * (lm + 4 * lo) / 5.0
    V['moge2_withK@m%.2f' % lm] = shifted(V['moge2_withK'], lm)
# 1.2% end of the shortfall (alternative delta)
D12 = math.log(1.012)
for lam in LAMS:
    for m in ['moge2_withK', 'moge2_withK+c', 'avg5_K'] + [r + '_withK' for r in RUNS18]:
        V['%s@%.1f_d12' % (m, lam)] = shifted(V[m], lam, D12)

VN = list(V.keys())
VI = {n: i for i, n in enumerate(VN)}
X = np.abs(np.stack([V[n] for n in VN], axis=1))   # photos x V  (|e|)

# ---------------------------------------------------------------- designs
LAB = {mode: place_labels(ds, pl, fn, mode) for mode in ['std', 's5', 'scenes']}
DES = {mode: Design(ds, LAB[mode], SETS7) for mode in LAB}
PLACE_COUNTS = {mode: {s: DES[mode].P[s] for s in SETS7} for mode in DES}


def seed_draws(mode, seed):
    out = {}
    for j, s in enumerate(SETS7):
        rng = np.random.default_rng([seed, j, {'std': 0, 's5': 1, 'scenes': 2}[mode]])
        out[s] = draws(DES[mode].P[s], B, rng)
    return out


DRAWS = {mode: {sd: seed_draws(mode, sd) for sd in SEEDS} for mode in DES}


def set_tables(mode, weighting, cols):
    """returns point[s] (len(cols),) and per seed T[sd][s] (B x len(cols))"""
    d = DES[mode]
    Xc = X[:, [VI[c] for c in cols]]
    point = {}
    T = {sd: {} for sd in SEEDS}
    for s in SETS7:
        S = d.place_sums(s, Xc)
        n = d.npl[s]
        if weighting == 'place':
            A = S / n[:, None]
            point[s] = A.mean(0)
            for sd in SEEDS:
                C = DRAWS[mode][sd][s]
                T[sd][s] = (C @ A) / C.sum(1, keepdims=True)
        else:
            point[s] = S.sum(0) / n.sum()
            for sd in SEEDS:
                C = DRAWS[mode][sd][s]
                T[sd][s] = (C @ S) / (C @ n)[:, None]
    return point, T


class Table:
    def __init__(self, mode, weighting, cols):
        self.mode, self.weighting, self.cols = mode, weighting, list(cols)
        self.ci = {c: i for i, c in enumerate(self.cols)}
        self.point, self.T = set_tables(mode, weighting, self.cols)

    def gain(self, a, r, sets):
        ia, ir = self.ci[a], self.ci[r]
        pa = np.mean([self.point[s][ia] for s in sets]); pr = np.mean([self.point[s][ir] for s in sets])
        pt = 100 * (1 - pa / pr)
        los, his, allg = [], [], []
        for sd in SEEDS:
            Ma = np.mean([self.T[sd][s][:, ia] for s in sets], axis=0)
            Mr = np.mean([self.T[sd][s][:, ir] for s in sets], axis=0)
            g = 100 * (1 - Ma / Mr)
            allg.append(g)
            los.append(np.percentile(g, 2.5)); his.append(np.percentile(g, 97.5))
        allg = np.concatenate(allg)
        return dict(point=pt, lo=float(np.mean(los)), hi=float(np.mean(his)), lo_sd=float(np.std(los, ddof=1)),
                    hi_sd=float(np.std(his, ddof=1)), lo_seeds=[float(x) for x in los], hi_seeds=[float(x) for x in his],
                    lo_pooled=float(np.percentile(allg, 2.5)), hi_pooled=float(np.percentile(allg, 97.5)),
                    n_seeds=len(SEEDS), B=B, M_a=float(pa), M_r=float(pr))


def verdict(g):
    return 'above' if g['lo'] > 0 else ('below' if g['hi'] < 0 else 'open')


res = {'place_counts': PLACE_COUNTS, 'delta': DELTA}
t0 = time.time()

# ---------------------------------------------------------------- std / place weighting tables
U_cols = ['moge2', 'moge2+c'] + RUNS18
K_cols = ['moge2_withK', 'moge2_withK+c'] + [r + '_withK' for r in RUNS18]
lam_cols = [c for c in VN if '@' in c and not c.startswith('avg5')]
TU = Table('std', 'place', U_cols)
TK = Table('std', 'place', K_cols)
TUs = Table('scenes', 'place', U_cols)
TKs = Table('scenes', 'place', K_cols)
TL = Table('std', 'place', lam_cols)
print('tables built', time.time() - t0, flush=True)

NO = lambda *xs: [s for s in SETS7 if s not in xs]  # noqa: E731

out = {}


def runs_block(T, ref, refc, sets, cam):
    d = {}
    for m in RUNS18:
        a = m if cam == 'U' else m + '_withK'
        d[m] = {'over_ref': T.gain(a, ref, sets)}
        if refc is not None:
            d[m]['over_refc'] = T.gain(a, refc, sets)
    d['_const'] = T.gain(refc, ref, sets) if refc is not None else None
    return d


blocks = {}
blocks['U7'] = runs_block(TU, 'moge2', 'moge2+c', SETS7, 'U')
blocks['U6noDIODE'] = runs_block(TU, 'moge2', 'moge2+c', NO('DIODE'), 'U')
blocks['K7'] = runs_block(TK, 'moge2_withK', 'moge2_withK+c', SETS7, 'K')
blocks['K6noDIODE'] = runs_block(TK, 'moge2_withK', 'moge2_withK+c', NO('DIODE'), 'K')
blocks['U7scenes'] = runs_block(TUs, 'moge2', 'moge2+c', SETS7, 'U')
blocks['K7scenes'] = runs_block(TKs, 'moge2_withK', 'moge2_withK+c', SETS7, 'K')
for s in SETS7:
    blocks['U_no_' + s] = runs_block(TU, 'moge2', 'moge2+c', NO(s), 'U')
    blocks['K_no_' + s] = runs_block(TK, 'moge2_withK', 'moge2_withK+c', NO(s), 'K')
blocks['K_no_KITTI_DIODE'] = runs_block(TK, 'moge2_withK', 'moge2_withK+c', NO('KITTI', 'DIODE'), 'K')
blocks['K_no_HAMMER_DIODE'] = runs_block(TK, 'moge2_withK', 'moge2_withK+c', NO('HAMMER', 'DIODE'), 'K')
blocks['U_no_KITTI_DIODE'] = runs_block(TU, 'moge2', 'moge2+c', NO('KITTI', 'DIODE'), 'U')
# MoGe-2 ViT-B with DIODE scenes (needs moge2_vitb, in RUNS18) - included in U7scenes
# per-set constant (U and K), published
perset = {}
for s in SETS7:
    perset[s] = {'U': TU.gain('moge2+c', 'moge2', [s]), 'K': TK.gain('moge2_withK+c', 'moge2_withK', [s])}
res['perset_const_published'] = perset


def counts(block, key='over_ref', among=RUNS18):
    return sorted([m for m in among if verdict(block[m][key]) == 'above'])


res['blocks'] = blocks
res['counts'] = {k: {'over_ref_above': counts(b), 'over_refc_above': counts(b, 'over_refc')} for k, b in blocks.items()}
print('blocks done', time.time() - t0, flush=True)

# ---------------------------------------------------------------- lambda scans (true camera, std/place)
lam = {}
for L in LAMS:
    for tag, dd in [('', ''), ('_d12', '_d12')]:
        key = '%.1f%s' % (L, tag)
        ref = 'moge2_withK@%.1f%s' % (L, dd)
        lam[key] = {}
        for m in RUNS18:
            lam[key][m] = TL.gain('%s_withK@%.1f%s' % (m, L, dd), ref, SETS7)
        lam[key]['_const'] = TL.gain('moge2_withK+c@%.1f%s' % (L, dd), ref, SETS7)
res['lambda_common'] = lam
# independent shares (alternative): model at lm, MoGe-2 at lr, corners and middle
lam_ind = {}
for lm in [0.0, 0.5, 1.0]:
    for lr in [0.0, 0.5, 1.0]:
        key = 'm%.1f_r%.1f' % (lm, lr)
        lam_ind[key] = {}
        for m in RUNS18:
            lam_ind[key][m] = TL.gain('%s_withK@%.1f' % (m, lm), 'moge2_withK@%.1f' % lr, SETS7)
res['lambda_independent'] = lam_ind
print('lambda done', time.time() - t0, flush=True)

# ---------------------------------------------------------------- average of five (s5 places, photos equal within set)
avg_cols = ['avg5_U', 'moge2', 'metricanything_pointmap', 'depthpro2_h', 'avg5_K', 'moge2_withK', 'moge2+c']
avg_cols += [c for c in VN if c.startswith('avg5_K@') or c.startswith('moge2_withK@')]
avg_cols = list(dict.fromkeys(avg_cols))
TA = Table('s5', 'photo', avg_cols)
avg = {}
for case, sets in [('all', SETS7)] + [('no_' + s, NO(s)) for s in SETS7]:
    avg[case] = {'vs_moge2_U': TA.gain('avg5_U', 'moge2', sets),
                 'vs_MA_U': TA.gain('avg5_U', 'metricanything_pointmap', sets),
                 'vs_DP2H_U': TA.gain('avg5_U', 'depthpro2_h', sets),
                 'vs_moge2_K': TA.gain('avg5_K', 'moge2_withK', sets)}
res['avg5'] = avg
# lambda on the average (common share): avg5_K@lam vs moge2_withK@lam
avg_lam = {}
for L in LAMS:
    for dd in ['', '_d12']:
        avg_lam['%.1f%s' % (L, dd)] = TA.gain('avg5_K@%.1f%s' % (L, dd), 'moge2_withK@%.1f%s' % (L, dd), SETS7)
res['avg5_lambda_common'] = avg_lam
# first count (superseded): MoGe-2 held at 0, the average shifted by lam
avg_first = {}
for L in LAMS:
    avg_first['%.1f' % L] = TA.gain('avg5_K@%.1f' % L, 'moge2_withK', SETS7)
res['avg5_lambda_first_count'] = avg_first
# per-model shares: MoGe-2 at lm (alone and inside), others at lo
avg_ind = {}
for lm in [0.0, 0.25, 0.5, 0.75, 1.0]:
    for lo in [0.0, 0.25, 0.5, 0.75, 1.0]:
        avg_ind['m%.2f_o%.2f' % (lm, lo)] = TA.gain('avg5_K@m%.2f_o%.2f' % (lm, lo), 'moge2_withK@m%.2f' % lm, SETS7)
res['avg5_lambda_independent'] = avg_ind
print('avg done', time.time() - t0, flush=True)

# ---------------------------------------------------------------- own constants (refit in every draw), std/place
WEIGHT_FIT = 'median'


def fit_weights_point(d, sets_fit):
    w = np.zeros(NPH)
    for s in sets_fit:
        ii = d.idx[s]
        w[ii] = 1.0 / (d.P[s] * d.npl[s][d.pidx[s]]) / len(sets_fit)
    return w


def wmedian_point(vals, w):
    o = np.argsort(vals, kind='stable')
    cw = np.cumsum(w[o])
    k = np.searchsorted(cw, 0.5 * cw[-1])
    return vals[o][k]


class OwnConst:
    """For model error vector e, included sets S: on each s in S, constant fitted on S minus s
    (min weighted mean |e+k|, i.e. weighted median of -e; alt: weighted mean of -e)."""

    def __init__(self, mode='std'):
        self.d = DES[mode]; self.mode = mode
        self.cache = {}
        # place indicator for each set
        self.ind = {s: np.eye(self.d.P[s])[self.d.pidx[s]] for s in SETS7}   # n_s x P

    def point_set_mean(self, e, s, sets_incl, fit='median'):
        d = self.d
        fs = [x for x in sets_incl if x != s]
        w = fit_weights_point(d, fs)
        ii = np.concatenate([d.idx[x] for x in fs])
        if fit == 'median':
            k = wmedian_point(-e[ii], w[ii])
        else:
            k = float(np.sum(-e[ii] * w[ii]) / np.sum(w[ii]))
        a = np.abs(e[d.idx[s]] + k)
        A = np.bincount(d.pidx[s], weights=a, minlength=d.P[s]) / d.npl[s]
        return A.mean(), k

    def draw_set_mean(self, e, s, sets_incl, seed, fit='median'):
        """B-vector of set mean |e+k_b| on s, k_b refit on the draw's weights of the other sets."""
        d = self.d
        fs = [x for x in sets_incl if x != s]
        vals, wcols = [], []
        for x in fs:
            C = DRAWS[self.mode][seed][x]            # B x P
            base = 1.0 / (d.P[x] * d.npl[x][d.pidx[x]]) / len(fs)   # n_x
            wcols.append(C[:, d.pidx[x]] * base[None, :])           # B x n_x
            vals.append(-e[d.idx[x]])
        vals = np.concatenate(vals); W = np.concatenate(wcols, axis=1)
        if fit == 'median':
            o = np.argsort(vals, kind='stable')
            cw = np.cumsum(W[:, o], axis=1)
            half = 0.5 * cw[:, -1:]
            kidx = (cw < half).sum(1)
            k = vals[o][kidx]
        else:
            k = (W @ vals) / W.sum(1)
        a = np.abs(e[d.idx[s]][None, :] + k[:, None])      # B x n_s
        A = (a @ self.ind[s]) / d.npl[s][None, :]           # B x P place means
        C = DRAWS[self.mode][seed][s]
        return (C * A).sum(1) / C.sum(1)

    def gain(self, n_a, n_r, sets_incl, fit='median', refit=True, a_const=True, r_const=True):
        """gain of (a + own LOO const) over (r + own LOO const); a_const/r_const False -> no constant."""
        e_a, e_r = V[n_a], V[n_r]
        def pm(e, s, use):
            if not use:
                d = self.d
                A = np.bincount(d.pidx[s], weights=np.abs(e[d.idx[s]]), minlength=d.P[s]) / d.npl[s]
                return A.mean()
            return self.point_set_mean(e, s, sets_incl, fit)[0]
        pa = np.mean([pm(e_a, s, a_const) for s in sets_incl]); pr = np.mean([pm(e_r, s, r_const) for s in sets_incl])
        pt = 100 * (1 - pa / pr)
        los, his = [], []
        for sd in SEEDS:
            def dm(e, s, use):
                d = self.d
                C = DRAWS[self.mode][sd][s]
                if not use:
                    A = np.bincount(d.pidx[s], weights=np.abs(e[d.idx[s]]), minlength=d.P[s]) / d.npl[s]
                    return (C @ A) / C.sum(1)
                if refit:
                    key = (id(e), s, tuple(sets_incl), sd, fit)
                    if key not in self.cache:
                        self.cache[key] = self.draw_set_mean(e, s, sets_incl, sd, fit)
                    return self.cache[key]
                # fixed constant (fitted once on all photos)
                _, k = self.point_set_mean(e, s, sets_incl, fit)
                A = np.bincount(d.pidx[s], weights=np.abs(e[d.idx[s]] + k), minlength=d.P[s]) / d.npl[s]
                return (C @ A) / C.sum(1)
            Ma = np.mean([dm(e_a, s, a_const) for s in sets_incl], axis=0)
            Mr = np.mean([dm(e_r, s, r_const) for s in sets_incl], axis=0)
            g = 100 * (1 - Ma / Mr)
            los.append(np.percentile(g, 2.5)); his.append(np.percentile(g, 97.5))
        return dict(point=float(pt), lo=float(np.mean(los)), hi=float(np.mean(his)), lo_sd=float(np.std(los, ddof=1)),
                    hi_sd=float(np.std(his, ddof=1)), n_seeds=len(SEEDS), B=B,
                    lo_seeds=[float(x) for x in los])


OC = OwnConst('std')
own = {}
for fit in ['median', 'mean']:
    own[fit] = {}
    for m in RUNS18:
        own[fit][m] = OC.gain(m, 'moge2', SETS7, fit=fit, refit=True)
    print('own consts', fit, time.time() - t0, flush=True)
# fixed constants (no refit) as an alternative, median fit
own['median_fixed'] = {m: OC.gain(m, 'moge2', SETS7, fit='median', refit=False) for m in RUNS18}
res['own_const'] = own
# LOO-fitted constant for MoGe-2 over plain MoGe-2: all seven, and each case with one set left out
loo_c = {}
for fit in ['median', 'mean']:
    loo_c[fit] = {}
    for case, sets in [('all', SETS7)] + [('no_' + s, NO(s)) for s in SETS7]:
        loo_c[fit][case] = OC.gain('moge2', 'moge2', sets, fit=fit, refit=True, a_const=True, r_const=False)
loo_c['median_fixed'] = {case: OC.gain('moge2', 'moge2', sets, fit='median', refit=False, a_const=True, r_const=False)
                         for case, sets in [('all', SETS7)] + [('no_' + s, NO(s)) for s in SETS7]}
res['loo_const_moge2'] = loo_c
# point values of the fitted constants (median and mean) for MoGe-2, for the record
kvals = {}
for fit in ['median', 'mean']:
    kvals[fit] = {s: float(OC.point_set_mean(V['moge2'], s, SETS7, fit)[1]) for s in SETS7}
res['loo_const_values_moge2'] = kvals
print('loo const done', time.time() - t0, flush=True)

with open(OUT + '/raw_results.json', 'w') as f:
    json.dump(res, f, indent=1)
print('written', time.time() - t0)
