"""Stage 2: gains, c_place and counts with place redraws (stratified by set).

Input: _placedata.npz written by recompute.py (place-level means per set).
Output: _boot.json
"""
import itertools
import json
import math

import numpy as np

OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G08b_s8_whole_text__a'
SETS7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
SETS6 = [s for s in SETS7 if s != 'DIODE']
SEEDS = list(range(10))
B = 1000
METHODS = ['linear', 'lower', 'higher', 'nearest', 'midpoint']


def main(argc: int, *argv: str) -> int:
    D = np.load(OUT + '/_placedata.npz')

    def S(src, m, cam, s):
        return D[f'S|{src}|{m}|{cam}|{s}']

    P = {s: len(S('cut', 'MoGe2', 'U', s)) for s in SETS7}

    def draws(seed, b):
        rng = np.random.default_rng(seed)
        return {s: rng.multinomial(P[s], np.full(P[s], 1.0 / P[s]), size=b).astype(np.float64) for s in SETS7}

    def setmean(C, v, s):
        return C[s] @ v / P[s]

    def M(C, src, m, cam, sets):
        return np.mean([setmean(C, S(src, m, cam, s), s) for s in sets], axis=0)

    def Mpt(src, m, cam, sets):
        return float(np.mean([S(src, m, cam, s).mean() for s in sets]))

    def gain_pt(a, r, sets):
        return 100 * (1 - Mpt(*a, sets) / Mpt(*r, sets))

    def gain_dr(C, a, r, sets):
        return 100 * (1 - M(C, *a, sets) / M(C, *r, sets))

    # ---------- comparisons: name -> (kind, args)
    comps = {}
    W = 'whole'
    K = 'cut'
    leads3 = ['MA', 'UniK3D', 'FG']
    four = ['MA', 'UniK3D', 'FG', 'UniD2']
    for m in four:
        comps[f'W7_U_{m}'] = ('g', (W, m, 'U'), (W, 'MoGe2', 'U'), SETS7)
        comps[f'W7_K_{m}'] = ('g', (W, m, 'K'), (W, 'MoGe2', 'K'), SETS7)
        comps[f'W7_Uc_{m}'] = ('g', (W, m, 'U'), (W, 'MoGe2c', 'U'), SETS7)
        for s in SETS7:
            rest = [x for x in SETS7 if x != s]
            comps[f'W6no{s}_U_{m}'] = ('g', (W, m, 'U'), (W, 'MoGe2', 'U'), rest)
            comps[f'W6no{s}_K_{m}'] = ('g', (W, m, 'K'), (W, 'MoGe2', 'K'), rest)
            comps[f'W6no{s}_Uc_{m}'] = ('g', (W, m, 'U'), (W, 'MoGe2c', 'U'), rest)
    comps['W7_K_const'] = ('g', (W, 'MoGe2c', 'K'), (W, 'MoGe2', 'K'), SETS7)
    comps['C7_K_const'] = ('g', (K, 'MoGe2c', 'K'), (K, 'MoGe2', 'K'), SETS7)
    for s in SETS7:
        rest = [x for x in SETS7 if x != s]
        comps[f'W6no{s}_K_const'] = ('g', (W, 'MoGe2c', 'K'), (W, 'MoGe2', 'K'), rest)
        comps[f'C6no{s}_K_const'] = ('g', (K, 'MoGe2c', 'K'), (K, 'MoGe2', 'K'), rest)
    # whole minus cut, paired, without KITTI
    noK = [x for x in SETS7 if x != 'KITTI']
    comps['WmC_noKITTI_K_const'] = ('d', ((W, 'MoGe2c', 'K'), (W, 'MoGe2', 'K')), ((K, 'MoGe2c', 'K'), (K, 'MoGe2', 'K')), noK)
    comps['WmC_noKITTI_U_UniD2'] = ('d', ((W, 'UniD2', 'U'), (W, 'MoGe2', 'U')), ((K, 'UniD2', 'U'), (K, 'MoGe2', 'U')), noK)
    comps['WmC_all_U_UniD2'] = ('d', ((W, 'UniD2', 'U'), (W, 'MoGe2', 'U')), ((K, 'UniD2', 'U'), (K, 'MoGe2', 'U')), SETS7)
    comps['WmC_all_K_const'] = ('d', ((W, 'MoGe2c', 'K'), (W, 'MoGe2', 'K')), ((K, 'MoGe2c', 'K'), (K, 'MoGe2', 'K')), SETS7)
    # KITTI alone, constant with true camera
    comps['KITTI_cut_K_const'] = ('g', (K, 'MoGe2c', 'K'), (K, 'MoGe2', 'K'), ['KITTI'])
    comps['KITTI_whole_K_const'] = ('g', (W, 'MoGe2c', 'K'), (W, 'MoGe2', 'K'), ['KITTI'])
    # published 18 runs (cut, unknown camera) over MoGe-2, seven sets
    allruns = sorted({k.split('|')[2] for k in D.files if k.startswith('S|pub|')})
    paired = [r for r in allruns if not r.endswith('_withK') and (r + '_withK') in allruns and r != 'moge2']
    for r in paired:
        comps[f'PUB_U_{r}'] = ('g', ('pub', r, ''), ('pub', 'moge2', ''), SETS7)

    def point(c):
        if c[0] == 'g':
            return gain_pt(c[1], c[2], c[3])
        (a1, r1), (a2, r2) = c[1], c[2]
        return gain_pt(a1, r1, c[3]) - gain_pt(a2, r2, c[3])

    def dr(C, c):
        if c[0] == 'g':
            return gain_dr(C, c[1], c[2], c[3])
        (a1, r1), (a2, r2) = c[1], c[2]
        return gain_dr(C, a1, r1, c[3]) - gain_dr(C, a2, r2, c[3])

    res = {name: {'point': point(c), 'lo_seeds': [], 'hi_seeds': []} for name, c in comps.items()}
    for seed in SEEDS:
        C = draws(seed, B)
        for name, c in comps.items():
            d = dr(C, c)
            lo, hi = np.percentile(d, [2.5, 97.5])
            res[name]['lo_seeds'].append(float(lo))
            res[name]['hi_seeds'].append(float(hi))
    for name in res:
        r = res[name]
        r['lo'] = float(np.mean(r['lo_seeds']))
        r['hi'] = float(np.mean(r['hi_seeds']))
        r['lo_sd'] = float(np.std(r['lo_seeds'], ddof=1))
        r['hi_sd'] = float(np.std(r['hi_seeds'], ddof=1))
        r['frac_lo_gt0'] = float(np.mean(np.array(r['lo_seeds']) > 0))
        r['frac_hi_lt0'] = float(np.mean(np.array(r['hi_seeds']) < 0))

    # ---------- L298.9: 20 repeats of the UniK3D-L interval, unknown camera, whole, seven sets
    rep = {}
    c = comps['W7_U_UniK3D']
    for b in (10000, 1000):
        los = []
        for seed in range(1000, 1200):
            C = draws(seed, b)
            los.append(float(np.percentile(dr(C, c), 2.5)))
        los = np.array(los)
        rep[f'B{b}'] = {
            'count_first20': int((los[:20] > 0).sum()),
            'frac_200': float((los > 0).mean()),
            'expected_of_20': float(20 * (los > 0).mean()),
            'mean_lo': float(los.mean()), 'sd_lo': float(los.std(ddof=1)),
            'first20_lo': [round(x, 3) for x in los[:20]],
        }

    # ---------- c_place
    def cplace_counts(Cm, a, b):
        Pn = len(a)
        w = Cm / Pn
        ma = w @ a
        mb = w @ b
        sab = w @ (a * b) - ma * mb
        saa = w @ (a * a) - ma * ma
        sbb = w @ (b * b) - mb * mb
        den = saa + sbb
        with np.errstate(invalid='ignore', divide='ignore'):
            out = 2 * sab / den
        out[den <= 1e-15] = np.nan
        return out

    def cplace_pt(a, b):
        a0 = a - a.mean()
        b0 = b - b.mean()
        return float(2 * np.mean(a0 * b0) / (np.mean(a0 ** 2) + np.mean(b0 ** 2)))

    def compositions(Pn):
        rows = []
        wts = []
        for comb in itertools.combinations_with_replacement(range(Pn), Pn):
            cnt = np.bincount(comb, minlength=Pn)
            rows.append(cnt)
            wts.append(math.factorial(Pn) // math.prod(math.factorial(int(k)) for k in cnt))
        return np.array(rows, dtype=np.float64), np.array(wts, dtype=np.int64)

    def wquant(vals, wts, q, method):
        o = np.argsort(vals, kind='stable')
        v = vals[o]
        w = wts[o]
        cum = np.cumsum(w)
        N = int(cum[-1])
        h = (N - 1) * q
        lo_i = int(math.floor(h))
        hi_i = int(math.ceil(h))

        def x(k):
            return v[np.searchsorted(cum, k, side='right')]
        if method == 'linear':
            return float(x(lo_i) + (h - lo_i) * (x(hi_i) - x(lo_i)))
        if method == 'lower':
            return float(x(lo_i))
        if method == 'higher':
            return float(x(hi_i))
        if method == 'nearest':
            return float(x(int(np.round(h))))
        if method == 'midpoint':
            return float((x(lo_i) + x(hi_i)) / 2)
        raise ValueError(method)

    comp_cache = {}
    cpl = {}
    for src, sets in (('cut', SETS7), ('whole', SETS6)):
        for s in sets:
            a = D[f'A|{src}|{s}']
            b = D[f'B|{src}|{s}']
            Pn = len(a)
            r = {'P': Pn, 'point': cplace_pt(a, b)}
            if Pn <= 10:
                if Pn not in comp_cache:
                    comp_cache[Pn] = compositions(Pn)
                Cm, wts = comp_cache[Pn]
                vals = cplace_counts(Cm, a, b)
                ok = ~np.isnan(vals)
                r['exact'] = True
                r['n_dropped_draws_weight'] = int(wts[~ok].sum())
                r['N_draws'] = int(wts.sum())
                r['lo_alts'] = {mth: wquant(vals[ok], wts[ok], 0.025, mth) for mth in METHODS}
                r['hi_alts'] = {mth: wquant(vals[ok], wts[ok], 0.975, mth) for mth in METHODS}
                r['lo'] = r['lo_alts']['linear']
                r['hi'] = r['hi_alts']['linear']
            else:
                los, his = [], []
                for seed in SEEDS:
                    rng = np.random.default_rng(seed)
                    Cm = rng.multinomial(Pn, np.full(Pn, 1.0 / Pn), size=B).astype(np.float64)
                    vals = cplace_counts(Cm, a, b)
                    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
                    los.append(float(lo))
                    his.append(float(hi))
                r['exact'] = False
                r['lo'] = float(np.mean(los))
                r['hi'] = float(np.mean(his))
                r['lo_sd'] = float(np.std(los, ddof=1))
                r['hi_sd'] = float(np.std(his, ddof=1))
            cpl[f'{src}|{s}'] = r

    with open(OUT + '/_boot.json', 'w') as f:
        json.dump({'gains': res, 'repeats_L298_9': rep, 'cplace': cpl, 'paired_runs_18': paired,
                   'seeds': SEEDS, 'B': B}, f, indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
