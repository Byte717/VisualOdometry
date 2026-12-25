# Rows of Table S8, rows 14 to 23 (whole and cut photos), points, intervals, draws, leave-one-out, over sets.
import importlib.util
import json
import sys
import numpy as np
from scipy import stats

HERE = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N7_tableS8_a'
spec = importlib.util.spec_from_file_location('core', HERE + '/core.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
SETS = core.SETS


def build_pm(D):
    c = D['cols']
    X = {}
    for cam in 'UK':
        suf = '' if cam == 'U' else '_withK'
        X['cut:moge2_' + cam] = np.abs(c['cut:moge2' + suf])
        X['cut:moge2c_' + cam] = np.abs(c['cut:moge2' + suf] + core.C)
        for m in core.MODELS5[1:]:
            X['cut:%s_%s' % (m, cam)] = np.abs(c['cut:' + m + suf])
        X['whole:moge2_' + cam] = np.abs(c['whole:moge2_' + cam])
        X['whole:moge2c_' + cam] = np.abs(c['whole:moge2_' + cam] + core.C)
        for m in core.MODELS5[1:]:
            X['whole:%s_%s' % (m, cam)] = np.abs(c['whole:%s_%s' % (m, cam)])
    return {k: core.place_means(D, v) for k, v in X.items()}


MA, UK, FG, UD = core.MODELS5[1:]
# comparisons: name -> (kind, A, B) ; kind 'g' gain, 'd' change whole - cut (A,B are model keys w/o feed)
COMP = {
    'R14_MA_over_c_whole_U': ('g', 'whole:%s_U' % MA, 'whole:moge2c_U'),
    'R14_MA_over_c_cut_U': ('g', 'cut:%s_U' % MA, 'cut:moge2c_U'),
    'R13_MA_whole_U': ('g', 'whole:%s_U' % MA, 'whole:moge2_U'),
    'R15_UK_whole_U': ('g', 'whole:%s_U' % UK, 'whole:moge2_U'),
    'R15_UK_cut_U': ('g', 'cut:%s_U' % UK, 'cut:moge2_U'),
    'R16_FG_whole_U': ('g', 'whole:%s_U' % FG, 'whole:moge2_U'),
    'R16_FG_cut_U': ('g', 'cut:%s_U' % FG, 'cut:moge2_U'),
    'R17_UD_whole_U': ('g', 'whole:%s_U' % UD, 'whole:moge2_U'),
    'R17_UD_cut_U': ('g', 'cut:%s_U' % UD, 'cut:moge2_U'),
    'R18_UD_over_c_whole_U': ('g', 'whole:%s_U' % UD, 'whole:moge2c_U'),
    'R18_UK_over_c_whole_U': ('g', 'whole:%s_U' % UK, 'whole:moge2c_U'),
    'R18_FG_over_c_whole_U': ('g', 'whole:%s_U' % FG, 'whole:moge2c_U'),
    'R19_MA_change_U': ('d', MA, 'moge2'),
    'R20_UK_change_U': ('d', UK, 'moge2'),
    'R21_FG_change_U': ('d', FG, 'moge2'),
    'R22_UD_change_U': ('d', UD, 'moge2'),
    'R23_MA_whole_K': ('g', 'whole:%s_K' % MA, 'whole:moge2_K'),
    'R23_UK_whole_K': ('g', 'whole:%s_K' % UK, 'whole:moge2_K'),
    'R23_FG_whole_K': ('g', 'whole:%s_K' % FG, 'whole:moge2_K'),
    'R23_UD_whole_K': ('g', 'whole:%s_K' % UD, 'whole:moge2_K'),
}


def value(SS, names, comp, sets):
    kind, a, b = comp
    if kind == 'g':
        return core.gain(SS, names, a, b, sets)
    gw = core.gain(SS, names, 'whole:%s_U' % a, 'whole:%s_U' % b, sets)
    gc = core.gain(SS, names, 'cut:%s_U' % a, 'cut:%s_U' % b, sets)
    return gw - gc


def subsets():
    out = {'all7': SETS}
    for s in SETS:
        out['without_' + s] = [t for t in SETS if t != s]
    return out


def main(argc, *argv):
    D = core.load()
    counts = {s: D['sets'][s]['P'] for s in SETS}
    nph = {s: len(D['sets'][s]['idx']) for s in SETS}
    PM = build_pm(D)
    SUB = subsets()
    res = {'places': counts, 'photos': nph}
    # points at the data
    ones = {s: np.ones((1, D['sets'][s]['P'])) for s in SETS}
    names, SS0 = core.set_scores(D, ones, PM)
    pts = {}
    for k, comp in COMP.items():
        pts[k] = {sub: float(value(SS0, names, comp, sl)[0]) for sub, sl in SUB.items()}
    res['points'] = pts
    # per-set errors (data), for over-sets
    per_set = {c: {s: float(SS0[s][0, names.index(c)]) for s in SETS} for c in names}
    res['per_set_scores'] = per_set
    # over sets: d_s = ln(A_s/B_s), t interval (primary, X29b R4); alternative arithmetic mean of per-set gains
    t6 = stats.t.ppf(.975, 6)
    ov = {}
    for k, (kind, a, b) in COMP.items():
        if kind != 'g':
            continue
        A = np.array([per_set[a][s] for s in SETS])
        Bv = np.array([per_set[b][s] for s in SETS])
        d = np.log(A / Bv)
        m, sd = d.mean(), d.std(ddof=1)
        lo_d, hi_d = m - t6 * sd / np.sqrt(7), m + t6 * sd / np.sqrt(7)
        g = 100 * (1 - A / Bv)
        gm, gsd = g.mean(), g.std(ddof=1)
        ov[k] = dict(log_point=100 * (1 - np.exp(m)), log_lo=100 * (1 - np.exp(hi_d)), log_hi=100 * (1 - np.exp(lo_d)),
                     log_shown=bool(lo_d > 0 or hi_d < 0),
                     arith_point=gm, arith_lo=gm - t6 * gsd / np.sqrt(7), arith_hi=gm + t6 * gsd / np.sqrt(7),
                     per_set_gain={s: float(x) for s, x in zip(SETS, g)})
        ov[k]['arith_shown'] = bool(ov[k]['arith_lo'] > 0 or ov[k]['arith_hi'] < 0)
    res['over_sets'] = ov
    # intervals: 20 independent seeds, B = 1000 (no data row)
    B = 1000
    seeds = list(range(1, 21))
    acc = {k: {sub: [] for sub in SUB} for k in COMP}
    acc90 = {k: [] for k in COMP}
    for sd_ in seeds:
        W = core.draws(D, lambda j: np.random.default_rng([770000 + sd_, j]), B, row0=False)
        names, SS = core.set_scores(D, W, PM)
        for k, comp in COMP.items():
            for sub, sl in SUB.items():
                v = value(SS, names, comp, sl)
                acc[k][sub].append(core.ci(v))
            v = value(SS, names, comp, SETS)
            acc90[k].append(core.ci(v, 5, 95))
    ints = {}
    for k in COMP:
        ints[k] = {}
        for sub in SUB:
            a = np.array(acc[k][sub])
            ints[k][sub] = dict(lo=float(a[:, 0].mean()), hi=float(a[:, 1].mean()),
                                lo_sd=float(a[:, 0].std(ddof=1)), hi_sd=float(a[:, 1].std(ddof=1)),
                                cls=core.cls(a[:, 0].mean(), a[:, 1].mean()),
                                cls_by_seed=[core.cls(x, y) for x, y in a])
        a = np.array(acc90[k])
        ints[k]['all7_90'] = dict(lo=float(a[:, 0].mean()), hi=float(a[:, 1].mean()),
                                  lo_sd=float(a[:, 0].std(ddof=1)), hi_sd=float(a[:, 1].std(ddof=1)))
    res['intervals_B1000_20seeds'] = ints
    # draws: 20 further seeds 1000..1019, 10,000 draws each, generator default_rng([seed, j]) (X29 R5)
    def draw_classes(seedlist, tag):
        out = {k: [] for k in COMP}
        out90 = {k: [] for k in COMP}
        for sd_ in seedlist:
            W = core.draws(D, lambda j: np.random.default_rng([sd_, j]), 10000, row0=True)
            names, SS = core.set_scores(D, W, PM)
            for k, comp in COMP.items():
                v = value(SS, names, comp, SETS)
                lo, hi = core.ci(v)
                l9, h9 = core.ci(v, 5, 95)
                out[k].append((float(lo), float(hi), core.cls(lo, hi)))
                out90[k].append((float(l9), float(h9)))
        return {'cls': out, 'i90': out90}
    res['draws_1000_1019'] = draw_classes(range(1000, 1020), 'paper')
    res['draws_indep100'] = draw_classes([9000000 + i for i in range(100)], 'indep')
    with open(HERE + '/partA.json', 'w') as f:
        json.dump(res, f, indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
