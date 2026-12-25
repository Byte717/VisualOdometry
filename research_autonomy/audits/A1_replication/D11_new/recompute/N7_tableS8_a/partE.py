# Line 735: the widened (calibrated) intervals on the real data, for every value entry of Table S8.
# kappa from partC (rep A); per-set factor m_s = max(1, kappa f_s); per-set draws widened around the data value.
import importlib.util
import json
import time
import numpy as np
from scipy import stats

HERE = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N7_tableS8_a'
spec = importlib.util.spec_from_file_location('core', HERE + '/core.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
SETS = core.SETS
RUNS = core.RUNS18
MA, UK, FG, UD = core.MODELS5[1:]


def fac(P):
    return np.sqrt(P / (P - 1)) * stats.t.ppf(.975, P - 1) / stats.norm.ppf(.975)


def own_scores(D, e, W):
    """Per-set scores (B x 7) of |e + k_s|, k_s refitted in every draw on the other six sets
    (weighted lower median of -e, places equal within a set, sets equal)."""
    Bn = next(iter(W.values())).shape[0]
    out = np.zeros((Bn, 7))
    # per-photo weights per draw: W[s][:, inv] / (cnt[inv] * P)
    PW = {}
    for s in SETS:
        S = D['sets'][s]
        PW[s] = W[s][:, S['inv']] / (S['cnt'][S['inv']] * S['P'])
    for j, s in enumerate(SETS):
        others = [t for t in SETS if t != s]
        idx = np.concatenate([D['sets'][t]['idx'] for t in others])
        w = np.concatenate([PW[t] for t in others], axis=1)
        v = -e[idx]
        o = np.argsort(v, kind='stable')
        cw = np.cumsum(w[:, o], axis=1)
        half = 0.5 * cw[:, -1:]
        pos = np.argmax(cw >= half * (1 - 1e-12), axis=1)
        k = v[o][pos]  # (B,)
        S = D['sets'][s]
        x = np.abs(e[S['idx']][None, :] + k[:, None])  # B x n_s
        # place means per draw
        ind = np.zeros((len(S['idx']), S['P']))
        ind[np.arange(len(S['idx'])), S['inv']] = 1.0 / S['cnt'][S['inv']]
        Mp = x @ ind
        out[:, j] = (W[s] * Mp).sum(axis=1) / S['P']
    return out


def main(argc, *argv):
    t0 = time.time()
    kappa = json.load(open(HERE + '/partC_A.json'))['kappa']
    D = core.load()
    Ps = np.array([D['sets'][s]['P'] for s in SETS])
    mfac = np.maximum(1.0, kappa * np.array([fac(P) for P in Ps]))
    c = D['cols']
    X = {}
    for cam, suf in (('U', ''), ('K', '_withK')):
        X['cut:moge2_' + cam] = np.abs(c['cut:moge2' + suf])
        X['cut:moge2c_' + cam] = np.abs(c['cut:moge2' + suf] + core.C)
        for r in RUNS:
            X['cut:%s_%s' % (r, cam)] = np.abs(c['cut:' + r + suf])
        X['whole:moge2_' + cam] = np.abs(c['whole:moge2_' + cam])
        X['whole:moge2c_' + cam] = np.abs(c['whole:moge2_' + cam] + core.C)
        for m in core.MODELS5[1:]:
            X['whole:%s_%s' % (m, cam)] = np.abs(c['whole:%s_%s' % (m, cam)])
    PM = {k: core.place_means(D, v) for k, v in X.items()}
    ownruns = ['moge2'] + RUNS
    COMP = {}
    COMP['R1'] = ('g', 'cut:moge2c_U', 'cut:moge2_U')
    COMP['R2'] = ('g', 'own:moge2', 'cut:moge2_U')
    COMP['R3'] = ('g', 'cut:moge2c_K', 'cut:moge2_K')
    COMP['R4'] = ('g', 'whole:moge2c_K', 'whole:moge2_K')
    COMP['R5'] = ('d', ('whole:moge2c_K', 'whole:moge2_K'), ('cut:moge2c_K', 'cut:moge2_K'))
    for r in RUNS:
        COMP['R6_' + r] = ('g', 'cut:%s_U' % r, 'cut:moge2_U')
        COMP['R7_' + r] = ('g', 'cut:%s_U' % r, 'cut:moge2c_U')
        COMP['R8_' + r] = ('g', 'own:' + r, 'own:moge2')
        COMP['R10_' + r] = ('g', 'cut:%s_K' % r, 'cut:moge2_K')
    for nm, m in (('MA', MA), ('UK', UK), ('FG', FG), ('UD', UD)):
        COMP['R12-17_%s_whole_U' % nm] = ('g', 'whole:%s_U' % m, 'whole:moge2_U')
        COMP['R14-18_%s_over_c_whole_U' % nm] = ('g', 'whole:%s_U' % m, 'whole:moge2c_U')
        COMP['R19-22_%s_change_U' % nm] = ('d', ('whole:%s_U' % m, 'whole:moge2_U'), ('cut:%s_U' % m, 'cut:moge2_U'))
        COMP['R23_%s_whole_K' % nm] = ('g', 'whole:%s_K' % m, 'whole:moge2_K')
    names = list(PM)

    def evaluate(SS, mm):
        # SS: set -> (B x ncol) incl. own columns appended; mm: per-set factors
        tot = {}
        allnames = names + ['own:' + r for r in ownruns]
        T = sum(SS[s][0] + mm[j] * (SS[s] - SS[s][0]) for j, s in enumerate(SETS)) / 7.0
        col = {n: T[:, i] for i, n in enumerate(allnames)}

        def g(a, b):
            return 100 * (1 - col[a] / col[b])
        out = {}
        for k, comp in COMP.items():
            if comp[0] == 'g':
                v = g(comp[1], comp[2])
            else:
                v = g(*comp[1]) - g(*comp[2])
            lo, hi = np.percentile(v, [2.5, 97.5])
            l9, h9 = np.percentile(v, [5, 95])
            out[k] = (float(v[0]), float(lo), float(hi), float(l9), float(h9))
        return out

    seeds = list(range(1, 21))
    acc = {'usual': [], 'widened': []}
    for sd_ in seeds:
        W = core.draws(D, lambda j: np.random.default_rng([770000 + sd_, j]), 1001, row0=True)
        nm, SSf = core.set_scores(D, W, PM)
        assert nm == names
        own = {r: own_scores(D, c['cut:' + r], W) for r in ownruns}
        SS = {s: np.concatenate([SSf[s], np.stack([own[r][:, j] for r in ownruns], axis=1)], axis=1) for j, s in enumerate(SETS)}
        acc['usual'].append(evaluate(SS, np.ones(7)))
        acc['widened'].append(evaluate(SS, mfac))
        print('seed', sd_, round(time.time() - t0, 1), flush=True)
    res = {'kappa': kappa, 'm': dict(zip(SETS, mfac.tolist())), 'B': 1000, 'n_seeds': len(seeds), 'rows': {}}
    for k in COMP:
        row = {}
        for tag in acc:
            a = np.array([d[k] for d in acc[tag]])
            lo, hi = a[:, 1].mean(), a[:, 2].mean()
            row[tag] = dict(point=float(a[0, 0]), lo=float(lo), hi=float(hi), lo_sd=float(a[:, 1].std(ddof=1)),
                            hi_sd=float(a[:, 2].std(ddof=1)), cls=core.cls(lo, hi),
                            cls_seeds={cc: int(sum(1 for x in a if core.cls(x[1], x[2]) == cc)) for cc in ('ahead', 'behind', 'not shown')},
                            lo90=float(a[:, 3].mean()), hi90=float(a[:, 4].mean()))
        res['rows'][k] = row
    with open(HERE + '/partE.json', 'w') as f:
        json.dump(res, f, indent=1)
    print('done', round(time.time() - t0, 1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
