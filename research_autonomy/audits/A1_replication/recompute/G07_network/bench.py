"""Benchmark rows of G07_network: trained size network, MoGe-2 (own run) and MoGe-2 plus a
constant on the seven benchmarks and the three later sets.

Readings (decided from the paper before comparing):
- e_old in results/r4_C1/runs/*/panel/*.jsonl = our own MoGe-2 run (normal setting), the same in
  all files; e_new = trained network (three starts b0, b1, b2).
- panel (photos prepared like the training photos, S4) is primary; panel_orig is an alternative.
- Three starts: per photo the mean over starts of |e| (R4_final PROTOCOL Amendment 2; paper silent).
- MoGe-2 plus constant k: |e_old + k| per photo.
- A = sets equal, places equal within set, photos equal within place; gain = 100 (1 - A_model/A_ref).
- Intervals: places redrawn within each set (stratified), same draw for both models, percentile
  method, 10 seeds x B = 1000.
"""
import sys
import json
import numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G07_network')
from common import (HERE, SETS7, LATER, load_panel, SetData, A_point, gain, boot_interval,
                    exact_interval_single, wmedian)

K1 = 0.0407   # the constant as printed and used as a fixed method value
K2 = 0.0469   # second version, as printed


def main(argc, *argv):
    res = {}
    P = load_panel('panel')
    PO = load_panel('panel_orig')
    SD = {s: SetData(P[s]['places']) for s in SETS7 + LATER}
    res['place_counts'] = {s: SD[s].P for s in SD}
    res['photo_counts'] = {s: len(P[s]['ids']) for s in SD}

    def vals(name, s, data=P):
        d = data[s]
        if name == 'moge':
            return np.abs(d['e_old'])
        if name == 'k1':
            return np.abs(d['e_old'] + K1)
        if name == 'k2':
            return np.abs(d['e_old'] + K2)
        if name.startswith('k='):
            return np.abs(d['e_old'] + float(name[2:]))
        if name == 'net':
            return np.abs(d['e_new']).mean(axis=0)
        if name == 'net_absmean':
            return np.abs(d['e_new'].mean(axis=0))
        if name.startswith('net_s'):
            return np.abs(d['e_new'][int(name[5:])])
        raise KeyError(name)

    def comp(model, ref, sets, data=P, interval=True, tag=None):
        sds = [SD[s] for s in sets]
        mv = [vals(model, s, data) for s in sets]
        rv = [vals(ref, s, data) for s in sets]
        g = gain(A_point(sds, mv), A_point(sds, rv))
        r = {'point': float(g), 'A_model': float(A_point(sds, mv)), 'A_ref': float(A_point(sds, rv))}
        if interval:
            lo, lo_sd, hi, hi_sd = boot_interval(sds, mv, rv)
            r.update(lo=lo, lo_sd=lo_sd, hi=hi, hi_sd=hi_sd, n_seeds=10, B=1000)
        return r

    noK = [s for s in SETS7 if s != 'KITTI']
    # constant .0407 over MoGe-2
    res['k1_over_moge_7'] = comp('k1', 'moge', SETS7)
    res['k1_over_moge_noKITTI'] = comp('k1', 'moge', noK, interval=False)
    for s in SETS7:
        res['k1_over_moge_' + s] = comp('k1', 'moge', [s], interval=False)
    # network over MoGe-2
    res['net_over_moge_7'] = comp('net', 'moge', SETS7)
    res['net_over_moge_noKITTI'] = comp('net', 'moge', noK)
    for s in SETS7:
        res['net_over_moge_' + s] = comp('net', 'moge', [s], interval=False)
    # network over MoGe-2 plus constants
    res['net_over_k1_7'] = comp('net', 'k1', SETS7)
    res['net_over_k2_7'] = comp('net', 'k2', SETS7)
    res['net_over_k1_noKITTI'] = comp('net', 'k1', noK)
    # three later sets, single-set intervals (random redraw primary, exact enumeration alt)
    for s in LATER:
        for m, r_ in [('net', 'moge'), ('net', 'k1'), ('k1', 'moge')]:
            key = '%s_over_%s_%s' % (m, r_, s)
            res[key] = comp(m, r_, [s])
            if SD[s].P <= 10:
                res[key]['exact'] = exact_interval_single(SD[s], vals(m, s), vals(r_, s))
    # best constant in hindsight on the seven benchmarks (weighted L1 fit, sets/places/photos equal)
    x = np.concatenate([-P[s]['e_old'] for s in SETS7])
    w = np.concatenate([SD[s].photo_w() / len(SETS7) for s in SETS7])
    kb = float(wmedian(x, w))
    res['best_k'] = kb
    res['bestk_over_moge_7'] = comp('k=%r' % kb, 'moge', SETS7)
    # refit-in-each-draw alternative for the best constant
    res['bestk_refit_per_draw'] = bestk_refit(P, SD)

    # alternatives: seed combination and photo preparation
    alts = {}
    for name in ['net_absmean', 'net_s0', 'net_s1', 'net_s2']:
        alts[name + '_over_moge_7'] = comp(name, 'moge', SETS7, interval=False)
        alts[name + '_over_k1_7'] = comp(name, 'k1', SETS7, interval=False)
    alts['orig_net_over_moge_7'] = comp('net', 'moge', SETS7, data=PO, interval=False)
    alts['orig_net_over_k1_7'] = comp('net', 'k1', SETS7, data=PO, interval=False)
    alts['orig_net_over_k2_7'] = comp('net', 'k2', SETS7, data=PO, interval=False)
    alts['orig_net_over_moge_noKITTI'] = comp('net', 'moge', noK, data=PO, interval=False)
    for s in SETS7:
        alts['orig_net_over_moge_' + s] = comp('net', 'moge', [s], data=PO, interval=False)
        alts['absmean_net_over_moge_' + s] = comp('net_absmean', 'moge', [s], interval=False)
    for s in LATER:
        alts['orig_net_over_moge_' + s] = comp('net', 'moge', [s], data=PO, interval=False)
        alts['orig_net_over_k1_' + s] = comp('net', 'k1', [s], data=PO, interval=False)
        alts['absmean_net_over_moge_' + s] = comp('net_absmean', 'moge', [s], interval=False)
    res['alternatives'] = alts

    # slope of the network's correction on the needed correction, benchmarks
    res['slope_bench'] = slopes_bench(P, SD)
    json.dump(res, open(HERE + 'out_bench.json', 'w'), indent=1)
    return 0


def bestk_refit(P, SD, n_seeds=10, B=1000):
    """Alternative: the best constant refitted inside each draw of places."""
    sets = SETS7
    e = [P[s]['e_old'] for s in sets]
    los, his = [], []
    for k in range(n_seeds):
        rng = np.random.default_rng(5000 + k)
        g = np.empty(B)
        idxs = [rng.integers(0, SD[s].P, size=(B, SD[s].P)) for s in sets]
        for b in range(B):
            xs, ws = [], []
            for s, ix, es in zip(sets, idxs, e):
                sd = SD[s]
                mult = np.bincount(ix[b], minlength=sd.P).astype(float)
                ws.append(mult[sd.pc] / (sd.P * sd.cnt[sd.pc]) / len(sets))
                xs.append(-es)
            x, w = np.concatenate(xs), np.concatenate(ws)
            kk = wmedian(x[w > 0], w[w > 0])
            am = np.sum(w * np.abs(-x + kk))
            ar = np.sum(w * np.abs(-x))
            g[b] = 100 * (1 - am / ar)
        lo, hi = np.percentile(g, [2.5, 97.5])
        los.append(lo)
        his.append(hi)
    return dict(lo=float(np.mean(los)), lo_sd=float(np.std(los, ddof=1)),
                hi=float(np.mean(his)), hi_sd=float(np.std(his, ddof=1)), n_seeds=n_seeds, B=B)


def slopes_bench(P, SD):
    """Within-set slope of the applied correction a = mean_s(e_new) - e_old on the needed one
    n = -e_old. Primary: weighted least squares with the paper's weights (photos within place,
    places within set, sets equal), set means removed with the same weights."""
    out = {}
    for mode in ['weighted', 'photo_unweighted', 'place_level']:
        num = den = 0.0
        for s in SETS7:
            d = P[s]
            a = d['e_new'].mean(axis=0) - d['e_old']
            n = -d['e_old']
            sd = SD[s]
            if mode == 'weighted':
                w = sd.photo_w() / len(SETS7)
            elif mode == 'photo_unweighted':
                w = np.ones_like(a)
            else:
                a, n = sd.place_means(a), sd.place_means(n)
                w = np.ones_like(a)
            ac = a - np.sum(w * a) / np.sum(w)
            nc = n - np.sum(w * n) / np.sum(w)
            num += np.sum(w * ac * nc)
            den += np.sum(w * nc * nc)
        out[mode] = float(num / den)
    # per-start slopes averaged (weighted)
    per = []
    for i in range(3):
        num = den = 0.0
        for s in SETS7:
            d = P[s]
            a = d['e_new'][i] - d['e_old']
            n = -d['e_old']
            w = SD[s].photo_w()
            ac = a - np.sum(w * a) / np.sum(w)
            nc = n - np.sum(w * n) / np.sum(w)
            num += np.sum(w * ac * nc)
            den += np.sum(w * nc * nc)
        per.append(num / den)
    out['weighted_mean_of_per_start'] = float(np.mean(per))
    return out


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
