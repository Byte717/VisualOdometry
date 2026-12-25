"""Leave-one-benchmark-out constant on the published MoGe-2 run (errors_44runs.npz, 'moge2',
unknown camera) and .0407 on the published run without DIODE.

Primary reading: for held-out set h, k_h minimises the average |e + k| over the other sets with
the paper's weights (sets equal, places equal, photos equal); MoGe-2 on h gets e + k_h. Gain of the
corrected run over plain MoGe-2, pooled over the sets with the same weights. The constants are fitted
once on all places (not refitted inside the redraws); alternative: refitted in each draw.
"""
import sys
import json
import numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G07_network')
from common import (HERE, SETS7, load_published, load_panel, SetData, A_point, gain, boot_interval, wmedian)


def lobo_constants(E, SD, sets):
    ks = {}
    for h in sets:
        others = [s for s in sets if s != h]
        x = np.concatenate([-E[s] for s in others])
        w = np.concatenate([SD[s].photo_w() / len(others) for s in others])
        ks[h] = float(wmedian(x, w))
    return ks


def lobo(E, SD, sets, interval=True):
    ks = lobo_constants(E, SD, sets)
    sds = [SD[s] for s in sets]
    mv = [np.abs(E[s] + ks[s]) for s in sets]
    rv = [np.abs(E[s]) for s in sets]
    r = dict(point=float(gain(A_point(sds, mv), A_point(sds, rv))), constants=ks)
    if interval:
        lo, lo_sd, hi, hi_sd = boot_interval(sds, mv, rv)
        r.update(lo=lo, lo_sd=lo_sd, hi=hi, hi_sd=hi_sd, n_seeds=10, B=1000)
    return r


def lobo_refit(E, SD, sets, n_seeds=10, B=1000):
    """Alternative: every fold's constant refitted on the redrawn places of the other sets."""
    los, his = [], []
    xs = {s: -E[s] for s in sets}
    for k in range(n_seeds):
        rng = np.random.default_rng(7000 + k)
        idxs = {s: rng.integers(0, SD[s].P, size=(B, SD[s].P)) for s in sets}
        g = np.empty(B)
        for b in range(B):
            w = {}
            for s in sets:
                sd = SD[s]
                mult = np.bincount(idxs[s][b], minlength=sd.P).astype(float)
                w[s] = mult[sd.pc] / (sd.P * sd.cnt[sd.pc])
            am = ar = 0.0
            for h in sets:
                others = [s for s in sets if s != h]
                x = np.concatenate([xs[s] for s in others])
                ww = np.concatenate([w[s] for s in others])
                kk = wmedian(x[ww > 0], ww[ww > 0])
                am += np.sum(w[h] * np.abs(E[h] + kk))
                ar += np.sum(w[h] * np.abs(E[h]))
            g[b] = 100 * (1 - am / ar)
        lo, hi = np.percentile(g, [2.5, 97.5])
        los.append(lo)
        his.append(hi)
    return dict(lo=float(np.mean(los)), lo_sd=float(np.std(los, ddof=1)),
                hi=float(np.mean(his)), hi_sd=float(np.std(his, ddof=1)), n_seeds=n_seeds, B=B)


def fixed_k(E, SD, sets, k):
    sds = [SD[s] for s in sets]
    mv = [np.abs(E[s] + k) for s in sets]
    rv = [np.abs(E[s]) for s in sets]
    lo, lo_sd, hi, hi_sd = boot_interval(sds, mv, rv)
    return dict(point=float(gain(A_point(sds, mv), A_point(sds, rv))), lo=lo, lo_sd=lo_sd, hi=hi,
                hi_sd=hi_sd, n_seeds=10, B=1000)


def main(argc, *argv):
    out = {}
    pub = load_published('moge2')
    E = {s: pub[s]['e'] for s in SETS7}
    SD = {s: SetData(pub[s]['places']) for s in SETS7}
    out['published_place_counts'] = {s: SD[s].P for s in SETS7}
    noD = [s for s in SETS7 if s != 'DIODE']
    out['pub_lobo_7'] = lobo(E, SD, SETS7)
    out['pub_lobo_noDIODE'] = lobo(E, SD, noD)
    out['pub_k0407_7'] = fixed_k(E, SD, SETS7, 0.0407)
    out['pub_k0407_noDIODE'] = fixed_k(E, SD, noD, 0.0407)
    # one benchmark left out of the seven, then LOBO on the remaining six
    drop = {}
    for x in SETS7:
        rest = [s for s in SETS7 if s != x]
        drop[x] = lobo(E, SD, rest)
    out['pub_lobo_drop_one'] = drop
    out['count_not_shown_other_than_DIODE'] = sum(1 for x in SETS7 if x != 'DIODE' and drop[x]['lo'] <= 0)
    out['sets_not_shown'] = [x for x in SETS7 if drop[x]['lo'] <= 0]
    # alternatives: refit inside each draw
    out['alt_pub_lobo_7_refit'] = lobo_refit(E, SD, SETS7)
    out['alt_pub_lobo_noDIODE_refit'] = lobo_refit(E, SD, noD)
    # alternative: own MoGe-2 run
    P = load_panel('panel')
    Eo = {s: P[s]['e_old'] for s in SETS7}
    SDo = {s: SetData(P[s]['places']) for s in SETS7}
    out['alt_own_lobo_7'] = lobo(Eo, SDo, SETS7)
    out['alt_own_lobo_noDIODE'] = lobo(Eo, SDo, noD)
    out['alt_own_k0407_noDIODE'] = fixed_k(Eo, SDo, noD, 0.0407)
    json.dump(out, open(HERE + 'out_lobo.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
