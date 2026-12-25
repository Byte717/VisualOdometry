"""Each model (18 runs) and MoGe-2 with its own constant, unknown camera, cut photos.

Own constant for benchmark h: the k that makes the model's average |e + k| on the other six
benchmarks smallest (photos equal within place, places within set, sets equal), i.e. minus the
weighted median of e with those weights. Fitted again in every draw (weights follow the redrawn
places). Gain over MoGe-2 with its own constant; same draws for all models.
Also: the LOSO constant on MoGe-2 alone (gain of MoGe-2 + own constant over plain MoGe-2) and the
per-set count of benchmarks where it lowers MoGe-2's error (alternative reading for M16.5).
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N1_front_methods')
from common import load_npz, SETS7, RUNS18, draw_counts  # noqa: E402

OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N1_front_methods/ownconst_B%d.json'


def main(argc, *argv):
    n_seeds = int(argv[1]) if argc > 1 else 20
    B = int(argv[2]) if argc > 2 else 1000
    E, runs, sets, rows, fn = load_npz()
    ri = {r: i for i, r in enumerate(runs)}
    cols = ['moge2'] + RUNS18
    # global place index
    off = {}
    o = 0
    for s in SETS7:
        off[s] = o
        o += sets[s].n_pl
    n_glob = o
    pidx = {s: off[s] + sets[s].inv for s in SETS7}
    w0 = {s: 1.0 / (sets[s].n_ph[sets[s].inv] * sets[s].n_pl * 6.0) for s in SETS7}

    prep = {}
    for j in cols:
        e = E[:, ri[j]]
        for h in SETS7:
            oth = [s for s in SETS7 if s != h]
            eo = np.concatenate([e[rows[s]] for s in oth])
            po = np.concatenate([pidx[s] for s in oth])
            wo = np.concatenate([w0[s] for s in oth])
            order = np.argsort(eo, kind='stable')
            prep[(j, h)] = (eo[order], po[order], wo[order], e[rows[h]])

    def run(Cglob, Cset):
        Bn = Cglob.shape[0]
        M = {}
        K = {}
        for j in cols:
            Mh = np.zeros((Bn, 7))
            Kh = np.zeros((Bn, 7))
            for hi, h in enumerate(SETS7):
                es, ps, ws, eh = prep[(j, h)]
                W = Cglob[:, ps] * ws[None, :]
                cum = np.cumsum(W, axis=1)
                half = cum[:, -1:] / 2.0
                idx = np.argmax(cum >= half, axis=1)
                k = -es[idx]
                Kh[:, hi] = k
                Y = np.abs(eh[None, :] + k[:, None])
                PMh = Y @ sets[h].A.T  # B x n_pl
                Mh[:, hi] = (Cset[h] * PMh).sum(1) / sets[h].n_pl
            M[j] = Mh
            K[j] = Kh
        return M, K

    # point
    Cg = np.ones((1, n_glob))
    Cs = {s: np.ones((1, sets[s].n_pl)) for s in SETS7}
    M0, K0 = run(Cg, Cs)
    # plain MoGe-2 per set (for LOSO constant effect)
    plain = np.array([sets[s].pm(np.abs(E[rows[s], ri['moge2']])[:, None]).mean() for s in SETS7])
    res = {'n_seeds': n_seeds, 'B': B, 'point': {}, 'lo': {}, 'hi': {},
           'moge2_own_k_per_set': dict(zip(SETS7, K0['moge2'][0].tolist())),
           'moge2_own_vs_plain_per_set': dict(zip(SETS7, (100 * (1 - M0['moge2'][0] / plain)).tolist())),
           'moge2_own_vs_plain_point': 100 * (1 - M0['moge2'][0].mean() / plain.mean()),
           'moge2_own_vs_plain_lo': [], 'moge2_own_vs_plain_hi': []}
    for j in RUNS18:
        res['point'][j] = 100 * (1 - M0[j][0].mean() / M0['moge2'][0].mean())
        res['lo'][j] = []
        res['hi'][j] = []
    PMplain = {s: sets[s].pm(np.abs(E[rows[s], ri['moge2']])[:, None])[:, 0] for s in SETS7}
    t0 = time.time()
    for seed in range(n_seeds):
        rng = np.random.default_rng(5000 + seed)
        Cs = {s: draw_counts(rng, sets[s].n_pl, B) for s in SETS7}
        Cg = np.concatenate([Cs[s] for s in SETS7], axis=1)
        M, K = run(Cg, Cs)
        ref = M['moge2'].mean(1)
        for j in RUNS18:
            g = 100 * (1 - M[j].mean(1) / ref)
            lo, hi = np.percentile(g, [2.5, 97.5])
            res['lo'][j].append(lo)
            res['hi'][j].append(hi)
        pl = np.stack([(Cs[s] @ PMplain[s]) / sets[s].n_pl for s in SETS7], 1).mean(1)
        g = 100 * (1 - ref / pl)
        lo, hi = np.percentile(g, [2.5, 97.5])
        res['moge2_own_vs_plain_lo'].append(lo)
        res['moge2_own_vs_plain_hi'].append(hi)
        print('seed', seed, round(time.time() - t0, 1), flush=True)
    res['seconds'] = time.time() - t0
    with open(OUT % B, 'w') as f:
        json.dump(res, f, indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
