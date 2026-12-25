"""18 published runs against MoGe-2 on the seven benchmarks (cut photos, published runs).

Comparisons: A unknown camera vs MoGe-2; B unknown vs MoGe-2 + .0407; C true camera vs MoGe-2
(true camera); K the constant on MoGe-2 (unknown); KK the constant on MoGe-2 (true camera);
O each model and MoGe-2 with its own constant (fitted on the other six benchmarks, again in
every draw). Place intervals: stratified redraw of places, same draw for all models.
Over sets: t interval over the seven per-set gains. Leave-one-set-out counts for A, B, C.
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N1_front_methods')
from common import (load_npz, SETS7, RUNS18, CONST, draw_counts, t_interval)  # noqa: E402

OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N1_front_methods/compare18.json'


def main(argc, *argv):
    n_seeds = int(argv[1]) if argc > 1 else 20
    B = int(argv[2]) if argc > 2 else 1000
    E, runs, sets, rows, fn = load_npz()
    ri = {r: i for i, r in enumerate(runs)}
    cols = list(runs) + ['moge2+c', 'moge2_withK+c']
    ci = {c: i for i, c in enumerate(cols)}
    X = np.concatenate([np.abs(E), np.abs(E[:, [ri['moge2']]] + CONST),
                        np.abs(E[:, [ri['moge2_withK']]] + CONST)], axis=1)
    PM = {s: sets[s].pm(X[rows[s]]) for s in SETS7}
    place_counts = {s: int(sets[s].n_pl) for s in SETS7}
    photo_counts = {s: int(len(rows[s])) for s in SETS7}

    comps = {}
    for r in RUNS18:
        comps[('A', r)] = (ci[r], ci['moge2'])
        comps[('B', r)] = (ci[r], ci['moge2+c'])
        comps[('C', r)] = (ci[r + '_withK'], ci['moge2_withK'])
    comps[('K', 'moge2+c')] = (ci['moge2+c'], ci['moge2'])
    comps[('KK', 'moge2_withK+c')] = (ci['moge2_withK+c'], ci['moge2_withK'])

    # point values
    Mset = np.array([PM[s].mean(0) for s in SETS7])  # 7 x ncol
    res = {'place_counts': place_counts, 'photo_counts': photo_counts, 'n_seeds': n_seeds, 'B': B,
           'comps': {}, 'loo': {}}
    for key, (m, ref) in comps.items():
        g_set = 100 * (1 - Mset[:, m] / Mset[:, ref])
        g = 100 * (1 - Mset[:, m].mean() / Mset[:, ref].mean())
        tm, tlo, thi = t_interval(g_set)
        res['comps']['%s|%s' % key] = {
            'point': g, 'per_set': dict(zip(SETS7, g_set.tolist())),
            'M_model': Mset[:, m].mean(), 'M_ref': Mset[:, ref].mean(),
            'M_set_model': dict(zip(SETS7, Mset[:, m].tolist())),
            'M_set_ref': dict(zip(SETS7, Mset[:, ref].tolist())),
            'over_sets': [tm, tlo, thi], 'lo': [], 'hi': []}
        for k, s in enumerate(SETS7):
            keep = [j for j in range(7) if j != k]
            gl = 100 * (1 - Mset[keep, m].mean() / Mset[keep, ref].mean())
            res['loo'].setdefault('%s|%s' % key, {})[s] = {'point': gl, 'lo': [], 'hi': []}

    t0 = time.time()
    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        Mb = []
        for s in SETS7:
            C = draw_counts(rng, sets[s].n_pl, B)
            Mb.append(C @ PM[s] / sets[s].n_pl)  # B x ncol
        Mb = np.stack(Mb, 0)  # 7 x B x ncol
        full = Mb.mean(0)
        for key, (m, ref) in comps.items():
            g = 100 * (1 - full[:, m] / full[:, ref])
            lo, hi = np.percentile(g, [2.5, 97.5])
            d = res['comps']['%s|%s' % key]
            d['lo'].append(lo)
            d['hi'].append(hi)
            for k, s in enumerate(SETS7):
                keep = [j for j in range(7) if j != k]
                part = Mb[keep].mean(0)
                gl = 100 * (1 - part[:, m] / part[:, ref])
                lo, hi = np.percentile(gl, [2.5, 97.5])
                dd = res['loo']['%s|%s' % key][s]
                dd['lo'].append(lo)
                dd['hi'].append(hi)
    res['seconds'] = time.time() - t0
    with open(OUT, 'w') as f:
        json.dump(res, f, indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
