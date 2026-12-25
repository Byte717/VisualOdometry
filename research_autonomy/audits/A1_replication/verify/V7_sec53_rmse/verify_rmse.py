"""V7_sec53_rmse: independent check of paper line 257 (RMSE over ten sets, lead, leave-one-out).

Own implementation; does not import the source's or the diagnostician's code.
Inputs: experiments/X6_claim1/odds_exposed_errors.json.gz (per-photo e and place labels, ten sets),
cross-checked per photo against results/dimed_errors/errors_44runs.npz for the seven benchmarks.
"""
import gzip
import json
import sys

import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'
SETS = ['iBims-1', 'DDAD', 'HAMMER', 'FIORD', 'ZEDD', 'NYUv2', 'DIODE', 'ETH3D', 'RELLIS-3D', 'KITTI']


def load():
    d = json.load(gzip.open(ROOT + 'experiments/X6_claim1/odds_exposed_errors.json.gz'))
    models = d['models']
    im = {m: i for i, m in enumerate(models)}
    out = {}
    for s in SETS:
        e = np.array(d['sets'][s]['e'], dtype=float)
        pl = np.array([str(x) for x in d['sets'][s]['place']])
        u, inv = np.unique(pl, return_inverse=True)
        P = len(u)
        cnt = np.bincount(inv, minlength=P).astype(float)
        def placemean(v):
            return np.bincount(inv, weights=v, minlength=P) / cnt
        mo = placemean(e[im['moge2']]); ma = placemean(e[im['metricanything_pointmap']])
        ud = placemean(e[im['unidepth_v2']]); uk = placemean(e[im['unik3d']])
        a = (mo + ma) / 2
        b = (ud + uk) / 2
        out[s] = dict(a=a, b=b, avg=(a + b) / 2, e=e, pl=pl, models=models)
    return out


def crosscheck_npz(data):
    z = np.load(ROOT + 'results/dimed_errors/errors_44runs.npz', allow_pickle=False)
    runs = list(z['runs'])
    res = {}
    for s in SETS:
        if s not in set(z['ds']):
            continue
        m = z['ds'] == s
        worst = 0.0
        for k, r in enumerate(['moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d']):
            x = np.sort(z['E'][m, runs.index(r)])
            y = np.sort(data[s]['e'][data[s]['models'].index(r)])
            if len(x) != len(y):
                worst = float('inf'); break
            worst = max(worst, float(np.max(np.abs(x - y))))
        res[s] = (int(m.sum()), worst)
    return res


def rms(x, w=None):
    if w is None:
        return np.sqrt(np.mean(x ** 2))
    return np.sqrt(np.sum(w * x ** 2) / np.sum(w))


def stats(data, sets, weights=None):
    """Return per-set RMSE for each line, then three aggregations."""
    R = {k: [] for k in ('a', 'b', 'avg')}
    for s in sets:
        w = None if weights is None else weights[s]
        for k in R:
            R[k].append(rms(data[s][k], w))
    R = {k: np.array(v) for k, v in R.items()}
    mean_rmse = {k: float(R[k].mean()) for k in R}              # reading 1 (source)
    root_mse = {k: float(np.sqrt(np.mean(R[k] ** 2))) for k in R}  # reading 2 (replicator primary)
    lead1 = 100 * (1 - mean_rmse['avg'] / mean_rmse['a'])
    lead2 = 100 * (1 - root_mse['avg'] / root_mse['a'])
    lead3 = float(np.mean(100 * (1 - R['avg'] / R['a'])))      # reading 3: mean of per-set leads
    return R, mean_rmse, root_mse, lead1, lead2, lead3


def boot(data, sets, n, seed):
    rng = np.random.default_rng(seed)
    L1 = np.empty(n); L2 = np.empty(n)
    Ps = {s: len(data[s]['a']) for s in sets}
    for i in range(n):
        w = {s: np.bincount(rng.integers(0, Ps[s], Ps[s]), minlength=Ps[s]).astype(float) for s in sets}
        _, _, _, l1, l2, _ = stats(data, sets, w)
        L1[i] = l1; L2[i] = l2
    q = lambda L: (float(np.percentile(L, 2.5)), float(np.percentile(L, 97.5)))
    return q(L1), q(L2)


def main(argc: int, *argv: str) -> int:
    n = int(argv[1]) if argc > 1 else 10000
    data = load()
    out = {'n_draws': n}
    print('cross-check per-photo e vs errors_44runs.npz (n photos, max abs diff after sort):')
    cc = crosscheck_npz(data)
    for s, v in cc.items():
        print(f'  {s:10s} {v[0]:5d} {v[1]:.2e}')
    out['crosscheck_npz'] = cc
    print('places:', {s: len(data[s]['a']) for s in SETS})
    R, m1, m2, l1, l2, l3 = stats(data, SETS)
    print('\nper-set RMSE over places (MoGe line a, Uni line b, average):')
    for i, s in enumerate(SETS):
        print(f'  {s:10s} a {R["a"][i]:.4f}  b {R["b"][i]:.4f}  avg {R["avg"][i]:.4f}  '
              f'MoGe-better-than-avg {R["a"][i] < R["avg"][i]}  best-line {min(R["a"][i], R["b"][i]):.4f}')
    print(f'\nreading 1, mean over sets of per-set RMSE: MoGe {m1["a"]:.6f} Uni {m1["b"]:.6f} avg {m1["avg"]:.6f}')
    print(f'reading 2, root of mean over sets of per-set MSE: MoGe {m2["a"]:.6f} Uni {m2["b"]:.6f} avg {m2["avg"]:.6f}')
    print(f'lead vs MoGe line: reading1 {l1:.4f}  reading2 {l2:.4f}  reading3 (mean of per-set leads) {l3:.4f}')
    (c1, c2) = boot(data, SETS, n, 777)
    print(f'all ten: reading1 {l1:.2f} [{c1[0]:.2f}, {c1[1]:.2f}]   reading2 {l2:.2f} [{c2[0]:.2f}, {c2[1]:.2f}]')
    out['all'] = dict(per_set={s: [float(R[k][i]) for k in ('a', 'b', 'avg')] for i, s in enumerate(SETS)},
                      reading1=m1, reading2=m2, lead1=l1, lead2=l2, lead3=l3, ci1=c1, ci2=c2)
    out['loo'] = {}
    print('\nleave one set out (lead vs MoGe line, 95% interval from place redraws within sets):')
    for j, s in enumerate(SETS):
        rest = [x for x in SETS if x != s]
        _, _, _, a1, a2, _ = stats(data, rest)
        c1, c2 = boot(data, rest, n, 1000 + j)
        inc1 = c1[0] <= 0 <= c1[1]; inc2 = c2[0] <= 0 <= c2[1]
        print(f'  without {s:10s} reading1 {a1:6.2f} [{c1[0]:6.2f}, {c1[1]:6.2f}] incl0={inc1}   '
              f'reading2 {a2:6.2f} [{c2[0]:6.2f}, {c2[1]:6.2f}] incl0={inc2}')
        out['loo'][s] = dict(lead1=a1, ci1=c1, incl0_1=bool(inc1), lead2=a2, ci2=c2, incl0_2=bool(inc2))
        sys.stdout.flush()
    with open(ROOT + 'audits/A1_replication/verify/V7_sec53_rmse/verify_rmse.json', 'w') as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
