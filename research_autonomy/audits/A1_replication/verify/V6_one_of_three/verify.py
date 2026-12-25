"""V6_one_of_three: independent check of UniK3D-L's whole-photo, unknown-camera gain over MoGe-2 (seven sets) and of
how often its lower end is above 0 over repeated bootstrap draws. Reads only raw data; imports no project code.
usage: python -I verify.py <repo research_autonomy root>"""
import gzip
import json
import re
import sys
from math import comb

import numpy as np

SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
SIX = [s for s in SEVEN if s != 'DIODE']
FIVE = ['moge2', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2']
LEADS = ['metricanything_pointmap', 'unik3d', 'foundationgeo']


def main(argc: int, *argv: str) -> int:
    root = argv[1]
    z = np.load(f'{root}/results/dimed_errors/errors_44runs.npz')
    E, runs = z['E'], [str(r) for r in z['runs']]
    ds, fn, pl = z['ds'].astype(str), z['fn'].astype(str), z['pl'].astype(str)
    ok = np.isfinite(E).all(1)
    print(f'npz: {len(ds)} photos, {int((~ok).sum())} with a non-finite value in some run')
    # places as in the paper (Table 4 counts): NYUv2 photo number // 8, DDAD frame // 80, others the stored place
    blk = np.array([str(int(re.findall(r'\d+', f)[-1]) // 8) if s == 'NYUv2' else str(int(f.split('/')[1]) // 80) if s == 'DDAD' else p
                    for s, f, p in zip(ds, fn, pl)])
    E, ds, fn, blk = E[ok], ds[ok], fn[ok], blk[ok]
    print('places per set:', {s: len(set(blk[ds == s])) for s in SEVEN})

    # whole-photo records
    R = {}
    for line in gzip.open(f'{root}/results/x22/records.jsonl.gz', 'rt'):
        r = json.loads(line)
        if r['frame'] == 'W' and r['cam'] in 'UK' and r['model'] in FIVE:
            k = (r['model'], r['set'], r['id'], r['cam'])
            assert k not in R
            R[k] = r
    lost = set()
    for j, (s, f) in enumerate(zip(ds, fn)):
        if s == 'DIODE':
            continue
        for m in FIVE:
            for c in 'UK':
                r = R.get((m, s, f, c))
                if r is None or r['e'] is None or r['n'] < .99 * r['n_truth']:
                    lost.add(j)
    print(f'whole-photo records: {len(R)}; photos lost by any model/camera (left out for all): {len(lost)}')
    keep = np.array([j not in lost for j in range(len(ds))])
    # also check the place label in the records equals the derived one
    bad = sum(1 for (m, s, f, c), r in R.items() if m == 'moge2' and c == 'U' and r['place'] != blk[(ds == s) & (fn == f)][0])
    print(f'record place labels that differ from the derived ones: {bad}')

    def whole(m):
        return np.array([E[j, runs.index(m)] if s == 'DIODE' else R[(m, s, f, 'U')]['e'] for j, (s, f) in enumerate(zip(ds, fn))], float)

    W = {m: whole(m) for m in ['moge2'] + LEADS}
    d, b = ds[keep], blk[keep]
    W = {m: v[keep] for m, v in W.items()}
    cols = ['moge2'] + LEADS
    # place means of |e| per set (places sorted as np.unique sorts them)
    PM = {}
    for s in SEVEN:
        k = d == s
        q, j = np.unique(b[k], return_inverse=True)
        PM[s] = np.stack([np.bincount(j, np.abs(W[m][k])) / np.bincount(j) for m in cols], 1)
    point = np.mean([PM[s].mean(0) for s in SEVEN], 0)
    g0 = {m: 100 * (1 - point[i + 1] / point[0]) for i, m in enumerate(LEADS)}
    print('point gains over MoGe-2, whole photos, unknown camera, seven sets:', {m: round(v, 4) for m, v in g0.items()})

    def lows_from_weights(Ws):
        """Ws: {set: B x n count matrix}; returns the 2.5% and 97.5% ends of the gain of each lead."""
        M = np.mean([Ws[s] @ PM[s] / PM[s].shape[0] for s in SEVEN], 0)
        g = 100 * (1 - M[:, 1:] / M[:, :1])
        return np.percentile(g, 2.5, axis=0), np.percentile(g, 97.5, axis=0)

    # (a) the frozen draw of the paper's program: default_rng([20261223, i]).multinomial, B = 10,000, sets in SEVEN order
    Wf = {s: np.random.default_rng([20261223, i]).multinomial(PM[s].shape[0], np.full(PM[s].shape[0], 1 / PM[s].shape[0]), 10000) for i, s in enumerate(SEVEN)}
    lo, hi = lows_from_weights(Wf)
    print('(a) frozen draw (seed 20261223, B 10000): ' + '; '.join(f'{m} {g0[m]:.4f} [{lo[i]:+.4f}, {hi[i]:.4f}]' for i, m in enumerate(LEADS)))
    print(f'    leads with lower end > 0: {int((lo > 0).sum())} of 3')

    # (b) after.py section 3 re-implemented: seeds 1000..1019, r.integers per set in SEVEN order, B 10000
    def after_low(seed):
        r = np.random.default_rng(seed); w = []
        for s in SEVEN:
            n = PM[s].shape[0]; v = PM[s][:, [2, 0]]  # unik3d, moge2
            w.append(v[r.integers(0, n, (10000, n))].mean(1))
        zz = np.mean(w, 0); return float(np.percentile(100 * (1 - zz[:, 0] / zz[:, 1]), 2.5))
    L20 = [after_low(1000 + s) for s in range(20)]
    print(f'(b) after.py scheme, seeds 1000-1019: above 0 in {sum(x > 0 for x in L20)} of 20; lows ' + ' '.join(f'{x:+.3f}' for x in L20))

    # (c) my own stream: independent seeds (PCG64 SeedSequence 777000+k), multinomial counts, B 10000, 600 repeats
    NS = 600; lowsU = np.empty(NS); allc = np.empty((NS, 3))
    for k in range(NS):
        r = np.random.default_rng([777000 + k])
        Ws = {s: r.multinomial(PM[s].shape[0], np.full(PM[s].shape[0], 1 / PM[s].shape[0]), 10000) for s in SEVEN}
        lo_k, _ = lows_from_weights(Ws); allc[k] = lo_k; lowsU[k] = lo_k[1]
    p = float((lowsU > 0).mean()); se = (p * (1 - p) / NS) ** .5
    print(f'(c) own seeds, {NS} repeats of B 10000: UniK3D-L lower end mean {lowsU.mean():+.4f}, sd {lowsU.std(ddof=1):.4f}, above 0 in {int((lowsU > 0).sum())} of {NS} = {p:.3f} (se {se:.3f})')
    cnt = (allc > 0).sum(1)
    print('    count of the three leads with lower end > 0 over repeats: ' + ', '.join(f'{c}: {int((cnt == c).sum())}' for c in range(4)))
    print(f'    MetricAnything lower end min over repeats {allc[:, 0].min():+.3f}; FoundationGeo-1.1 lower end max {allc[:, 2].max():+.3f}')

    # (d) the bootstrap lower end at very large B (the quantity a B = 10,000 run estimates)
    r = np.random.default_rng([424242]); G = []
    for chunk in range(40):  # 40 x 50,000 = 2,000,000 draws
        Ws = {s: r.multinomial(PM[s].shape[0], np.full(PM[s].shape[0], 1 / PM[s].shape[0]), 50000) for s in SEVEN}
        M = np.mean([Ws[s] @ PM[s][:, [0, 2]] / PM[s].shape[0] for s in SEVEN], 0); G.append(100 * (1 - M[:, 1] / M[:, 0]))
    G = np.concatenate(G)
    print(f'(d) B = {len(G):,}: UniK3D-L 2.5% end {np.percentile(G, 2.5):+.4f}, 97.5% end {np.percentile(G, 97.5):.4f}; share of draws with gain <= 0: {100 * (G <= 0).mean():.3f}%')

    # (e) binomial reading of 18 of 20
    def P(kmin, kmax, n, p): return sum(comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(kmin, kmax + 1))
    print(f'(e) with p = {p:.3f}: expected count of 20 = {20 * p:.1f}; P(count >= 18) = {P(18, 20, 20, p):.3f}; P(count = 18) = {P(18, 18, 20, p):.3f}; P(count <= 15) = {P(0, 15, 20, p):.3f}')
    # Clopper-Pearson 95% for 18/20 by bisection on the binomial tail
    def cp(k, n):
        def solve(f):
            a, c = 0.0, 1.0
            for _ in range(80):
                m = (a + c) / 2
                if f(m): c = m
                else: a = m
            return (a + c) / 2
        lo_ = solve(lambda q: P(k, n, n, q) >= .025)
        hi_ = solve(lambda q: P(0, k, n, q) <= .025)
        return lo_, hi_
    a, c = cp(18, 20); print(f'    Clopper-Pearson 95% interval for the rate from 18 of 20: [{a:.3f}, {c:.3f}]')
    json.dump(dict(point=g0, frozen_low=dict(zip(LEADS, lo.tolist())), frozen_high=dict(zip(LEADS, hi.tolist())), after_seeds_1000_1019=L20,
                   own_repeats=NS, own_above0=int((lowsU > 0).sum()), own_mean_low=float(lowsU.mean()), own_sd_low=float(lowsU.std(ddof=1)),
                   bigB_low=float(np.percentile(G, 2.5)), bigB_high=float(np.percentile(G, 97.5)), count_dist={str(c): int((cnt == c).sum()) for c in range(4)}),
              open(argv[2], 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
