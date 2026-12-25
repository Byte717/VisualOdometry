"""Skeptic check of B04 (A2 audit), written independently of the earlier repro script and of code/x12/*.py (nothing imported from them).
Quantity: S5 "One benchmark left out", average of five (moge2, foundationgeo, depthpro2, unidepth_v2, unik3d; plain mean of ln errors, camera unknown)
over the largest Depth Pro 2 (depthpro2_h, camera unknown), counting F (photos equal within a set, sets equal), ETH3D left out (six sets).
Places for the redraw: the 'pl' field of the npz as stored (NYUv2 and DDAD: one photo per place), as the original part_b passes 'own'.
Part 1: the stored seed with the original RNG convention (default_rng([20261223, index of set in the list of seven]).multinomial) -> printed value.
Part 2: 60 fresh seeds of 10,000 draws each with another resampler (integers + gather; same distribution) -> how often lower end > 0.
usage: python s1_seeds.py <path to errors_44runs.npz>"""
import hashlib
import sys
import time

import numpy as np

SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
FIVE = ['moge2', 'foundationgeo', 'depthpro2', 'unidepth_v2', 'unik3d']


def load(path):
    assert hashlib.sha256(open(path, 'rb').read()).hexdigest().startswith('3a4c1fb53e95c176')
    z = np.load(path); E = z['E']; runs = [str(r) for r in z['runs']]; ds = z['ds'].astype(str); pl = z['pl'].astype(str)
    assert np.isfinite(E).all()
    col = {r: E[:, i] for i, r in enumerate(runs)}
    new = np.abs(np.mean([col[m] for m in FIVE], 0)); old = np.abs(col['depthpro2_h'])
    per = {}
    for s in SEVEN:
        k = ds == s; u, j = np.unique(pl[k], return_inverse=True)
        per[s] = (np.bincount(j, new[k]), np.bincount(j, old[k]), np.bincount(j).astype(float))
    return per


def gain_from(totals, sets):
    a = np.mean([totals[s][0] / totals[s][2] for s in sets], 0); b = np.mean([totals[s][1] / totals[s][2] for s in sets], 0)
    return 100 * (1 - a / b)


def stored(per, sets, seed=20261223, draws=10000):
    tot = {}
    for i, s in enumerate(SEVEN):
        Sn, So, c = per[s]; n = len(c)
        W = np.vstack([np.ones(n), np.random.default_rng([seed, i]).multinomial(n, np.full(n, 1 / n), draws)])
        tot[s] = (W @ Sn, W @ So, W @ c)
    g = gain_from(tot, sets); return g[0], np.percentile(g[1:], 2.5), np.percentile(g[1:], 97.5), np.mean(g[1:] <= 0)


def fresh(per, sets, rng, draws=10000, chunk=5000):
    out = {s: [[], [], []] for s in sets}
    for s in sets:
        Sn, So, c = per[s]; n = len(c)
        for a in range(0, draws, chunk):
            idx = rng.integers(0, n, size=(min(chunk, draws - a), n), dtype=np.int32)
            out[s][0].append(Sn[idx].sum(1)); out[s][1].append(So[idx].sum(1)); out[s][2].append(c[idx].sum(1))
    tot = {s: tuple(np.concatenate(v) for v in out[s]) for s in sets}
    return gain_from(tot, sets)


def main(argc: int, *argv: str) -> int:
    per = load(argv[1]); six = [s for s in SEVEN if s != 'ETH3D']; t0 = time.time()
    point = gain_from({s: (per[s][0].sum(), per[s][1].sum(), per[s][2].sum()) for s in six}, six)
    print(f'point value without ETH3D: {point:.4f}; places per set: ' + ', '.join(f'{s} {len(per[s][2])}' for s in six))
    st = stored(per, six); print(f'PART 1 stored seed 20261223, 10,000 draws (original convention): {st[0]:.4f} [{st[1]:.4f}, {st[2]:.4f}]; share of draws <= 0: {100*st[3]:.3f}%  -> {"shown" if st[1] > 0 else "not shown"}')
    st7 = stored(per, SEVEN); print(f'   control, all seven sets with the same draws: {st7[0]:.2f} [{st7[1]:.2f}, {st7[2]:.2f}] (stored output: 12.8 [2.4, 22.2])')
    rng = np.random.default_rng(np.random.SeedSequence(98765))   # arbitrary, unrelated to the stored seed
    lows, shares, pooled = [], [], []
    for k in range(60):
        g = fresh(per, six, rng); lows.append(np.percentile(g, 2.5)); shares.append(np.mean(g <= 0)); pooled.append(g)
    lows = np.array(lows); P = np.concatenate(pooled)
    print(f'PART 2 60 fresh seeds x 10,000 draws (integers resampler): lower end > 0 in {int((lows > 0).sum())} of 60; lower ends {lows.min():.3f} to {lows.max():.3f}, mean {lows.mean():.3f}, sd {lows.std(ddof=1):.3f}')
    print(f'   pooled 600,000 draws: [{np.percentile(P, 2.5):.4f}, {np.percentile(P, 97.5):.4f}]; share <= 0 {100*np.mean(P <= 0):.4f}% (s.e. {100*np.sqrt(.025*.975/len(P)):.4f}%)')
    print(f'   seconds {time.time()-t0:.0f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
