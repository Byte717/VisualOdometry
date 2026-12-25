"""Skeptic re-check of B09 (S1 seventh line, Metric3D run). Independent code: does not import e28 or LINES code.
usage: py.sh seventh_line.py      (CPU, well under a minute)
Reads results/dimed_errors/errors_44runs.npz only. Seven-line K "maker" table:
  MoGe = moge2_withK, moge3_withK, metricanything_pointmap_withK, metricanything_depthmap
  Uni = unidepth_v2_withK, unik3d_withK; FoundationGeo = foundationgeo_withK; Depth Pro = depth_pro_withK, depthpro2_withK
  Metric3D = metric3d_v2 (plain, ViT-L, true camera) OR metric3d_v2_vitg_withK; DA3 = da3_metric_withK; DepthVLM = depthvlm_withK
Counting T: places = drives (KITTI), scenes (ETH3D, HAMMER), scans (DIODE), photos (NYUv2, DDAD, iBims-1); photos equal in a place,
places equal in a set, sets equal. err_n = mean over all n-subsets of lines of mean |mean of line errors|. gain7 = 100 (1 - err7/err6).
Bootstrap: places redrawn within each set, sets fixed. Two schemes: (a) e28's draw scheme re-implemented (rng [20261223, i], 10,000
multinomial draws, i = index in the seven-set order) to check the printed values; (b) my own rng, 5 x 20,000 draws, for the MC limit."""
import itertools
import os

import numpy as np

RA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', '..'))
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
LOCKED = ('delivery_area', 'pipes', 'terrace')


def load():
    z = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')
    ds, fn, pl = z['ds'].astype(str), z['fn'].astype(str), z['pl'].astype(str)
    assert not any(f.split('/')[0] in LOCKED for f in fn[ds == 'ETH3D'])
    E = z['E']; assert np.isfinite(E).all()
    runs = [str(r) for r in z['runs']]
    return {r: E[:, j] for j, r in enumerate(runs)}, ds, pl, fn


def lines(m3d):
    w = lambda *a: [x + '_withK' for x in a]
    return [w('moge2', 'moge3', 'metricanything_pointmap') + ['metricanything_depthmap'], w('unidepth_v2', 'unik3d'), w('foundationgeo'),
            w('depth_pro', 'depthpro2'), [m3d], w('da3_metric'), w('depthvlm')]


def photo_cols(E, L):
    """per photo: [|avg of all 7 lines|, mean over the 7 six-subsets of |avg of 6 lines|]"""
    X = np.stack([np.mean([E[m] for m in v], 0) for v in L], 1)
    c7 = np.abs(X.mean(1))
    c6 = np.mean([np.abs(X[:, list(s)].mean(1)) for s in itertools.combinations(range(7), 6)], 0)
    return np.stack([c7, c6], 1)


def place_ids(ds, pl, fn):
    # counting T: NYUv2/DDAD photos own places (npz 'pl' already equals the photo there); others as stored in pl
    return pl


def set_tables(P, ds, pid):
    out = {}
    for s in SEVEN:
        k = ds == s; u, j = np.unique(pid[k], return_inverse=True); n = len(u)
        S = np.zeros((n, P.shape[1])); np.add.at(S, j, P[k]); c = np.bincount(j, minlength=n).astype(float)
        out[s] = S / c[:, None]               # place means, n x 2
    return out


def weights_e28(n, i, draws=10000):
    return np.random.default_rng([20261223, i]).multinomial(n, np.full(n, 1 / n), draws) / n


def weights_own(n, rng, draws):
    # independent scheme: uniform integer resample of places, counted by bincount
    idx = rng.integers(0, n, (draws, n)); C = np.zeros((draws, n)); np.add.at(C, (np.arange(draws)[:, None], idx), 1); return C / n


def summarise(PM, Wd, sets):
    """point value and percentile ends of gain7 for the chosen sets; Wd[s] = draws x places weights (rows sum to 1)."""
    pt = np.mean([PM[s].mean(0) for s in sets], 0); g0 = 100 * (1 - pt[0] / pt[1])
    d = np.mean([Wd[s] @ PM[s] for s in sets], 0); g = 100 * (1 - d[:, 0] / d[:, 1]); lo, hi = np.percentile(g, [2.5, 97.5])
    return g0, lo, hi


def fmt(q): return f'{q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}] -> {q[0]:.1f} [{q[1]:.1f}, {q[2]:.1f}]'


def main(argc: int, *argv: str) -> int:
    E, ds, pl, fn = load(); pid = place_ids(ds, pl, fn)
    print('places:', {s: len(set(pid[ds == s])) for s in SEVEN}, 'photos', len(ds))
    SIX = [s for s in SEVEN if s != 'DIODE']; noH = lambda S: [s for s in S if s != 'HAMMER']
    combos = [('7 sets', SEVEN), ('7 sets w/o HAMMER', noH(SEVEN)), ('w/o DIODE', SIX), ('w/o DIODE, HAMMER', noH(SIX))]
    PMs = {r: set_tables(photo_cols(E, lines(r)), ds, pid) for r in ('metric3d_v2', 'metric3d_v2_vitg_withK')}
    n = {s: PMs['metric3d_v2'][s].shape[0] for s in SEVEN}
    print('\n(a) e28 draw scheme (seed [20261223, i], 10,000 draws)')
    W = {s: weights_e28(n[s], i) for i, s in enumerate(SEVEN)}
    for r, PM in PMs.items():
        for name, S in combos: print(f'  {r:24s} {name:20s} {fmt(summarise(PM, W, S))}')
    del W
    print('\n(b) own rng, 5 blocks of 20,000 draws each (same draws for both runs within a block)')
    for b in range(5):
        rng = np.random.default_rng(424242 + b); W = {s: weights_own(n[s], rng, 20000) for s in SEVEN}
        for r, PM in PMs.items():
            print(f'  block {b} {r:24s} ' + ' | '.join(f'{name}: {summarise(PM, W, S)[1]:.3f},{summarise(PM, W, S)[2]:.3f}' for name, S in combos))
        del W
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
