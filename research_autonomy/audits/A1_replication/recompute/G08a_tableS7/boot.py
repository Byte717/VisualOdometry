"""G08a_tableS7 blind replication, step 2: point values and place-redraw intervals of Table S7.

Reading (paper section 3.1, 5.5, S8):
  A = mean over sets (equal) of mean over places (equal) of mean over photos of |e|.
  gain % = 100 * (1 - A_X / A_ref); MoGe-2 + constant: per-photo e + .0407.
  Interval: redraw whole places with replacement within every set (sets fixed), the same draw for all
  models, both feedings and all columns; percentile method (numpy 'linear'), 2.5 and 97.5.
  Whole minus cut: difference of the two gains on the same draw (paired).
Seeds: 20 independent seeds x B = 1000 draws; report mean and sd over seeds of each interval end.
"""
import json
import numpy as np

OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G08a_tableS7'
SETS7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
RUN6 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER']
MA, UK, FG, UD = 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2'
ROWS = [  # (paper line, cam, X, ref)
    (627, 'K', 'moge2c', 'moge2'), (628, 'K', MA, 'moge2'), (629, 'K', UK, 'moge2'),
    (630, 'K', FG, 'moge2'), (631, 'K', UD, 'moge2'),
    (632, 'U', 'moge2c', 'moge2'), (633, 'U', MA, 'moge2'), (634, 'U', UK, 'moge2'),
    (635, 'U', FG, 'moge2'), (636, 'U', UD, 'moge2'),
    (637, 'U', MA, 'moge2c'), (638, 'U', UK, 'moge2c'), (639, 'U', FG, 'moge2c'), (640, 'U', UD, 'moge2c'),
]
N_SEEDS, B = 20, 1000
PCT = (2.5, 97.5)


def stat_from_A(A7, A6, ci):
    """A7, A6: (..., K) set-averaged errors. Returns dict line -> 4 column values."""
    res = {}
    for line, cam, x, ref in ROWS:
        def g(A, feed):
            return 100.0 * (1.0 - A[..., ci[(feed, cam, x)]] / A[..., ci[(feed, cam, ref)]])
        cut = g(A7, 'cut')
        whole = g(A7, 'whole')
        whole6 = g(A6, 'whole')
        res[line] = (cut, whole, whole6, whole - cut)
    return res


def main(argc: int, *argv: str) -> int:
    z = np.load(OUT + '/place_means.npz', allow_pickle=False)
    cfgs = [tuple(c.split('|')) for c in z['cfgs']]
    ci = {c: i for i, c in enumerate(cfgs)}
    pm = {s: z['pm_' + s] for s in SETS7}

    # point values
    setmean = {s: pm[s].mean(axis=0) for s in SETS7}
    A7 = np.mean([setmean[s] for s in SETS7], axis=0)
    A6 = np.mean([setmean[s] for s in RUN6], axis=0)
    point = stat_from_A(A7, A6, ci)
    sizes = {f'{feed}|{cam}|{m}': {'A7': float(A7[ci[(feed, cam, m)]]), 'A6': float(A6[ci[(feed, cam, m)]])}
             for (feed, cam, m) in cfgs}

    # bootstrap
    ends = {line: np.zeros((N_SEEDS, 4, 2)) for line, *_ in ROWS}
    above0 = {line: np.zeros((N_SEEDS, 4)) for line, *_ in ROWS}
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(20261224 + seed)
        bm = {}
        for s in SETS7:
            P = pm[s].shape[0]
            idx = rng.integers(0, P, size=(B, P))
            bm[s] = pm[s][idx].mean(axis=1)  # B x K
        bA7 = np.mean([bm[s] for s in SETS7], axis=0)
        bA6 = np.mean([bm[s] for s in RUN6], axis=0)
        bs = stat_from_A(bA7, bA6, ci)
        for line in bs:
            for j in range(4):
                ends[line][seed, j] = np.percentile(bs[line][j], PCT)
                above0[line][seed, j] = ends[line][seed, j, 0] > 0

    out = {'n_seeds': N_SEEDS, 'B': B, 'sizes': sizes, 'rows': {}}
    print('line col point lo(mean) hi(mean) lo_sd hi_sd')
    for line, cam, x, ref in ROWS:
        for j, col in enumerate(['cut', 'whole', 'whole6', 'whole_minus_cut']):
            p = float(point[line][j])
            lo = float(ends[line][:, j, 0].mean()); hi = float(ends[line][:, j, 1].mean())
            lsd = float(ends[line][:, j, 0].std(ddof=1)); hsd = float(ends[line][:, j, 1].std(ddof=1))
            out['rows'][f'L{line}.{j + 1}'] = {
                'cam': cam, 'X': x, 'ref': ref, 'col': col, 'point': p, 'lo': lo, 'hi': hi,
                'lo_sd': lsd, 'hi_sd': hsd, 'lo_seeds': ends[line][:, j, 0].tolist(),
                'hi_seeds': ends[line][:, j, 1].tolist(),
                'n_seeds_lo_above0': int(above0[line][:, j].sum())}
            print(f'L{line}.{j + 1} {cam} {x} / {ref} {col}: {p:.2f} [{lo:.2f}, {hi:.2f}] sd {lsd:.2f} {hsd:.2f}')
    with open(OUT + '/boot_out.json', 'w') as f:
        json.dump(out, f, indent=1)
    print('sizes:')
    for k, v in sizes.items():
        print('  ', k, round(v['A7'], 4), round(v['A6'], 4))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
