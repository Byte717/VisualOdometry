"""V7_sec53_rmse part 2: Monte Carlo size of the interval ends (vectorised place redraws).

1. Spread of the 2.5/97.5 percentile ends over 40 seeds of 10,000 draws (the paper's draw count).
2. Converged ends from 400,000 draws, for all ten sets and for each set left out, both readings.
Reuses load() from verify_rmse.py (own code, this folder).
"""
import json
import sys

import numpy as np

sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/verify/V7_sec53_rmse')
from verify_rmse import load, SETS, ROOT  # noqa: E402


def draw_ms(data, n, rng):
    """Per-set redrawn mean squares, arrays (n,) per set and line."""
    out = {}
    for s in SETS:
        P = len(data[s]['a'])
        W = rng.multinomial(P, np.full(P, 1.0 / P), size=n).astype(float) / P  # (n, P)
        out[s] = {k: W @ (data[s][k] ** 2) for k in ('a', 'b', 'avg')}
    return out


def leads(ms, sets):
    Ra = np.stack([np.sqrt(ms[s]['a']) for s in sets]); Rv = np.stack([np.sqrt(ms[s]['avg']) for s in sets])
    l1 = 100 * (1 - Rv.mean(0) / Ra.mean(0))
    l2 = 100 * (1 - np.sqrt((Rv ** 2).mean(0)) / np.sqrt((Ra ** 2).mean(0)))
    return l1, l2


def ends(L):
    return float(np.percentile(L, 2.5)), float(np.percentile(L, 97.5))


def main(argc: int, *argv: str) -> int:
    data = load()
    res = {}
    # 1. seed spread at 10,000 draws
    lo1, hi1, lo2, hi2 = [], [], [], []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        l1, l2 = leads(draw_ms(data, 10000, rng), SETS)
        a, b = ends(l1); c, d = ends(l2)
        lo1.append(a); hi1.append(b); lo2.append(c); hi2.append(d)
    f = lambda v: (float(np.mean(v)), float(np.std(v, ddof=1)), float(np.min(v)), float(np.max(v)))
    res['seed_spread_10k'] = dict(r1_lo=f(lo1), r1_hi=f(hi1), r2_lo=f(lo2), r2_hi=f(hi2))
    print('40 seeds x 10,000 draws, all ten sets (mean, sd, min, max):')
    for k, v in res['seed_spread_10k'].items():
        print(f'  {k}: mean {v[0]:.3f} sd {v[1]:.3f} min {v[2]:.3f} max {v[3]:.3f}')
    print(f'  share of seeds with reading-1 upper end <= 18.95: {np.mean(np.array(hi1) <= 18.95):.3f}')
    # 2. converged ends, 400,000 draws in 8 chunks
    rng = np.random.default_rng(20261225)
    chunks = [draw_ms(data, 50000, rng) for _ in range(8)]
    ms = {s: {k: np.concatenate([c[s][k] for c in chunks]) for k in ('a', 'b', 'avg')} for s in SETS}
    res['converged_400k'] = {}
    for left in [None] + SETS:
        sets = SETS if left is None else [x for x in SETS if x != left]
        l1, l2 = leads(ms, sets)
        e1 = ends(l1); e2 = ends(l2)
        # share of redraws with lead <= 0 (one-sided)
        p1 = float(np.mean(l1 <= 0)); p2 = float(np.mean(l2 <= 0))
        name = 'all ten' if left is None else 'without ' + left
        res['converged_400k'][name] = dict(r1=e1, r2=e2, p_le0_r1=p1, p_le0_r2=p2)
        print(f'{name:18s} r1 [{e1[0]:6.2f}, {e1[1]:6.2f}] P(lead<=0) {p1:.4f}   '
              f'r2 [{e2[0]:6.2f}, {e2[1]:6.2f}] P(lead<=0) {p2:.4f}')
    # spread of the reading-2 'without KITTI' and 'without iBims-1' lower ends at 10,000 and 5,000 draws
    for left in ('KITTI', 'iBims-1'):
        sets = [x for x in SETS if x != left]
        for n in (5000, 10000):
            los = []
            for seed in range(40):
                r = np.random.default_rng(500 + seed)
                _, l2 = leads(draw_ms(data, n, r), sets)
                los.append(ends(l2)[0])
            los = np.array(los)
            res[f'r2_lo_without_{left}_{n}'] = (float(los.mean()), float(los.std(ddof=1)), float(np.mean(los <= 0)))
            print(f'reading 2 without {left}, {n} draws x 40 seeds: lower end mean {los.mean():.3f} '
                  f'sd {los.std(ddof=1):.3f}; share of seeds with lower end <= 0: {np.mean(los <= 0):.3f}')
    with open(ROOT + 'audits/A1_replication/verify/V7_sec53_rmse/verify_mc.json', 'w') as fh:
        json.dump(res, fh, indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
