"""Sensitivity of the recount to choices PREREG.md leaves open (draw scheme, seed use, quantile rule).
usage: python -I sensitivity.py <repo root>"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tb1_recount as T   # noqa: E402


def U_of(d, R, idxs, method='linear'):
    q = 1 - T.ALPHA / len(R)
    return min(float(np.quantile(d['PM'][r][idx].std(axis=1), q, method=method)) for r, idx in zip(R, idxs))


def main(argc: int, *argv: str) -> int:
    data = T.load(argv[1])
    g = 'camera unknown'
    sets = list(T.TABLE4)
    Rs = {s: [r for r in data[s]['PM'] if T.in_group(g, r) and T.eligible(s, r)] for s in sets}
    print('camera unknown U_s under alternative schemes; S for reference')
    print('set | S | shared, one rng in Table 4 order | fresh rng per set | independent per run | quantile higher | inverted_cdf | 10 other seeds min..max | n seeds U<S')
    rng = np.random.default_rng(T.SEED)
    shared = {s: rng.integers(data[s]['P'], size=(T.NBOOT, data[s]['P'])) for s in sets}
    rng2 = np.random.default_rng(T.SEED)
    for s in sets:
        d, R = data[s], Rs[s]
        a = U_of(d, R, [shared[s]] * len(R))
        fr = np.random.default_rng(T.SEED).integers(d['P'], size=(T.NBOOT, d['P']))
        b = U_of(d, R, [fr] * len(R))
        c = U_of(d, R, [rng2.integers(d['P'], size=(T.NBOOT, d['P'])) for _ in R])
        h = U_of(d, R, [shared[s]] * len(R), 'higher')
        ic = U_of(d, R, [shared[s]] * len(R), 'inverted_cdf')
        o = []
        for k in range(1, 11):
            ix = np.random.default_rng(T.SEED + k).integers(d['P'], size=(T.NBOOT, d['P']))
            o.append(U_of(d, R, [ix] * len(R)))
        print(f"{s} | {d['S']:.4f} | {a:.4f} | {b:.4f} | {c:.4f} | {h:.4f} | {ic:.4f} | {min(o):.4f}..{max(o):.4f} | {sum(x < d['S'] for x in o)}/10")
    print('\npositive control coverage under other control seeds (camera unknown), 200 plants, 2000 redraws')
    for s in T.HEADLINE:
        d, R = data[s], Rs[s]
        cov = []
        for k in range(0, 5):
            crng = np.random.default_rng(T.SEED + 1000 * k) if k else np.random.default_rng(T.SEED)
            n = 0
            for _ in range(T.NPLANT):
                delta = crng.normal(0, d['S'], d['P'])
                idx = crng.integers(d['P'], size=(T.NBOOT_PLANT, d['P']))
                q = 1 - T.ALPHA / len(R)
                U = min(float(np.quantile((d['PM'][r] - delta)[idx].std(axis=1), q)) for r in R)
                n += U >= float(delta.std())
            cov.append(n)
        print(f'{s}: covered {cov} (first = the main seed; others seeds {[T.SEED + 1000 * k for k in range(1, 5)]})')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
