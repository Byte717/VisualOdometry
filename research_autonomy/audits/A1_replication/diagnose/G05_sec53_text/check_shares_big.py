"""Settle the rounding of the iBims-1 and KITTI shares (source criterion) with 2,000,000 draws each.
usage: OMP_NUM_THREADS=1 python -I check_shares_big.py <repo>/research_autonomy
"""
import gzip
import json
import math

import numpy as np


def main(argc: int, *argv: str) -> int:
    Z = json.load(gzip.open(f'{argv[1]}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))['sets']
    for s in ('iBims-1', 'KITTI'):
        e, p = np.array(Z[s]['e']), np.array(Z[s]['place'])
        X = np.array([[e[:2, p == j].mean(), e[2:4, p == j].mean()] for j in np.unique(p)]); a, b = X.T; n = len(X)
        rng = np.random.default_rng([4242, n]); hit = tot = 0
        for _ in range(100):
            I = rng.integers(n, size=(20000, n)); A, B = a[I], b[I]
            cov = ((A-A.mean(1, keepdims=True))*(B-B.mean(1, keepdims=True))).mean(1)
            h = np.sqrt(np.maximum(cov, 0)) <= np.minimum(A.std(1), B.std(1)); hit += h.sum(); tot += len(h)
        q = hit/tot
        print(f'{s:8s} share {100*q:.3f}% from {tot:,} draws, binomial SE {100*math.sqrt(q*(1-q)/tot):.3f}; SE of a 10,000-draw share {100*math.sqrt(q*(1-q)/1e4):.2f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
