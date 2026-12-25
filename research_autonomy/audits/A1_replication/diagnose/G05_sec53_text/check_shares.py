"""Diagnosis of L251.18 / L251.19 (share of place redraws in which a wrong truth could give all of c_place).
1. Rerun the source (code/paper_numbers_3.py, truth()) unchanged, with its own seed, and print the unrounded shares.
2. Estimate the same share under the source's criterion with many more draws (iBims-1, KITTI) and exactly (FIORD).
3. Split the share into draws with a positive place part and draws with c_place <= 0 or one place only.
usage: OMP_NUM_THREADS=1 python -I check_shares.py <repo>/research_autonomy
"""
import gzip
import itertools
import json
import math
import sys

import numpy as np


def main(argc: int, *argv: str) -> int:
    root = argv[1]
    sys.path.insert(0, f'{root}/code')
    import paper_numbers_3 as P3

    # --- 1. the source, unchanged: replay its random stream and capture unrounded shares
    Z = json.load(gzip.open(f'{root}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))['sets']
    g = np.random.default_rng(20261224)
    alone, calm = P3.alone, P3.calm
    lines = {}
    print('1. source replay (seed 20261224, 10,000 draws per set, the same order of calls as truth())')
    for s, (n, c, cp) in P3.TABLE4.items():
        e, p = np.array(Z[s]['e']), np.array(Z[s]['place'])
        X = np.array([[e[:2, p == j].mean(), e[2:4, p == j].mean()] for j in np.unique(p)]); a, b = X.T
        lines[s] = X
        w = alone(a, b)
        B = np.array([(alone(*Y.T), calm(*Y.T)) for Y in (X[g.integers(n, size=n)] for _ in range(10000))])
        r = min(w, calm(a, b)); z = g.standard_normal(400000)*r
        _ = [z+g.standard_normal(400000)*np.sqrt(max(k.var()-r*r, 0)) for k in (a, b)]   # consumes the stream as the source does
        share = 100*np.mean(B[:, 0] <= B[:, 1])
        dag = w > calm(a, b)
        print(f'  {s:10s} n={n:3d} needed={w:.4f} calm={calm(a, b):.4f} dagger={dag} share={share:.2f}%' + ('  <- printed' if dag else ''))

    # --- 2. precise shares under the source criterion: sqrt(max(mean(a'b'),0)) <= min(std a, std b)
    print('\n2. many draws, source criterion (counts c_place<=0 draws and one-place draws as "can give all")')
    for s in ('iBims-1', 'KITTI'):
        X = lines[s]; n = len(X); a, b = X.T
        rng = np.random.default_rng([20261225, n]); res = []
        tot_hit = tot_pos_hit = tot = tot_neg = 0
        for k in range(20):
            I = rng.integers(n, size=(20000, n)); A, Bb = a[I], b[I]
            x, y = A-A.mean(1, keepdims=True), Bb-Bb.mean(1, keepdims=True)
            cov = (x*y).mean(1); sm = np.minimum(A.std(1), Bb.std(1))
            hit = np.sqrt(np.maximum(cov, 0)) <= sm
            res.append(100*hit.mean()); tot_hit += hit.sum(); tot_pos_hit += (hit & (cov > 0)).sum(); tot += len(hit); tot_neg += (cov <= 0).sum()
        res = np.array(res)
        print(f'  {s:8s} share={100*tot_hit/tot:.2f}% (20 x 20,000 draws; sd of a 10,000-draw share ~ {res.std(ddof=1)*math.sqrt(2):.2f}); '
              f'with c_place>0 only: {100*tot_pos_hit/tot:.2f}%; draws with c_place<=0: {100*tot_neg/tot:.3f}%')
        # chance that a single 10,000-draw estimate rounds to the printed value
    # FIORD: exact over all 4^4 ordered draws
    X = lines['FIORD']; n = len(X); a, b = X.T
    hit = pos_hit = one = neg = 0
    for I in itertools.product(range(n), repeat=n):
        I = list(I); A, Bb = a[I], b[I]; x, y = A-A.mean(), Bb-Bb.mean(); cov = np.mean(x*y); sm = min(A.std(), Bb.std())
        h = math.sqrt(max(cov, 0)) <= sm
        hit += h; pos_hit += h and cov > 1e-15; one += len(set(I)) == 1; neg += cov <= 1e-15
    N = n**n
    print(f'  FIORD    exact share={100*hit/N:.2f}% ({hit}/{N}); with c_place>0 only: {100*pos_hit/N:.2f}%; one-place draws: {one}; draws with c_place<=0 (incl. one-place): {neg}')
    print(f'  FIORD    c_place of the data = {P3.c_of(a-a.mean(), b-b.mean()):.3f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
