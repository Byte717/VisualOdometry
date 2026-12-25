"""Side check for 'matters' of L257.4: the lead of the average over the MoGe line under both readings of the
aggregation over sets, with each set left out in turn. 95% intervals: places redrawn within each set, sets fixed,
5,000 draws (one seed). Data: experiments/X6_claim1/odds_exposed_errors.json.gz (same place-line errors as the
source and the replicator to 1e-6).
usage: OMP_NUM_THREADS=1 python -I check_rmse_loo.py <repo>/research_autonomy
"""
import gzip
import json

import numpy as np


def main(argc: int, *argv: str) -> int:
    Z = json.load(gzip.open(f'{argv[1]}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))['sets']
    g = np.random.default_rng(20261225); m = 5000; S = list(Z); MS = {}
    for s in S:
        e, p = np.array(Z[s]['e']), np.array(Z[s]['place'])
        X = np.array([[e[:2, p == j].mean(), e[2:4, p == j].mean()] for j in np.unique(p)]); n = len(X)
        Q = np.c_[X[:, 0]**2, X[:, 1]**2, X.mean(1)**2]
        W = np.vstack([np.full(n, 1/n), g.multinomial(n, np.full(n, 1/n), size=m)/n]); MS[s] = W@Q      # row 0 = data
    def lead(sets, how):
        M = np.array([MS[s] for s in sets])          # sets x draws x (MoGe, Uni, avg) mean squares
        R = np.sqrt(M).mean(0) if how == 'mean of RMSE' else np.sqrt(M.mean(0))
        x = 100*(1-R[:, 2]/R[:, 0]); return x[0], *np.percentile(x[1:], [2.5, 97.5])
    for how in ('mean of RMSE', 'root of mean MSE'):
        print(f'{how}: all ten {"%.1f [%.1f, %.1f]" % lead(S, how)}')
        print('   ' + '; '.join(f'without {s} ' + '%.1f [%.1f, %.1f]' % lead([q for q in S if q != s], how) for s in S))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
