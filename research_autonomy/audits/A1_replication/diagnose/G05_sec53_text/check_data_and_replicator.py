"""Diagnosis helper: (a) are the replicator's place-line errors the same as the source's (X6 odds_exposed_errors.json.gz)?
(b) the replicator's own share code (lib.stats, cov <= smax2) with many more draws: does 28.72 (KITTI) converge to the source value?
usage: OMP_NUM_THREADS=1 python -I check_data_and_replicator.py <repo>/research_autonomy
"""
import gzip
import json
import sys

import numpy as np


def main(argc: int, *argv: str) -> int:
    root = argv[1]
    sys.path.insert(0, f'{root}/audits/A1_replication/recompute/G05_sec53_text')
    import lib
    pub = lib.load_published(False); own = lib.load_own('U')
    tab = {**pub, **own}
    Z = json.load(gzip.open(f'{root}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))['sets']
    print('(a) place-line errors, replicator loaders vs source file (sorted per line)')
    for s in lib.TEN:
        a, b = lib.lines(tab[s][1])
        e, p = np.array(Z[s]['e']), np.array(Z[s]['place'])
        X = np.array([[e[:2, p == j].mean(), e[2:4, p == j].mean()] for j in np.unique(p)])
        same = len(a) == len(X) and np.allclose(np.sort(a), np.sort(X[:, 0]), atol=1e-9) and np.allclose(np.sort(b), np.sort(X[:, 1]), atol=1e-9)
        print(f'  {s:10s} places {len(a)} vs {len(X)}  identical: {same}')
    print('(b) replicator share code, KITTI and iBims-1, 200 seeds x 1,000 draws')
    for s in ('KITTI', 'iBims-1'):
        a, b = lib.lines(tab[s][1]); v = []
        for k in range(200):
            rng = np.random.default_rng([777, k])
            st = lib.stats(a, b, lib.boot_weights(len(a), 1000, rng))
            f = st['cov'] <= st['smax2']; v.append(f[~st['degenerate']].mean())
        v = np.array(v)
        print(f'  {s:8s} share {100*v.mean():.2f}% (SE {100*v.std(ddof=1)/np.sqrt(len(v)):.2f}); first 10 seeds {100*v[:10].mean():.2f}%')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
