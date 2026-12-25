"""Diagnosis of L257.1 to L257.4: rerun the source's part B6 (code/paper_numbers_2.py) unchanged, feeding it the stored
per-photo errors (results/dimed_errors/errors_44runs.npz) in memory instead of an unpacked folder, and compute the
pooled RMSE over the ten sets under both readings.
usage: OMP_NUM_THREADS=1 python -I check_rmse.py <repo>/research_autonomy
"""
import hashlib
import sys

import numpy as np


def main(argc: int, *argv: str) -> int:
    root = argv[1]
    sys.path.insert(0, f'{root}/code')
    import paper_numbers as P
    z = np.load(f'{root}/results/dimed_errors/errors_44runs.npz')
    runs = list(z['runs'])

    def published(pub, run):
        """Same result as P.published on the unpacked folder: {(set, filename): -ln(metric_scale)}."""
        j = runs.index(run); out = {}
        for s, f, e in zip(z['ds'], z['fn'], z['E'][:, j]):
            s, f = str(s), str(f)
            if s not in P.SEVEN or not np.isfinite(e): continue
            if s == 'ETH3D' and int(hashlib.sha256(f'v6split1:eth3d:{f.split("/")[0]}'.encode()).hexdigest(), 16) % 100 >= 80: continue
            v = float(np.exp(-e))
            if v and v > 0: out[s, f] = -np.log(v)
        return out
    P.published = published
    import paper_numbers_2 as P2      # wraps P.published (now the in-memory reader) in its cache
    np.seterr(all='ignore')
    print('--- source part B6, unchanged, seed 20261223 ---')
    P2.B6('in-memory', np.random.default_rng(P2.SEED))
    print('--- both readings of "root mean square error over the ten sets", same data ---')
    T = P2.table('in-memory', 'U', [P.M2, P.MA, P.UD, P.UK], P2.TEN); D = P2.pair(T)
    ms = {s: (np.mean(X[:, 0]**2), np.mean(X[:, 1]**2), np.mean(X.mean(1)**2)) for s, X in D.items()}
    M = np.array(list(ms.values()))
    mean_of_rmse = np.sqrt(M).mean(0); rms_of_mse = np.sqrt(M.mean(0))
    print(f'mean over sets of per-set RMSE (source): MoGe {mean_of_rmse[0]:.6f}, Uni {mean_of_rmse[1]:.6f}, average {mean_of_rmse[2]:.6f}; lead {100*(1-mean_of_rmse[2]/mean_of_rmse[0]):.4f}%')
    print(f'root of mean over sets of per-set MSE (replicator primary): MoGe {rms_of_mse[0]:.6f}, Uni {rms_of_mse[1]:.6f}, average {rms_of_mse[2]:.6f}; lead {100*(1-rms_of_mse[2]/rms_of_mse[0]):.4f}%')
    for s, (a, b, m) in ms.items():
        print(f'  {s:10s} RMSE MoGe {np.sqrt(a):.4f} Uni {np.sqrt(b):.4f} avg {np.sqrt(m):.4f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
