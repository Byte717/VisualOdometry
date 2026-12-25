"""Reviewer analysis (T3 round 1, no training): base rates behind the extrapolation numbers (RESULT 4.4).

For the builder's extrapolation test sets (seeds 0-9, K = 1..6, 5,000 each) this prints the share of examples
where pi^a(s) == pi^K(s) for a = 1..6. A net that always outputs pi^a(s) on a K-hop test set scores exactly
this share. It tests the RESULT's untested hypotheses: (a) the loop nets scored at T = 3 output pi^3(s)
(compare with the 'scored at T = 3' row: 36.14 / 0.00 / 99.98 / 1.56 / 48.53 / 29.03), and (b) plain nets
fall back to a trained hop count on unseen K (K = 5 about 45%).
Run (from this folder): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python extrap_cycles.py
"""
import numpy as np
import torch

import vrec
from vrec import T


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    share = np.zeros((6, 6))
    for s in range(10):
        P = T.pointer_task(n=6, K=1, seed=s, with_K=True, Kmax=8)
        for K in range(1, 7):
            X, y = P['make'](5000, torch.Generator().manual_seed(80_000 + 100 * s + K), K)
            pi = X[:, :36].view(-1, 6, 6).argmax(2)
            cur = X[:, 36:42].argmax(1)
            for a in range(1, 7):
                cur = pi[torch.arange(len(cur)), cur]
                share[K - 1, a - 1] += float((cur == y).float().mean()) / 10
    print('share (%) of test examples with pi^a(s) == pi^K(s), mean over seeds 0-9')
    print('       ' + ' '.join(f'a={a:<5d}' for a in range(1, 7)))
    for K in range(1, 7):
        print(f'K = {K}: ' + ' '.join(f'{100 * share[K - 1, a - 1]:6.2f}' for a in range(1, 7)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
