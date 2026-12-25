"""E8c review round 2, exploratory (mine): does c(W0) need W0's exact arrangement?

The RESULT's closing paragraph cites the round-1 reviewer's probe: permuted or sign-flipped copies of W0 give about 0
on digits10. Independent check with my own code (rerun_indep.train, trace form): HE12 metric (traj30, delta 0.01),
hidden layers 1-4, decay 3e-2, non-collapsed nets. References: W0; W0 with rows permuted, columns permuted, both;
rows sign-flipped, columns sign-flipped (random permutation / signs from numpy seed 7000 + seed, one per layer).
Per net the mean over layers; then the mean and range over nets.

Run from this folder: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python probe_perm.py
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rerun_indep as R  # noqa: E402
import common as C  # noqa: E402


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    cfg = R.recipes()
    coll = {}
    for name in ('e8c_nets_a', 'e8c_nets_b'):
        for r in R.rd(name):
            if r['kind'] == 'net':
                coll[(r['task'], r['decay_id'], r['seed'])] = r['collapsed']
    kinds = ['W0', 'rows_perm', 'cols_perm', 'both_perm', 'rows_sign', 'cols_sign']
    for t in ('digits10', 'planted'):
        d = 'wd0.03'
        eta, T, lam, _ = cfg[(t, d)]
        res = {k: [] for k in kinds}
        for s in range(10):
            if coll[(t, d, s)]:
                continue
            D = C.TASKS[t](s)
            m, W0, Sh, Sg, mh, mg = R.train(D, eta, T, s, lam)
            rng = np.random.default_rng(7000 + s)
            per = {k: [] for k in kinds}
            for l in R.HID:
                W = m.layers[l].weight.detach().double()
                V = W0[l].double()
                pr = torch.as_tensor(rng.permutation(V.shape[0]))
                pc = torch.as_tensor(rng.permutation(V.shape[1]))
                sr = torch.as_tensor(rng.choice([-1.0, 1.0], V.shape[0]), dtype=torch.float64)
                sc = torch.as_tensor(rng.choice([-1.0, 1.0], V.shape[1]), dtype=torch.float64)
                refs = {'W0': V, 'rows_perm': V[pr], 'cols_perm': V[:, pc], 'both_perm': V[pr][:, pc],
                        'rows_sign': sr[:, None] * V, 'cols_sign': V * sc[None, :]}
                for k, Vk in refs.items():
                    per[k].append(R.ratio(*R.kfac_trace2(W, Vk, Sh[l], Sg[l], 0.01)))
            for k in kinds:
                res[k].append(float(np.mean(per[k])))
        print(f'{t} {d} ({len(res["W0"])} non-collapsed nets): mean over nets [min, max] of the layers 1-4 mean')
        for k in kinds:
            v = res[k]
            print(f'  {k:10s} {np.mean(v):+.3f} [{min(v):+.3f}, {max(v):+.3f}]')
    print('EXIT 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
