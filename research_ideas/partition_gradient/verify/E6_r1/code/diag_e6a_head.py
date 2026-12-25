"""Reviewer diagnostic (not a reproduction): how much of E6a's digits10 gap comes from the 10 x 64 output layer?

At rho 0.05 / 0.1 every arm keeps the 10-class output layer at rank 1 (round(0.1 * 10) = 1), which caps a
10-class head. Here the same nets (same recipe, seeds 0-9, deterministic) are compressed three ways:
  all    : every layer (= E6a; must reproduce E6a's numbers),
  head   : every layer except the output layer, which is kept in full in BOTH arms,
  onlyout: only the output layer compressed.
Stored fractions are reported for each scope. Test is read for diagnostics only (no selection here).
"""
import json
import os

import numpy as np
import torch

import common as C
from e6_lead import train_net, svd_trunc, prune_keep

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'diag_e6a_head.jsonl')


@torch.no_grad()
def comp(m, W0, rho, arm, D, scope):
    saved = [L.weight.detach().clone() for L in m.layers]
    stored = full = 0
    n = len(m.layers)
    for i, (L, w0) in enumerate(zip(m.layers, W0)):
        W = L.weight.detach()
        mm, nn_ = W.shape
        full += mm * nn_
        do = (scope == 'all') or (scope == 'head' and i < n - 1) or (scope == 'onlyout' and i == n - 1)
        if not do:
            stored += mm * nn_
            continue
        r = max(1, round(rho * min(mm, nn_)))
        k = min(r * (mm + nn_), mm * nn_)
        stored += k
        if arm == 'lr-W':
            L.weight.copy_(svd_trunc(W, r))
        elif arm == 'seed+lr-dW':
            L.weight.copy_(w0 + svd_trunc(W - w0, r))
        elif arm == 'prune-W':
            L.weight.copy_(prune_keep(W, k))
        elif arm == 'seed+prune-dW':
            L.weight.copy_(w0 + prune_keep(W - w0, k))
    te = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0]
    for L, w in zip(m.layers, saved):
        L.weight.copy_(w)
    return te, stored / full


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    lr, steps = 0.03, 4000  # E6a's val-picked digits10 recipe
    f = open(OUT, 'a', buffering=1)
    for s in range(10):
        D = C.TASKS['digits10'](s)
        m, W0, _ = train_net(D, [64] * 5, lr, steps, s)
        for rho in [0.05, 0.1, 0.2, 0.3]:
            for scope in ['all', 'head', 'onlyout']:
                for arm in ['lr-W', 'seed+lr-dW', 'prune-W', 'seed+prune-dW']:
                    te, fr = comp(m, W0, rho, arm, D, scope)
                    f.write(json.dumps(dict(task='digits10', seed=s, rho=rho, scope=scope, arm=arm, test=te, stored_frac=fr)) + '\n')
        print('seed', s, flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
