"""verify_E34_r1: independent re-implementation of lca_tr, lca_va, gn, gsnr-free part of train_scored on a short
run (tuning seed 100, 100 steps, val only), compared with the builder's train_scored. No test reads, no records."""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'code'))
import common as C  # noqa: E402
import e3_importance as E3  # noqa: E402  (builder's code, read-only use)


def mine(net, lr, steps, seed):
    D = E3.load_data(net, seed)
    m = E3.build(net, D, seed)
    Ws = [L.weight for L in E3.weight_layers(m)]
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9)
    bt = C.Batches(len(D['Xtr']), 64, seed)
    nL = len(Ws)
    lca_tr, gn, lca_va = np.zeros(nL), np.zeros(nL), np.zeros(nL)
    snaps = [[w.detach().clone() for w in Ws]]
    params_at = [{k: v.detach().clone() for k, v in m.state_dict().items()}]
    for s in range(steps):
        b = next(bt)
        opt.zero_grad()
        C.loss_fn(m(D['Xtr'][b]), D['ytr'][b], D['n_out']).backward()
        g = [w.grad.detach().clone() for w in Ws]
        before = [w.detach().clone() for w in Ws]
        opt.step()
        for l in range(nL):
            lca_tr[l] += float(((Ws[l].detach() - before[l]) * g[l]).double().sum())
            gn[l] += float(g[l].double().pow(2).sum())
        if (s + 1) % 10 == 0:
            params_at.append({k: v.detach().clone() for k, v in m.state_dict().items()})
    # val gradients at each window start, from a fresh model loaded with the saved parameters
    m2 = E3.build(net, D, seed)
    W2 = [L.weight for L in E3.weight_layers(m2)]
    for k in range(len(params_at) - 1):
        m2.load_state_dict(params_at[k])
        gv = torch.autograd.grad(C.loss_fn(m2(D['Xva']), D['yva'], D['n_out']), W2)
        names = [n for n, _ in m2.named_parameters() if n.endswith('weight')]
        for l in range(nL):
            dW = params_at[k + 1][names[l]] - params_at[k][names[l]]
            lca_va[l] += float((gv[l] * dW).double().sum())
    return lca_tr, gn / steps, lca_va


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    for net, lr in (('mlp_planted', 0.03), ('cnn_digits10', 0.01)):
        a_tr, a_gn, a_va = mine(net, lr, 100, 100)
        D = E3.load_data(net, 100)
        m = E3.build(net, D, 100)
        sc, _ = E3.train_scored(m, D, lr, 100, 100)
        for name, a, b in (('lca_tr', a_tr, sc['lca_tr']), ('gn', a_gn, sc['gn']), ('lca_va', a_va, sc['lca_va'])):
            b = np.asarray(b)
            print(net, name, 'mine', np.round(a, 6).tolist(), 'builder', np.round(b, 6).tolist(),
                  'max rel diff', float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12))))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
