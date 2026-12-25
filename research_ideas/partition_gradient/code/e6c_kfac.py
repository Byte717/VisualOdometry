"""E6c (SPEC_E6.md): compress each layer in the metric of its recorded input and output-gradient moments.

Retrains E6a's nets with the recipes E6a picked (deterministic, so the `svd` arm must reproduce E6a's
`lr-W` numbers exactly: a built-in check), recording S_h and S_g over the last 30% of steps.
"""
import json
import os

import numpy as np
import torch

import common as C

FINAL = list(range(10))
RHOS = [0.05, 0.1, 0.2]
ARMS = ['svd', 'act', 'grad', 'kfac', 'seed+kfac-dW']


def picked_recipes():
    best = {}
    for r in C.read_jsonl('e6_lead_a'):
        if r.get('kind') != 'tune':
            continue
        if r['task'] not in best or r['val'] > best[r['task']][2]:
            best[r['task']] = (r['lr'], r['steps'], r['val'])
    return best


def train_record(D, widths, lr, steps, seed, rec_frac=0.3):
    m = C.MLP(D['d_in'], widths, D['n_out'], seed=seed)
    W0 = [L.weight.detach().clone() for L in m.layers]
    nL = len(m.layers)
    Sh = [torch.zeros(L.in_features, L.in_features, dtype=torch.float64) for L in m.layers]
    Sg = [torch.zeros(L.out_features, L.out_features, dtype=torch.float64) for L in m.layers]
    cnt = [0] * nL
    on = {'v': False}
    hs = []
    for i, L in enumerate(m.layers):
        def fwd(mod, inp, out, i=i):
            if on['v']:
                h = inp[0].detach().double()
                Sh[i] += h.T @ h

        def bwd(mod, gin, gout, i=i):
            if on['v']:
                d = gout[0].detach().double()
                d = d.reshape(d.shape[0], -1) * d.shape[0]  # per-example gradient of the mean loss
                Sg[i] += d.T @ d
                cnt[i] += d.shape[0]
        hs.append(L.register_forward_hook(fwd))
        hs.append(L.register_full_backward_hook(bwd))
    start = int((1 - rec_frac) * steps)

    def hook(s, mm):
        on['v'] = (s + 1) >= start

    C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], C.Batches(len(D['Xtr']), 64, seed), steps, lr, hook=hook)
    for h in hs:
        h.remove()
    Sh = [s / c for s, c in zip(Sh, cnt)]
    Sg = [s / c for s, c in zip(Sg, cnt)]
    return m, W0, Sh, Sg


def sqrt_pair(S, damp=0.01):
    S = S + damp * torch.diagonal(S).mean() * torch.eye(len(S), dtype=S.dtype)
    e, V = torch.linalg.eigh(S)
    e = e.clamp_min(1e-12)
    return (V * e.sqrt()) @ V.T, (V * e.rsqrt()) @ V.T


def trunc(M, r):
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    return (U[:, :r] * S[:r]) @ Vh[:r]


@torch.no_grad()
def compressed(m, W0, Sh, Sg, rho, arm, D):
    saved = [L.weight.detach().clone() for L in m.layers]
    for L, w0, sh, sg in zip(m.layers, W0, Sh, Sg):
        W = L.weight.detach().double()
        mm, nn_ = W.shape
        r = max(1, round(rho * min(mm, nn_)))
        A, Ai = sqrt_pair(sh)
        B, Bi = sqrt_pair(sg)
        if arm == 'svd':
            Wn = trunc(W, r)
        elif arm == 'act':
            Wn = trunc(W @ A, r) @ Ai
        elif arm == 'grad':
            Wn = Bi @ trunc(B @ W, r)
        elif arm == 'kfac':
            Wn = Bi @ trunc(B @ W @ A, r) @ Ai
        elif arm == 'seed+kfac-dW':
            Wn = w0.double() + Bi @ trunc(B @ (W - w0.double()) @ A, r) @ Ai
        L.weight.copy_(Wn.float())
    va = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0]
    te = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0]
    for L, w in zip(m.layers, saved):
        L.weight.copy_(w)
    return va, te


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    rec = C.Recorder('e6c_kfac', [__file__, C.__file__])
    recipes = picked_recipes()
    for task in ['digits10', 'planted', 'global']:
        lr, steps, _ = recipes[task]
        for s in FINAL:
            D = C.TASKS[task](s)
            m, W0, Sh, Sg = train_record(D, [64] * 5, lr, steps, s)
            te_full = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0]
            rec.write(kind='full', task=task, seed=s, lr=lr, steps=steps, test=te_full,
                      val=C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0])
            for rho in RHOS:
                for arm in ARMS:
                    va, te = compressed(m, W0, Sh, Sg, rho, arm, D)
                    rec.write(kind='compressed', task=task, seed=s, rho=rho, arm=arm, val=va, test=te)
            print(task, s, round(te_full, 4), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
