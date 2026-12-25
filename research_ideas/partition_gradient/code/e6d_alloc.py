"""E6d (SPEC_E6.md): allocate the rank budget of seed + low-rank Delta W across layers.

Arms: uniform, grad (proportional to recorded gradient energy per rank cost), inverse, greedy (spectrum
of Delta W), kfac-greedy (spectrum of S_g^1/2 Delta W S_h^1/2). Same nets as E6a/E6c (deterministic).
"""
import numpy as np
import torch

import common as C
from e6c_kfac import picked_recipes, sqrt_pair

FINAL = list(range(10))
RHOS = [0.05, 0.1]
ARMS = ['uniform', 'grad', 'inverse', 'greedy', 'kfac-greedy']


def train_record(D, widths, lr, steps, seed, rec_frac=0.3):
    m = C.MLP(D['d_in'], widths, D['n_out'], seed=seed)
    W0 = [L.weight.detach().clone() for L in m.layers]
    Sh = [torch.zeros(L.in_features, L.in_features, dtype=torch.float64) for L in m.layers]
    Sg = [torch.zeros(L.out_features, L.out_features, dtype=torch.float64) for L in m.layers]
    cnt = [0] * len(m.layers)
    G = [0.0] * len(m.layers)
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
                d = d.reshape(d.shape[0], -1) * d.shape[0]
                Sg[i] += d.T @ d
                cnt[i] += d.shape[0]
        hs += [L.register_forward_hook(fwd), L.register_full_backward_hook(bwd)]
    start = int((1 - rec_frac) * steps)

    def hook(s, mm):
        for i, L in enumerate(mm.layers):
            G[i] += float(L.weight.grad.pow(2).sum())
        on['v'] = (s + 1) >= start

    C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], C.Batches(len(D['Xtr']), 64, seed), steps, lr, hook=hook)
    for h in hs:
        h.remove()
    return m, W0, [s / c for s, c in zip(Sh, cnt)], [s / c for s, c in zip(Sg, cnt)], G


def proportional(targets, costs, caps, budget):
    """Integer ranks >= 1 near real-valued targets, sum r*cost <= budget (greedy on the largest deficit)."""
    r = [1] * len(costs)
    used = sum(costs)
    while True:
        best, gap = None, 0.0
        for l in range(len(costs)):
            if r[l] < caps[l] and used + costs[l] <= budget and targets[l] - r[l] > gap:
                best, gap = l, targets[l] - r[l]
        if best is None:
            return r
        r[best] += 1
        used += costs[best]


def greedy(spectra, costs, caps, budget):
    """Take components (layer, k) in order of sigma^2 / cost; at least rank 1 per layer."""
    r = [1] * len(costs)
    used = sum(costs)
    cand = sorted(((float(s[k]) ** 2 / costs[l], l, k) for l, s in enumerate(spectra) for k in range(1, caps[l])),
                  reverse=True)
    for _, l, k in cand:
        if k == r[l] and used + costs[l] <= budget:  # components are taken in order within a layer
            r[l] += 1
            used += costs[l]
    return r


def trunc(M, r):
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    return (U[:, :r] * S[:r]) @ Vh[:r]


@torch.no_grad()
def evaluate_ranks(m, W0, ranks, D, metric=None):
    saved = [L.weight.detach().clone() for L in m.layers]
    for i, (L, w0, r) in enumerate(zip(m.layers, W0, ranks)):
        dW = (L.weight.detach() - w0).double()
        if metric is None:
            Wn = w0.double() + trunc(dW, r)
        else:
            (A, Ai), (B, Bi) = metric[i]
            Wn = w0.double() + Bi @ trunc(B @ dW @ A, r) @ Ai
        L.weight.copy_(Wn.float())
    va = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0]
    te = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0]
    for L, w in zip(m.layers, saved):
        L.weight.copy_(w)
    return va, te


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    rec = C.Recorder('e6d_alloc', [__file__, C.__file__, 'e6c_kfac.py'])
    recipes = picked_recipes()
    for task in ['digits10', 'planted', 'global']:
        lr, steps, _ = recipes[task]
        for s in FINAL:
            D = C.TASKS[task](s)
            m, W0, Sh, Sg, G = train_record(D, [64] * 5, lr, steps, s)
            shapes = [tuple(L.weight.shape) for L in m.layers]
            costs = [a + b for a, b in shapes]
            caps = [min(a, b) for a, b in shapes]
            dWs = [(L.weight.detach() - w0).double() for L, w0 in zip(m.layers, W0)]
            metric = [(sqrt_pair(sh), sqrt_pair(sg)) for sh, sg in zip(Sh, Sg)]
            spec_plain = [torch.linalg.svdvals(d) for d in dWs]
            spec_kfac = [torch.linalg.svdvals(B @ d @ A) for d, ((A, _), (B, _)) in zip(dWs, metric)]
            for rho in RHOS:
                uni = [max(1, round(rho * c)) for c in caps]
                budget = sum(r * c for r, c in zip(uni, costs))
                tot_rank = budget  # budget in stored values
                for arm in ARMS:
                    if arm == 'uniform':
                        ranks = uni
                    elif arm in ('grad', 'inverse'):
                        w = np.array(G) if arm == 'grad' else 1.0 / np.array(G)
                        share = w / w.sum()  # share of the stored-value budget per layer
                        targets = [share[l] * tot_rank / costs[l] for l in range(len(costs))]
                        ranks = proportional(targets, costs, caps, budget)
                    elif arm == 'greedy':
                        ranks = greedy(spec_plain, costs, caps, budget)
                    else:
                        ranks = greedy(spec_kfac, costs, caps, budget)
                    va, te = evaluate_ranks(m, W0, ranks, D, metric=metric if arm == 'kfac-greedy' else None)
                    rec.write(task=task, seed=s, rho=rho, arm=arm, ranks=ranks, stored=sum(r * c for r, c in zip(ranks, costs)),
                              budget=budget, val=va, test=te, grad_energy=G)
            print(task, s, flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
