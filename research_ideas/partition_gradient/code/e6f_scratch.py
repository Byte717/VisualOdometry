"""E6f (SPEC_E6.md): small dense net and frozen-seed + trainable low-rank net, trained from the start,
at the stored-value budget of E6a's uniform rho = 0.1."""
import itertools
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C

TUNE, FINAL = [100, 101, 102], list(range(10))
RHO = 0.1


def dims(D):
    return [D['d_in']] + [64] * 5 + [D['n_out']]


def budget_ranks(D):
    d = dims(D)
    ranks, budget = [], 0
    for a, b in zip(d[:-1], d[1:]):  # layer maps a -> b, weight is b x a
        r = max(1, round(RHO * min(a, b)))
        ranks.append(r)
        budget += min(r * (a + b), a * b)
    return ranks, budget


class LoRANet(nn.Module):
    def __init__(self, D, ranks, seed):
        super().__init__()
        base = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed)  # W_0 exactly as the dense net's start
        g = torch.Generator().manual_seed(seed + 777)
        self.W0, self.U, self.V, self.Wfull, self.b = [], nn.ParameterList(), nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
        self.kind = []
        for L, r in zip(base.layers, ranks):
            out, inp = L.weight.shape
            self.b.append(nn.Parameter(L.bias.detach().clone()))
            if r * (out + inp) < out * inp:
                self.W0.append(L.weight.detach().clone())
                self.U.append(nn.Parameter(torch.randn(out, r, generator=g) / math.sqrt(r)))
                self.V.append(nn.Parameter(torch.zeros(r, inp)))
                self.kind.append(('lr', len(self.U) - 1))
            else:
                self.W0.append(None)
                self.Wfull.append(nn.Parameter(L.weight.detach().clone()))
                self.kind.append(('full', len(self.Wfull) - 1))

    def weight(self, i):
        k, j = self.kind[i]
        return self.W0[i] + self.U[j] @ self.V[j] if k == 'lr' else self.Wfull[j]

    def forward(self, x):
        n = len(self.kind)
        for i in range(n):
            x = F.linear(x, self.weight(i), self.b[i])
            if i < n - 1:
                x = F.relu(x)
        return x.squeeze(-1) if x.shape[-1] == 1 else x

    def stored(self):
        return sum(p.numel() for p in list(self.U) + list(self.V) + list(self.Wfull))


def small_width(D, budget):
    w = 1
    while True:
        d = [D['d_in']] + [w + 1] * 5 + [D['n_out']]
        if sum(a * b for a, b in zip(d[:-1], d[1:])) > budget:
            return w
        w += 1


def make(arm, D, seed):
    ranks, budget = budget_ranks(D)
    if arm == 'small-dense':
        return C.MLP(D['d_in'], [small_width(D, budget)] * 5, D['n_out'], seed=seed)
    return LoRANet(D, ranks, seed)


def stored_values(arm, m):
    if arm == 'small-dense':
        return sum(L.weight.numel() for L in m.layers)
    return m.stored()


def run(arm, D, lr, steps, seed):
    m = make(arm, D, seed)
    C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], C.Batches(len(D['Xtr']), 64, seed), steps, lr)
    return m


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    rec = C.Recorder('e6f_scratch', [__file__, C.__file__])
    for task in ['digits10', 'planted', 'global']:
        for arm in ['small-dense', 'lora-scratch']:
            best, bv = None, -1
            for lr, steps in itertools.product([0.01, 0.03, 0.1], [2000, 4000]):
                vals = []
                for s in TUNE:
                    D = C.TASKS[task](s)
                    vals.append(C.evaluate(run(arm, D, lr, steps, s), D['Xva'], D['yva'], D['n_out'])[0])
                rec.write(kind='tune', task=task, arm=arm, lr=lr, steps=steps, val=float(np.mean(vals)))
                if np.mean(vals) > bv:
                    best, bv = (lr, steps), float(np.mean(vals))
            for s in FINAL:
                D = C.TASKS[task](s)
                m = run(arm, D, best[0], best[1], s)
                rec.write(kind='final', task=task, arm=arm, seed=s, lr=best[0], steps=best[1],
                          val=C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0],
                          test=C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0],
                          stored=stored_values(arm, m), budget=budget_ranks(D)[1])
            print(task, arm, best, round(bv, 4), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
