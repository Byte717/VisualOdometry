"""Reviewer E7b round 1: independent re-implementation of the E7b arms (SPEC_E7.md, section E7b).

Only the frozen test bed (code/common.py: tasks, MLP, Batches, sgd_steps, evaluate) and the shared base-net
trainer e6c_kfac.train_record (the SPEC names it) are reused. Allocators, factor construction, quantisation,
byte counts, sparse / sign arms, recovery tuning, small-dense, small-dense-q8 and lora-scratch are written
here from the SPEC text, without importing code/e7b_*.py.

Usage (from verify/E7b_r1):
  rerun.py posthoc SEEDS     final seeds: every post-hoc arm at every beta (val, test) + recovery tuning at
                             the builder's recorded (arm, lr) picks, R = 250 and 1000 -> rerun_posthoc.jsonl
  rerun.py tune SEEDS        tuning seeds: post-hoc val at every beta + the +ft grid at beta 0.05
                             (6 arms x 3 lr; val at R = 250 and 1000 in one run, plus one separate 250-step
                             run per (arm) at lr 0.003) -> rerun_tune.jsonl
  rerun.py small SEEDS       small-dense at beta 0.05 at the builder's picked recipe, separate runs of
                             st, st + 250 and st + 1000 steps (not nested); small-dense-q8 and lora-scratch at
                             beta 0.05 -> rerun_small.jsonl
  rerun.py smalltune         one small-dense tuning cell per task (beta 0.05, picked lr, seeds 100-102, steps
                             2000/4000/8000 as separate runs) -> rerun_small.jsonl
  rerun.py unbalanced        D1 check: post-hoc q8 / q4 with the SPEC's literal (unbalanced) factor split, and
                             +ft with the unbalanced split at lr 0.003 and 0.01 (digits10 seed 100, beta 0.05)
SEEDS = comma-separated list, e.g. 0,1,2.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402
from e6c_kfac import train_record, picked_recipes  # noqa: E402

TASKS = ['digits10', 'planted', 'global']
BETAS = [1 / 32, 0.05, 0.1, 0.2]
BNAME = {1 / 32: '1/32', 0.05: '0.05', 0.1: '0.1', 0.2: '0.2'}
SEED_B = 8


class Out:
    def __init__(self, name):
        self.f = open(os.path.join(HERE, name), 'a', buffering=1)

    def write(self, **row):
        row['t'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        self.f.write(json.dumps(row) + '\n')
        self.f.flush()


# ------------------------------------------------------------------ bytes (SPEC text)

def comp_bytes(m, n, prec):
    if prec == 'fp32':
        return 4 * (m + n)
    if prec == 'int8':
        return (m + n) + 8
    return math.ceil(m / 2) + math.ceil(n / 2) + 8  # int4, builder's D4 (0.5 byte more for odd m)


def sparse_b(m, n, k):
    if k == 0:
        return 0
    return 4 * k + min(math.ceil(m * n / 8), math.ceil(k * math.ceil(math.log2(m * n)) / 8))


def sign_b(m, n):
    return math.ceil(m * n / 8) + 4


def budget(shapes, beta):
    return int(math.floor(beta * 4 * sum(m * n for m, n in shapes) + 1e-9))


# ------------------------------------------------------------------ metric and factors

def msqrt(S):
    S = S + 0.01 * S.diagonal().mean() * torch.eye(S.shape[0], dtype=S.dtype)
    e, V = torch.linalg.eigh(S)
    e = e.clamp_min(1e-12)
    return V @ torch.diag(e.sqrt()) @ V.T, V @ torch.diag(1 / e.sqrt()) @ V.T


def decomp(X, A, Ai, B, Bi, metric):
    """Returns sigma (descending) and a function r -> (U m x r, V r x n) with U V = back-mapped rank-r part."""
    useA, useB = metric in ('act', 'kfac'), metric in ('grad', 'kfac')
    M = X
    if useB:
        M = B @ M
    if useA:
        M = M @ A
    P, S, Qh = torch.linalg.svd(M, full_matrices=False)

    def fac(r, balance=True):
        U = P[:, :r] * S[:r].sqrt()
        V = S[:r].sqrt()[:, None] * Qh[:r]
        if useB:
            U = Bi @ U
        if useA:
            V = V @ Ai
        if balance and r > 0:
            for k in range(r):
                nu, nv = float(U[:, k].norm()), float(V[k].norm())
                if nu > 0 and nv > 0:
                    c = math.sqrt(nv / nu)
                    U[:, k] = U[:, k] * c
                    V[k] = V[k] / c
        return U, V
    return S, fac


def quant(v, bits):
    qmax = 127 if bits == 8 else 7
    a = float(v.abs().max())
    if a == 0:
        return v.clone()
    s = a / qmax
    return torch.clamp(torch.round(v / s), -qmax, qmax) * s


def quant_pair(U, V, bits):
    U, V = U.clone(), V.clone()
    for k in range(U.shape[1]):
        U[:, k] = quant(U[:, k], bits)
        V[k] = quant(V[k], bits)
    return U, V


def my_greedy(sig, costs, caps, bud):
    """Iterative form: repeatedly take the best next component (sigma^2 / cost) among those that fit."""
    L = len(costs)
    r = [1] * L if sum(costs) <= bud else [0] * L
    used = sum(c * x for c, x in zip(costs, r))
    while True:
        best = None
        for l in range(L):
            if r[l] < caps[l] and used + costs[l] <= bud:
                v = float(sig[l][r[l]]) ** 2 / costs[l]
                if best is None or v > best[0]:
                    best = (v, l)
        if best is None:
            return r, used
        r[best[1]] += 1
        used += costs[best[1]]


def my_loss_greedy(loss, costs, caps, bud):
    L = len(costs)
    r = [1] * L if sum(costs) <= bud else [0] * L
    used = sum(c * x for c, x in zip(costs, r))
    cur = loss(r)
    while True:
        best = None
        for l in range(L):
            if r[l] < caps[l] and used + costs[l] <= bud:
                rr = list(r)
                rr[l] += 1
                lo = loss(rr)
                g = (cur - lo) / costs[l]
                if best is None or g > best[0]:
                    best = (g, l, lo)
        if best is None:
            return r, used
        r[best[1]] += 1
        used += costs[best[1]]
        cur = best[2]


# ------------------------------------------------------------------ base net

class Base:
    def __init__(self, task, seed):
        self.task, self.seed = task, seed
        self.D = C.TASKS[task](seed)
        lr, steps, _ = picked_recipes()[task]
        m, W0, Sh, Sg = train_record(self.D, [64] * 5, lr, steps, seed)
        self.m = m
        self.shapes = [tuple(L.weight.shape) for L in m.layers]
        self.W = [L.weight.detach().double() for L in m.layers]
        self.W0 = [w.double() for w in W0]
        self.dW = [a - b for a, b in zip(self.W, self.W0)]
        self.b = [L.bias.detach().double() for L in m.layers]
        self.Sh, self.Sg = Sh, Sg
        self.A = [msqrt(s) for s in Sh]
        self.B = [msqrt(s) for s in Sg]
        self.shell = C.MLP(self.D['d_in'], [64] * 5, self.D['n_out'], seed=0)
        self.Xc, self.yc = self.D['Xtr'][:1024], self.D['ytr'][:1024]

    def ev(self, Ws, bs=None, test=True):
        bs = self.b if bs is None else bs
        with torch.no_grad():
            for L, W, b in zip(self.shell.layers, Ws, bs):
                L.weight.copy_(W.float())
                L.bias.copy_(b.float())
        va = C.evaluate(self.shell, self.D['Xva'], self.D['yva'], self.D['n_out'])[0]
        te = C.evaluate(self.shell, self.D['Xte'], self.D['yte'], self.D['n_out'])[0] if test else None
        return va, te

    def calib(self, Ws):
        with torch.no_grad():
            for L, W, b in zip(self.shell.layers, Ws, self.b):
                L.weight.copy_(W.float())
                L.bias.copy_(b.float())
            return float(C.loss_fn(self.shell(self.Xc), self.yc, self.D['n_out']))


LR_ARMS = {'kfac-W': ('W', 'kfac', 'g', 'fp32'), 'kfac-W-lg': ('W', 'kfac', 'lg', 'fp32'),
           'seed+svd-dW': ('dW', 'svd', 'g', 'fp32'), 'seed+act-dW': ('dW', 'act', 'g', 'fp32'),
           'seed+grad-dW': ('dW', 'grad', 'g', 'fp32'), 'seed+kfac-dW': ('dW', 'kfac', 'g', 'fp32'),
           'seed+kfac-dW-lg': ('dW', 'kfac', 'lg', 'fp32'), 'seed+kfac-dW-q8': ('dW', 'kfac', 'g', 'int8'),
           'seed+kfac-dW-q4': ('dW', 'kfac', 'g', 'int4')}


def lowrank(net, arm, beta, balance=True):
    X, metric, alloc, prec = LR_ARMS[arm]
    bud = budget(net.shapes, beta)
    sb = SEED_B if X == 'dW' else 0
    costs = [comp_bytes(m, n, prec) for m, n in net.shapes]
    caps = [min(m, n) for m, n in net.shapes]
    mats = net.dW if X == 'dW' else net.W
    dec = [decomp(M, A[0], A[1], B[0], B[1], metric) for M, A, B in zip(mats, net.A, net.B)]
    bases = net.W0 if X == 'dW' else [torch.zeros_like(w) for w in net.W]
    if alloc == 'g':
        ranks, used = my_greedy([d[0] for d in dec], costs, caps, bud - sb)
    else:
        cache = {}

        def lw(l, r):
            if (l, r) not in cache:
                U, V = dec[l][1](r)
                cache[(l, r)] = bases[l] + U @ V
            return cache[(l, r)]
        ranks, used = my_loss_greedy(lambda rr: net.calib([lw(l, r) for l, r in enumerate(rr)]), costs, caps, bud - sb)
    Us, Vs = [], []
    for d, r in zip(dec, ranks):
        U, V = d[1](r, balance=balance)
        if prec != 'fp32' and r > 0:
            U, V = quant_pair(U, V, 8 if prec == 'int8' else 4)
        Us.append(U)
        Vs.append(V)
    Ws = [b + U @ V for b, U, V in zip(bases, Us, Vs)]
    return Ws, dict(ranks=ranks, bytes=sb + used, budget=bud), (bases, Us, Vs, prec)


def other(net, arm, beta):
    bud = budget(net.shapes, beta)
    signb = SEED_B + sum(sign_b(m, n) for m, n in net.shapes)
    if arm in ('seed+sign-dW', 'seed+sign+kfac-dW'):
        Sd = [d.abs().mean() * torch.sign(d) for d in net.dW]
        if arm == 'seed+sign-dW':
            return [w0 + s for w0, s in zip(net.W0, Sd)], dict(bytes=signb, budget=bud)
        res = [d - s for d, s in zip(net.dW, Sd)]
        dec = [decomp(M, A[0], A[1], B[0], B[1], 'kfac') for M, A, B in zip(res, net.A, net.B)]
        costs = [comp_bytes(m, n, 'fp32') for m, n in net.shapes]
        ranks, used = my_greedy([d[0] for d in dec], costs, [min(s) for s in net.shapes], bud - signb)
        Ws = []
        for w0, s, d, r in zip(net.W0, Sd, dec, ranks):
            U, V = d[1](r)
            Ws.append(w0 + s + U @ V)
        return Ws, dict(bytes=signb + used, budget=bud, ranks=ranks)
    if arm == 'seed+sparse-dW':
        sc = [d.abs() for d in net.dW]
    else:
        sc = [d.pow(2) * s_g.diagonal()[:, None] * s_h.diagonal()[None, :] for d, s_h, s_g in zip(net.dW, net.Sh, net.Sg)]
    flat = torch.cat([s.reshape(-1) for s in sc]).numpy()
    lay = np.concatenate([np.full(s.numel(), l) for l, s in enumerate(sc)])
    order = np.argsort(-flat, kind='stable')
    ks = [0] * len(sc)
    cur = 0
    K = 0
    avail = bud - SEED_B
    for idx in order:  # add entries in score order while the total stays within the budget
        l = lay[idx]
        m, n = net.shapes[l]
        new = cur - sparse_b(m, n, ks[l]) + sparse_b(m, n, ks[l] + 1)
        if new > avail:
            break
        ks[l] += 1
        cur = new
        K += 1
    keep = np.zeros(len(flat), bool)
    keep[order[:K]] = True
    Ws, off = [], 0
    for w0, d in zip(net.W0, net.dW):
        mk = torch.as_tensor(keep[off:off + d.numel()].reshape(d.shape))
        off += d.numel()
        Ws.append(w0 + torch.where(mk, d, torch.zeros_like(d)))
    return Ws, dict(bytes=SEED_B + cur, budget=bud, ks=ks)


# ------------------------------------------------------------------ recovery tuning

class FT(nn.Module):
    def __init__(self, bases, Us, Vs, bs, prec):
        super().__init__()
        self.bases = [b.double().clone() for b in bases]
        self.ps = nn.ParameterList()
        self.where = []
        for U, V in zip(Us, Vs):
            if U.shape[1] == 0:
                self.where.append(None)
            else:
                self.ps.append(nn.Parameter(U.double().clone()))
                self.ps.append(nn.Parameter(V.double().clone()))
                self.where.append(len(self.ps) - 2)
        self.bs = nn.ParameterList(nn.Parameter(b.double().clone()) for b in bs)
        self.bits = {'fp32': None, 'int8': 8, 'int4': 4}[prec]

    def w(self, i, q=False):
        j = self.where[i]
        if j is None:
            return self.bases[i]
        U, V = self.ps[j], self.ps[j + 1]
        if q and self.bits:
            U, V = quant_pair(U.detach(), V.detach(), self.bits)
        return self.bases[i] + U @ V

    def forward(self, x):
        h = x.double()
        for i in range(len(self.bases)):
            h = F.linear(h, self.w(i), self.bs[i])
            if i < len(self.bases) - 1:
                h = F.relu(h)
        h = h.float()
        return h.squeeze(-1) if h.shape[-1] == 1 else h


def ft_run(net, parts, lr, steps, evals, test_at=()):
    bases, Us, Vs, prec = parts
    model = FT(bases, Us, Vs, net.b, prec)
    res = {}

    def do(st):
        with torch.no_grad():
            Ws = [model.w(i, q=True).detach() for i in range(len(bases))]
            bs = [b.detach() for b in model.bs]
        res[st] = net.ev(Ws, bs, test=st in test_at)
    if 0 in evals:
        do(0)
    w0 = [model.w(i, q=True).detach().clone() for i in range(len(bases))]
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    bt = C.Batches(len(net.D['Xtr']), 64, 2000 + net.seed)
    X, y, n_out = net.D['Xtr'], net.D['ytr'], net.D['n_out']
    for s in range(steps):
        b = next(bt)
        opt.zero_grad(set_to_none=True)
        C.loss_fn(model(X[b]), y[b], n_out).backward()
        opt.step()
        if (s + 1) in evals:
            do(s + 1)
    finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
    return res, finite, w0


# ------------------------------------------------------------------ parts

def load_picks():
    with open(os.path.join(ROOT, 'results', 'e7b_posthoc_final.jsonl')) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return {(r['task'], r['beta'], r['R']): (r['arm'], r['lr']) for r in rows if r.get('kind') == 'ft_pick'}


def part_posthoc(seeds, out):
    picks = load_picks()
    for task in TASKS:
        for s in seeds:
            t0 = time.time()
            net = Base(task, s)
            va, te = C.evaluate(net.m, net.D['Xva'], net.D['yva'], net.D['n_out'])[0], C.evaluate(net.m, net.D['Xte'], net.D['yte'], net.D['n_out'])[0]
            out.write(kind='full', task=task, seed=s, val=va, test=te)
            parts_keep = {}
            for beta in BETAS:
                for arm in list(LR_ARMS) + ['seed+sign-dW', 'seed+sign+kfac-dW', 'seed+sparse-dW', 'seed+obs-dW']:
                    if arm == 'seed+sign+kfac-dW' and beta < 0.05:
                        continue
                    if arm in LR_ARMS:
                        Ws, info, parts = lowrank(net, arm, beta)
                        parts_keep[(arm, beta)] = parts
                    else:
                        Ws, info = other(net, arm, beta)
                    va, te = net.ev(Ws)
                    out.write(kind='posthoc', task=task, seed=s, beta=beta, arm=arm, val=va, test=te, **info)
            for beta in BETAS:
                for R in (250, 1000):
                    arm, lr = picks[(task, beta, R)]
                    parts = parts_keep[(arm, beta)]
                    res, finite, w0 = ft_run(net, parts, lr, R, {0, R}, test_at={R})
                    out.write(kind='ft_final', task=task, seed=s, beta=beta, R=R, arm=arm, lr=lr, val0=res[0][0],
                              val=res[R][0], test=res[R][1], finite=finite)
            print(task, s, 'done', round(time.time() - t0, 1), flush=True)


def part_tune(seeds, out):
    FT_ARMS = ['kfac-W', 'kfac-W-lg', 'seed+kfac-dW', 'seed+kfac-dW-lg', 'seed+kfac-dW-q8', 'seed+kfac-dW-q4']
    for task in TASKS:
        for s in seeds:
            t0 = time.time()
            net = Base(task, s)
            keep = {}
            for beta in BETAS:
                for arm in list(LR_ARMS) + ['seed+sign-dW', 'seed+sign+kfac-dW', 'seed+sparse-dW', 'seed+obs-dW']:
                    if arm == 'seed+sign+kfac-dW' and beta < 0.05:
                        continue
                    if arm in LR_ARMS:
                        Ws, info, parts = lowrank(net, arm, beta)
                        keep[(arm, beta)] = parts
                    else:
                        Ws, info = other(net, arm, beta)
                    va, _ = net.ev(Ws, test=False)
                    out.write(kind='posthoc', task=task, seed=s, beta=beta, arm=arm, val=va, **info)
            for arm in FT_ARMS:
                for lr in (0.001, 0.003, 0.01):
                    res, finite, w0 = ft_run(net, keep[(arm, 0.05)], lr, 1000, {0, 250, 1000})
                    out.write(kind='ft_tune', task=task, seed=s, beta=0.05, arm=arm, lr=lr, val0=res[0][0],
                              val_by_R={'250': res[250][0], '1000': res[1000][0]}, finite=finite)
                res, finite, _ = ft_run(net, keep[(arm, 0.05)], 0.003, 250, {250})
                out.write(kind='ft_sep250', task=task, seed=s, beta=0.05, arm=arm, lr=0.003, val=res[250][0])
            print(task, s, 'tune done', round(time.time() - t0, 1), flush=True)


def train_eval(model, D, lr, seed, steps, quant8=False):
    C.sgd_steps(model, D['Xtr'], D['ytr'], D['n_out'], C.Batches(len(D['Xtr']), 64, seed), steps, lr)
    fin = all(bool(torch.isfinite(p).all()) for p in model.parameters())
    if quant8:
        with torch.no_grad():
            for L in model.layers:
                W = L.weight.detach().clone()
                for i in range(W.shape[0]):
                    W[i] = quant(W[i], 8)
                L.weight.copy_(W)
    va = C.evaluate(model, D['Xva'], D['yva'], D['n_out'])[0]
    te = C.evaluate(model, D['Xte'], D['yte'], D['n_out'])[0]
    return va, te, fin


def sd_width(d_in, n_out, bud, q8):
    best = 0
    for w in range(1, 300):
        d = [d_in] + [w] * 5 + [n_out]
        sh = [(b, a) for a, b in zip(d[:-1], d[1:])]
        v = sum(m * n for m, n in sh)
        by = v + 4 * sum(m for m, _ in sh) if q8 else 4 * v
        if by <= bud:
            best = w
    return best


class Lora(nn.Module):
    def __init__(self, D, r, seed):
        super().__init__()
        base = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed)
        g = torch.Generator().manual_seed(seed + 777)  # builder's choice of V seed (needed for a bit-exact rerun)
        self.items = []
        self.P = nn.ParameterList()
        for L in base.layers:
            m, n = L.weight.shape
            rl = min(r, m, n)
            b = nn.Parameter(L.bias.detach().clone())
            self.P.append(b)
            if rl * (m + n) < m * n:
                U = nn.Parameter(torch.zeros(m, rl))
                bd = math.sqrt(6.0 / n)
                V = nn.Parameter(torch.empty(rl, n).uniform_(-bd, bd, generator=g))
                self.P.append(U)
                self.P.append(V)
                self.items.append(('lr', L.weight.detach().clone(), U, V, b))
            else:
                Wf = nn.Parameter(L.weight.detach().clone())
                self.P.append(Wf)
                self.items.append(('full', None, Wf, None, b))

    def forward(self, x):
        n = len(self.items)
        for i, (k, W0, U, V, b) in enumerate(self.items):
            W = W0 + U @ V if k == 'lr' else U
            x = F.linear(x, W, b)
            if i < n - 1:
                x = F.relu(x)
        return x.squeeze(-1) if x.shape[-1] == 1 else x


def load_sd_picks():
    rows = []
    for name in ('e7b_small', 'e7b_lora'):
        with open(os.path.join(ROOT, 'results', name + '.jsonl')) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    return {(r['task'], r['beta'], r['arm']): r for r in rows if r.get('kind') == 'pick'}


def part_small(seeds, out):
    pk = load_sd_picks()
    beta = 0.05
    for task in TASKS:
        D0 = C.TASKS[task](0)
        d_in, n_out = D0['d_in'], D0['n_out']
        full_shapes = [(64, d_in)] + [(64, 64)] * 4 + [(n_out, 64)]
        bud = budget(full_shapes, beta)
        for s in seeds:
            D = C.TASKS[task](s)
            p = pk[(task, beta, 'small-dense')]
            w = sd_width(d_in, n_out, bud, False)
            for extra in (0, 250, 1000):
                st = p['steps'] + extra
                va, te, fin = train_eval(C.MLP(d_in, [w] * 5, n_out, seed=s), D, p['lr'], s, st)
                out.write(kind='small-dense', task=task, seed=s, beta=beta, width=w, lr=p['lr'], steps=st, R=extra,
                          val=va, test=te, finite=fin)
            p = pk[(task, beta, 'small-dense-q8')]
            w = sd_width(d_in, n_out, bud, True)
            va, te, fin = train_eval(C.MLP(d_in, [w] * 5, n_out, seed=s), D, p['lr'], s, p['steps'], quant8=True)
            out.write(kind='small-dense-q8', task=task, seed=s, beta=beta, width=w, lr=p['lr'], steps=p['steps'],
                      val=va, test=te, finite=fin)
            p = pk[(task, beta, 'lora-scratch')]
            m = Lora(D, p['rank'], s)
            C.sgd_steps(m, D['Xtr'], D['ytr'], n_out, C.Batches(len(D['Xtr']), 64, s), p['steps'], p['lr'])
            va = C.evaluate(m, D['Xva'], D['yva'], n_out)[0]
            te = C.evaluate(m, D['Xte'], D['yte'], n_out)[0]
            out.write(kind='lora-scratch', task=task, seed=s, beta=beta, rank=p['rank'], lr=p['lr'], steps=p['steps'],
                      val=va, test=te)
            print(task, s, 'small done', flush=True)


def part_smalltune(out):
    pk = load_sd_picks()
    beta = 0.05
    for task in TASKS:
        D0 = C.TASKS[task](0)
        d_in, n_out = D0['d_in'], D0['n_out']
        bud = budget([(64, d_in)] + [(64, 64)] * 4 + [(n_out, 64)], beta)
        p = pk[(task, beta, 'small-dense')]
        w = sd_width(d_in, n_out, bud, False)
        for s in (100, 101, 102):
            D = C.TASKS[task](s)
            for st in (2000, 4000, 8000):
                va, _, fin = train_eval(C.MLP(d_in, [w] * 5, n_out, seed=s), D, p['lr'], s, st)
                out.write(kind='sd_tune', task=task, seed=s, beta=beta, width=w, lr=p['lr'], steps=st, val=va, finite=fin)
        print(task, 'smalltune done', flush=True)


def part_unbalanced(out):
    net = Base('digits10', 100)
    for arm in ('seed+kfac-dW-q8', 'seed+kfac-dW-q4', 'seed+kfac-dW'):
        for beta in BETAS:
            Wb, ib, pb = lowrank(net, arm, beta, balance=True)
            Wu, iu, pu = lowrank(net, arm, beta, balance=False)
            dmax = max(float((a - b).abs().max()) for a, b in zip(Wb, Wu))
            vb, _ = net.ev(Wb, test=False)
            vu, _ = net.ev(Wu, test=False)
            nu = [float(U.norm(dim=0).max()) if U.shape[1] else 0 for U in pu[1]]
            nv = [float(V.norm(dim=1).max()) if V.shape[0] else 0 for V in pu[2]]
            out.write(kind='unbalanced_posthoc', task='digits10', seed=100, arm=arm, beta=beta, val_balanced=vb,
                      val_unbalanced=vu, max_weight_diff=dmax, max_u_norm_unbal=max(nu), max_v_norm_unbal=max(nv))
    Wu, iu, pu = lowrank(net, 'seed+kfac-dW-q8', 0.05, balance=False)
    for lr in (0.001, 0.003, 0.01):
        res, finite, _ = ft_run(net, pu, lr, 1000, {0, 250, 1000})
        out.write(kind='unbalanced_ft', task='digits10', seed=100, arm='seed+kfac-dW-q8', beta=0.05, lr=lr,
                  val={str(k): v[0] for k, v in res.items()}, finite=finite)
    print('unbalanced done', flush=True)


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    part = argv[1]
    seeds = [int(x) for x in argv[2].split(',')] if argc > 2 else []
    if part == 'posthoc':
        part_posthoc(seeds, Out('rerun_posthoc.jsonl'))
    elif part == 'tune':
        part_tune(seeds, Out('rerun_tune.jsonl'))
    elif part == 'small':
        part_small(seeds, Out('rerun_small.jsonl'))
    elif part == 'smalltune':
        part_smalltune(Out('rerun_small.jsonl'))
    elif part == 'unbalanced':
        part_unbalanced(Out('rerun_unbalanced.jsonl'))
    print('EXIT 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
