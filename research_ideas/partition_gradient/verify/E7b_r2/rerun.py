"""Review round 2 of E7b: independent reimplementation of the E7b arms for a stratified rerun.

Does not import code/e7b_*.py. From the repo it uses only common.py (the frozen test bed: tasks, MLP,
Batches, evaluate, loss_fn) and the SPEC-mandated e6c_kfac.train_record / sqrt_pair / picked_recipes.
Everything else (factors, balancing, quantisation, greedy and loss-greedy allocation, sparse and sign arms,
byte counts, recovery tuning, small-dense, small-dense-q8, lora-scratch) is written here from the SPEC.

Usage (from code/):  OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python ../verify/E7b_r2/rerun.py <part>
  final   final seeds 1 and 6, every task: base net, all post-hoc arms at all betas (val, test, bytes,
          ranks / ks), +ft at the recorded (arm, lr) pick for every beta and R in {250, 1000}
  small   final seeds 1 and 6: small-dense (picked steps, +250, +1000), small-dense-q8, lora-scratch at every
          beta, at the recorded picks
  tune    tuning seeds 100-102: post-hoc val of all arms at beta 0.05; ft_tune rows of the primary picked arm at
          beta 0.05 (3 lrs, val at R 250 and 1000); the e7b_r1_checks rows (int4 codes, q4ft, lr_edge);
          small-dense tuning grid of digits10 at beta 0.05
  extra   exploratory (val only, tuning seeds): small-dense digits10 beta 0.05 beyond the steps grid
Output: verify/E7b_r2/rerun_<part>.jsonl
"""
import hashlib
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
from e6c_kfac import picked_recipes, sqrt_pair, train_record  # noqa: E402

TASKS = ['digits10', 'planted', 'global']
BETAS = [1 / 32, 0.05, 0.1, 0.2]
LOWRANK = {'kfac-W': ('W', 'kfac', 'greedy', 'fp32'), 'kfac-W-lg': ('W', 'kfac', 'lg', 'fp32'),
           'seed+svd-dW': ('dW', 'svd', 'greedy', 'fp32'), 'seed+act-dW': ('dW', 'act', 'greedy', 'fp32'),
           'seed+grad-dW': ('dW', 'grad', 'greedy', 'fp32'), 'seed+kfac-dW': ('dW', 'kfac', 'greedy', 'fp32'),
           'seed+kfac-dW-lg': ('dW', 'kfac', 'lg', 'fp32'), 'seed+kfac-dW-q8': ('dW', 'kfac', 'greedy', 'int8'),
           'seed+kfac-dW-q4': ('dW', 'kfac', 'greedy', 'int4')}
OTHER = ['seed+sign-dW', 'seed+sign+kfac-dW', 'seed+sparse-dW', 'seed+obs-dW']
QMAX = {'int8': 127, 'int4': 7}
CODE = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:16]


class Writer:
    def __init__(self, path):
        self.f = open(path, 'a', buffering=1)

    def write(self, **row):
        row['code'] = CODE
        self.f.write(json.dumps(row) + '\n')
        self.f.flush()
        os.fsync(self.f.fileno())


# ----------------------------------------------------------------------------- bytes (SPEC section E7b)

def cbytes(m, n, prec):
    return {'fp32': 4 * (m + n), 'int8': (m + n) + 8, 'int4': (m + 1) // 2 + (n + 1) // 2 + 8}[prec]


def budget(shapes, beta):
    return int(math.floor(beta * 4 * sum(m * n for m, n in shapes) + 1e-9))


def sparse_b(m, n, k):
    if k == 0:
        return 0
    return 4 * k + min(-(-m * n // 8), -(-k * math.ceil(math.log2(m * n)) // 8))


def sign_b(shapes):
    return 8 + sum(-(-m * n // 8) + 4 for m, n in shapes)


# ----------------------------------------------------------------------------- quantisation

def quant(v, bits_name):
    """Symmetric per-vector: scale = max|v| / qmax, codes round(v / scale) clipped. Returns (deq, codes, scale)."""
    qmax = QMAX[bits_name]
    a = float(v.abs().max())
    if a == 0.0:
        return v.clone(), torch.zeros_like(v), 0.0
    s = a / qmax
    q = torch.clamp(torch.round(v / s), -qmax, qmax)
    return q * s, q, s


def quant_pair(U, V, bits_name):
    Uq, Vq = U.clone(), V.clone()
    for k in range(U.shape[1]):
        Uq[:, k] = quant(U[:, k], bits_name)[0]
        Vq[k, :] = quant(V[k, :], bits_name)[0]
    return Uq, Vq


# ----------------------------------------------------------------------------- base net and factors

class Base:
    def __init__(self, task, seed):
        self.task, self.seed = task, seed
        self.D = C.TASKS[task](seed)
        lr, steps, _ = picked_recipes()[task]
        self.lr, self.steps = lr, steps
        m, W0, Sh, Sg = train_record(self.D, [64] * 5, lr, steps, seed)
        self.m = m
        self.shapes = [tuple(L.weight.shape) for L in m.layers]
        self.W = [L.weight.detach().double().clone() for L in m.layers]
        self.W0 = [w.double().clone() for w in W0]
        self.dW = [a - b for a, b in zip(self.W, self.W0)]
        self.b = [L.bias.detach().double().clone() for L in m.layers]
        self.Sh, self.Sg = Sh, Sg
        self.A = [sqrt_pair(s) for s in Sh]  # (A, A^-1)
        self.B = [sqrt_pair(s) for s in Sg]  # (B, B^-1)
        self.shell = C.MLP(self.D['d_in'], [64] * 5, self.D['n_out'], seed=0)

    def ev(self, Ws, bs=None, test=False):
        bs = self.b if bs is None else bs
        with torch.no_grad():
            for L, W, b in zip(self.shell.layers, Ws, bs):
                L.weight.copy_(W.float())
                L.bias.copy_(b.float())
        va = C.evaluate(self.shell, self.D['Xva'], self.D['yva'], self.D['n_out'])[0]
        te = C.evaluate(self.shell, self.D['Xte'], self.D['yte'], self.D['n_out'])[0] if test else None
        return va, te

    def calib(self, Ws):
        X, y = self.D['Xtr'][:1024], self.D['ytr'][:1024]
        with torch.no_grad():
            h = X
            for i, (W, b) in enumerate(zip(Ws, self.b)):
                h = F.linear(h, W.float(), b.float())
                if i < len(Ws) - 1:
                    h = F.relu(h)
            out = h.squeeze(-1) if h.shape[-1] == 1 else h
            return float(C.loss_fn(out, y, self.D['n_out']))

    def decomp(self, mats, metric):
        """Per layer: (P, S, Qh, Binv or None, Ainv or None) of the whitened matrix."""
        out = []
        for l, X in enumerate(mats):
            useA, useB = metric in ('act', 'kfac'), metric in ('grad', 'kfac')
            M = X
            if useB:
                M = self.B[l][0] @ M
            if useA:
                M = M @ self.A[l][0]
            P, S, Qh = torch.linalg.svd(M, full_matrices=False)
            out.append((P, S, Qh, self.B[l][1] if useB else None, self.A[l][1] if useA else None))
        return out


def factors(dec, r):
    """u_k = B^-1 p_k sqrt(s_k), v_k = sqrt(s_k) q_k^T A^-1, then each pair rescaled to equal norms (D1)."""
    P, S, Qh, Bi, Ai = dec
    s = S[:r].sqrt()
    U = P[:, :r] * s
    V = s[:, None] * Qh[:r]
    if Bi is not None:
        U = Bi @ U
    if Ai is not None:
        V = V @ Ai
    if r > 0:
        nu, nv = U.norm(dim=0), V.norm(dim=1)
        c = torch.where((nu > 0) & (nv > 0), (nv / nu.clamp_min(1e-300)).sqrt(), torch.ones_like(nu))
        U, V = U * c, V / c[:, None]
    return U, V


def alloc_greedy(spectra, costs, caps, avail):
    L = len(costs)
    r = [1] * L if sum(costs) <= avail else [0] * L
    used = sum(c * x for c, x in zip(costs, r))
    cands = [(float(spectra[l][k]) ** 2 / costs[l], l, k) for l in range(L) for k in range(r[l], caps[l])]
    cands.sort(key=lambda x: (-x[0], x[1], x[2]))
    for _, l, k in cands:
        if r[l] == k and used + costs[l] <= avail:
            r[l] += 1
            used += costs[l]
    return r, used


def alloc_loss_greedy(loss, costs, caps, avail):
    L = len(costs)
    r = [1] * L if sum(costs) <= avail else [0] * L
    used = sum(c * x for c, x in zip(costs, r))
    cur = loss(r)
    while True:
        best = None
        for l in range(L):
            if r[l] >= caps[l] or used + costs[l] > avail:
                continue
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


def lowrank(net, arm, beta):
    X, metric, alloc, prec = LOWRANK[arm]
    bud = budget(net.shapes, beta)
    seedb = 8 if X == 'dW' else 0
    avail = bud - seedb
    costs = [cbytes(m, n, prec) for m, n in net.shapes]
    caps = [min(m, n) for m, n in net.shapes]
    dec = net.decomp(net.dW if X == 'dW' else net.W, metric)
    bases = net.W0 if X == 'dW' else [torch.zeros_like(w) for w in net.W]
    if alloc == 'greedy':
        ranks, used = alloc_greedy([d[1] for d in dec], costs, caps, avail)
    else:
        memo = {}

        def lw(l, r):
            if (l, r) not in memo:
                U, V = factors(dec[l], r)
                memo[(l, r)] = bases[l] + U @ V
            return memo[(l, r)]
        ranks, used = alloc_loss_greedy(lambda rr: net.calib([lw(l, r) for l, r in enumerate(rr)]), costs, caps, avail)
    Us, Vs = [], []
    for d, r in zip(dec, ranks):
        U, V = factors(d, r)
        if prec != 'fp32' and r > 0:
            U, V = quant_pair(U, V, prec)
        Us.append(U)
        Vs.append(V)
    Ws = [b + U @ V for b, U, V in zip(bases, Us, Vs)]
    return Ws, dict(bytes=seedb + used, budget=bud, ranks=ranks), (bases, Us, Vs, None if prec == 'fp32' else prec)


def other(net, arm, beta):
    bud = budget(net.shapes, beta)
    if arm in ('seed+sign-dW', 'seed+sign+kfac-dW'):
        sc = [float(d.abs().mean()) for d in net.dW]
        Sd = [s * torch.sign(d) for s, d in zip(sc, net.dW)]
        sb = sign_b(net.shapes)
        if arm == 'seed+sign-dW':
            return [w0 + s for w0, s in zip(net.W0, Sd)], dict(bytes=sb, budget=bud)
        res = [d - s for d, s in zip(net.dW, Sd)]
        dec = net.decomp(res, 'kfac')
        costs = [cbytes(m, n, 'fp32') for m, n in net.shapes]
        ranks, used = alloc_greedy([d[1] for d in dec], costs, [min(m, n) for m, n in net.shapes], bud - sb)
        Ws = []
        for w0, s, d, r in zip(net.W0, Sd, dec, ranks):
            U, V = factors(d, r)
            Ws.append(w0 + s + U @ V)
        return Ws, dict(bytes=sb + used, budget=bud, ranks=ranks)
    if arm == 'seed+sparse-dW':
        sc = [d.abs() for d in net.dW]
    else:
        sc = [d.pow(2) * torch.diagonal(g)[:, None] * torch.diagonal(h)[None, :] for d, h, g in zip(net.dW, net.Sh, net.Sg)]
    flat = np.concatenate([s.reshape(-1).numpy() for s in sc])
    lay = np.concatenate([np.full(s.numel(), l) for l, s in enumerate(sc)])
    order = np.argsort(-flat, kind='stable')
    N, L = len(flat), len(sc)
    cnt = np.zeros((N + 1, L), dtype=np.int64)
    for l in range(L):
        cnt[1:, l] = np.cumsum(lay[order] == l)
    tot = np.zeros(N + 1, dtype=np.int64)
    for l, (m, n) in enumerate(net.shapes):
        k = cnt[:, l]
        bits = math.ceil(math.log2(m * n))
        b = 4 * k + np.minimum(-(-m * n // 8), -(-(k * bits) // 8))
        tot += np.where(k > 0, b, 0)
    okK = np.nonzero(tot <= bud - 8)[0]
    K = int(okK.max())  # largest K that fits (no monotonicity assumed)
    keep = np.zeros(N, dtype=bool)
    keep[order[:K]] = True
    Ws, off, ks = [], 0, []
    for w0, d, s in zip(net.W0, net.dW, sc):
        mk = torch.as_tensor(keep[off:off + s.numel()].reshape(s.shape))
        off += s.numel()
        ks.append(int(mk.sum()))
        Ws.append(w0 + torch.where(mk, d, torch.zeros_like(d)))
    nb = 8 + sum(sparse_b(m, n, k) for (m, n), k in zip(net.shapes, ks))
    return Ws, dict(bytes=nb, budget=bud, ks=ks, monotone=bool(np.all(np.diff(tot) >= 0)))


# ----------------------------------------------------------------------------- recovery tuning

class Tuned(nn.Module):
    """W_l = base_l + U_l V_l (frozen base); trainable U, V (layers with rank > 0) and biases; float64."""

    def __init__(self, bases, Us, Vs, biases, bits_name):
        super().__init__()
        self.base = [b.double().clone() for b in bases]
        self.U = nn.ParameterList()
        self.V = nn.ParameterList()
        self.map = []
        for U, V in zip(Us, Vs):
            if U.shape[1] == 0:
                self.map.append(-1)
            else:
                self.U.append(nn.Parameter(U.double().clone()))
                self.V.append(nn.Parameter(V.double().clone()))
                self.map.append(len(self.U) - 1)
        self.bias = nn.ParameterList([nn.Parameter(b.double().clone()) for b in biases])
        self.bits = bits_name

    def W(self, i, requant):
        j = self.map[i]
        if j < 0:
            return self.base[i]
        U, V = self.U[j], self.V[j]
        if requant and self.bits is not None:
            U, V = quant_pair(U.detach(), V.detach(), self.bits)
        return self.base[i] + U @ V

    def forward(self, x):
        h = x.double()
        for i in range(len(self.base)):
            h = F.linear(h, self.W(i, False), self.bias[i])
            if i < len(self.base) - 1:
                h = F.relu(h)
        h = h.float()
        return h.squeeze(-1) if h.shape[-1] == 1 else h

    def stored(self, requant=True):
        with torch.no_grad():
            return [self.W(i, requant).detach() for i in range(len(self.base))], [b.detach() for b in self.bias]


def tune_run(net, parts, lr, R, evals, test_at=()):
    bases, Us, Vs, bits = parts
    mdl = Tuned(bases, Us, Vs, net.b, bits)
    opt = torch.optim.SGD(mdl.parameters(), lr=lr, momentum=0.9)
    bt = C.Batches(len(net.D['Xtr']), 64, 2000 + net.seed)
    out = {}
    if 0 in evals:
        out[0] = net.ev(*mdl.stored())[0]
    mdl.train()
    for s in range(1, R + 1):
        idx = next(bt)
        opt.zero_grad(set_to_none=True)
        C.loss_fn(mdl(net.D['Xtr'][idx]), net.D['ytr'][idx], net.D['n_out']).backward()
        opt.step()
        if s in evals:
            Ws, bs = mdl.stored()
            out[s] = net.ev(Ws, bs, test=s in test_at)
    fin = all(bool(torch.isfinite(p).all()) for p in mdl.parameters())
    return out, fin, mdl


# ----------------------------------------------------------------------------- trained-at-budget arms

def train_plain(model, D, lr, seed, evals, test_at=(), q8=False):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    bt = C.Batches(len(D['Xtr']), 64, seed)
    out = {}
    model.train()
    for s in range(1, max(evals) + 1):
        idx = next(bt)
        opt.zero_grad(set_to_none=True)
        C.loss_fn(model(D['Xtr'][idx]), D['ytr'][idx], D['n_out']).backward()
        opt.step()
        if s in evals:
            tgt = model
            if q8:
                import copy
                tgt = copy.deepcopy(model)
                with torch.no_grad():
                    for L in tgt.layers:
                        for i in range(L.weight.shape[0]):
                            L.weight[i] = quant(L.weight[i].detach().clone(), 'int8')[0]
            r = {'val': C.evaluate(tgt, D['Xva'], D['yva'], D['n_out'])[0]}
            if s in test_at:
                r['test'] = C.evaluate(tgt, D['Xte'], D['yte'], D['n_out'])[0]
            out[s] = r
    return out, all(bool(torch.isfinite(p).all()) for p in model.parameters())


class Lora(nn.Module):
    def __init__(self, D, r, seed):
        super().__init__()
        base = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed)
        g = torch.Generator().manual_seed(seed + 777)  # builder's choice for the V init stream (copied)
        self.W0, self.kind = [], []
        self.U, self.V, self.Wf = nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
        self.b = nn.ParameterList()
        for L in base.layers:
            m, n = L.weight.shape
            self.b.append(nn.Parameter(L.bias.detach().clone()))
            rl = min(r, m, n)
            if rl * (m + n) < m * n:
                self.W0.append(L.weight.detach().clone())
                self.U.append(nn.Parameter(torch.zeros(m, rl)))
                bd = math.sqrt(6.0 / n)
                self.V.append(nn.Parameter(torch.empty(rl, n).uniform_(-bd, bd, generator=g)))
                self.kind.append(('lr', len(self.U) - 1))
            else:
                self.W0.append(None)
                self.Wf.append(nn.Parameter(L.weight.detach().clone()))
                self.kind.append(('full', len(self.Wf) - 1))

    def forward(self, x):
        for i, (k, j) in enumerate(self.kind):
            W = self.W0[i] + self.U[j] @ self.V[j] if k == 'lr' else self.Wf[j]
            x = F.linear(x, W, self.b[i])
            if i < len(self.kind) - 1:
                x = F.relu(x)
        return x.squeeze(-1) if x.shape[-1] == 1 else x


def lora_b(shapes, r):
    t = 8
    for m, n in shapes:
        rl = min(r, m, n)
        t += 4 * rl * (m + n) if rl * (m + n) < m * n else 4 * m * n
    return t


# ----------------------------------------------------------------------------- parts

def recorded_picks():
    ft = {(r['task'], r['beta'], r['R']): (r['arm'], r['lr']) for r in C.read_jsonl('e7b_posthoc_final')
          if r['kind'] == 'ft_pick'}
    tr = {(r['task'], r['beta'], r['arm']): r for r in C.read_jsonl('e7b_small') + C.read_jsonl('e7b_lora')
          if r['kind'] == 'pick'}
    return ft, tr


def posthoc_all(net, wr, phase, test, betas=BETAS):
    parts = {}
    for beta in betas:
        for arm in list(LOWRANK) + OTHER:
            if arm == 'seed+sign+kfac-dW' and beta < 0.05:
                continue
            if arm in LOWRANK:
                Ws, info, p = lowrank(net, arm, beta)
                parts[(arm, beta)] = p
            else:
                Ws, info = other(net, arm, beta)
            va, te = net.ev(Ws, test=test)
            wr.write(kind='posthoc', phase=phase, task=net.task, seed=net.seed, arm=arm, beta=beta, val=va, test=te, **info)
    return parts


def part_final(wr):
    ftp, _ = recorded_picks()
    for task in TASKS:
        for s in (1, 6):
            t0 = time.time()
            net = Base(task, s)
            wr.write(kind='full', task=task, seed=s, val=net.ev(net.W, test=True)[0], test=net.ev(net.W, test=True)[1])
            parts = posthoc_all(net, wr, 'final', True)
            for beta in BETAS:
                for R in (250, 1000):
                    arm, lr = ftp[(task, beta, R)]
                    out, fin, _ = tune_run(net, parts[(arm, beta)], lr, R, {0, R}, test_at={R})
                    wr.write(kind='ft_final', task=task, seed=s, beta=beta, R=R, arm=arm, lr=lr, val0=out[0],
                             val=out[R][0], test=out[R][1], finite=fin)
            print(task, s, 'final', round(time.time() - t0, 1), 's', flush=True)


def part_small(wr):
    _, trp = recorded_picks()
    for task in TASKS:
        D0 = C.TASKS[task](0)
        d_in, n_out = D0['d_in'], D0['n_out']
        full_shapes = [(64, d_in)] + [(64, 64)] * 4 + [(n_out, 64)]
        for beta in BETAS:
            bud = budget(full_shapes, beta)
            for arm in ('small-dense', 'small-dense-q8', 'lora-scratch'):
                p = trp.get((task, beta, arm))
                if p is None:
                    continue
                for s in (1, 6):
                    D = C.TASKS[task](s)
                    t0 = time.time()
                    if arm == 'lora-scratch':
                        r = 0
                        while lora_b(full_shapes, r + 1) <= bud and r < 64:
                            r += 1
                        mdl = Lora(D, r, s)
                        out, fin = train_plain(mdl, D, p['lr'], s, {p['steps']}, {p['steps']})
                        wr.write(kind='final', task=task, beta=beta, arm=arm, seed=s, rank=r, bytes=lora_b(full_shapes, r),
                                 lr=p['lr'], steps=p['steps'], val=out[p['steps']]['val'], test=out[p['steps']]['test'], finite=fin)
                        continue
                    q8 = arm == 'small-dense-q8'

                    def nbytes(w):
                        vals = d_in * w + 4 * w * w + w * n_out
                        return vals + 4 * (5 * w + n_out) if q8 else 4 * vals
                    w = 0
                    while nbytes(w + 1) <= bud:
                        w += 1
                    mdl = C.MLP(d_in, [w] * 5, n_out, seed=s)
                    st = p['steps']
                    ev = {st} if q8 else {st, st + 250, st + 1000}
                    out, fin = train_plain(mdl, D, p['lr'], s, ev, ev, q8=q8)
                    wr.write(kind='final', task=task, beta=beta, arm=arm, seed=s, width=w, bytes=nbytes(w), lr=p['lr'],
                             steps=st, val=out[st]['val'], test=out[st]['test'], finite=fin)
                    if not q8:
                        for R in (250, 1000):
                            wr.write(kind='rival', task=task, beta=beta, arm=arm, seed=s, R=R, steps=st + R,
                                     val=out[st + R]['val'], test=out[st + R]['test'], finite=fin)
                    print(task, beta, arm, s, round(time.time() - t0, 1), 's', flush=True)


def codes_scales(Us, Vs, bits_name):
    cs, ss = [], []
    for U, V in zip(Us, Vs):
        for k in range(U.shape[1]):
            for v in (U[:, k], V[k, :]):
                _, q, sc = quant(v.detach().double(), bits_name)
                cs.append(q)
                ss.append(sc)
    return cs, ss


def part_tune(wr):
    ftp, trp = recorded_picks()
    EDGE = {'digits10': [0.01, 0.03], 'planted': [0.001, 0.0003, 0.0001], 'global': [0.001, 0.0003, 0.0001]}
    for task in TASKS:
        for s in (100, 101, 102):
            t0 = time.time()
            net = Base(task, s)
            parts = posthoc_all(net, wr, 'tune', False, betas=[0.05])
            arm, lr_pick = ftp[(task, 0.05, 1000)]
            for lr in sorted(set([0.001, 0.003, 0.01] + EDGE[task])):
                out, fin, _ = tune_run(net, parts[(arm, 0.05)], lr, 1000, {0, 250, 1000})
                wr.write(kind='ft_tune', task=task, seed=s, beta=0.05, arm=arm, lr=lr, val0=out[0],
                         val_by_R={'250': out[250][0], '1000': out[1000][0]}, finite=fin)
            # int4 codes
            _, info, p4 = lowrank(net, 'seed+kfac-dW-q4', 0.05)
            cs, _ = codes_scales(p4[1], p4[2], 'int4')
            allc = torch.cat(cs)
            wr.write(kind='int4_codes', task=task, seed=s, ranks=info['ranks'], n_codes=int(allc.numel()),
                     distinct_values=sorted(int(x) for x in torch.unique(allc).tolist()))
            if task == 'digits10':
                for qa, bn in (('seed+kfac-dW-q4', 'int4'), ('seed+kfac-dW-q8', 'int8')):
                    Ws, info, pq = lowrank(net, qa, 0.05)
                    va_post = net.ev(Ws)[0]
                    _, _, mdl = tune_run(net, pq, 0.0, 0, set())  # untouched model, for the step-0 loss
                    with torch.no_grad():
                        loss0 = float(C.loss_fn(mdl(net.D['Xtr']), net.D['ytr'], net.D['n_out']))
                    U0 = [u.detach().clone() for u in mdl.U]
                    V0 = [v.detach().clone() for v in mdl.V]
                    c0, s0 = codes_scales(U0, V0, bn)
                    out, fin, mdl = tune_run(net, pq, 0.01, 1000, {1000})
                    with torch.no_grad():
                        loss1 = float(C.loss_fn(mdl(net.D['Xtr']), net.D['ytr'], net.D['n_out']))
                    Wq, bq = mdl.stored(True)
                    Wf, _ = mdl.stored(False)
                    c1, s1 = codes_scales(list(mdl.U), list(mdl.V), bn)
                    wr.write(kind='q4ft', task=task, seed=s, arm=qa, val_posthoc=va_post, val_tuned_requant=net.ev(Wq, bq)[0],
                             val_tuned_fp=net.ev(Wf, bq)[0], val_posthoc_factors_tuned_bias=net.ev(Ws, bq)[0],
                             train_loss_before=loss0, train_loss_after=loss1,
                             max_rel_change_U=max(float((u.detach() - a).norm() / a.norm()) for u, a in zip(mdl.U, U0)),
                             max_rel_change_V=max(float((v.detach() - a).norm() / a.norm()) for v, a in zip(mdl.V, V0)),
                             codes_changed=int(sum(int((a != b).sum()) for a, b in zip(c0, c1))),
                             n_codes=int(sum(a.numel() for a in c0)),
                             max_rel_scale_change=max(abs(b - a) / a for a, b in zip(s0, s1) if a > 0))
            print(task, s, 'tune', round(time.time() - t0, 1), 's', flush=True)
    # small-dense tuning grid, digits10 beta 0.05 (sets the HB6 rival of the WORKS cell)
    D0 = C.TASKS['digits10'](0)
    for lr in (0.01, 0.03, 0.1):
        for s in (100, 101, 102):
            D = C.TASKS['digits10'](s)
            out, fin = train_plain(C.MLP(64, [9] * 5, 10, seed=s), D, lr, s, {2000, 4000, 8000})
            for st in (2000, 4000, 8000):
                wr.write(kind='sd_tune', task='digits10', beta=0.05, width=9, lr=lr, seed=s, steps=st, val=out[st]['val'],
                         finite=fin)
    del D0


def part_extra(wr):
    """Exploratory, val only: is small-dense at digits10 beta 0.05 limited by the steps grid?"""
    for task, w in (('digits10', 9), ('planted', 12), ('global', 12)):
        D0 = C.TASKS[task](0)
        for lr in (0.01, 0.03, 0.1):
            for s in (100, 101, 102):
                D = C.TASKS[task](s)
                t0 = time.time()
                out, fin = train_plain(C.MLP(D0['d_in'], [w] * 5, D0['n_out'], seed=s), D, lr, s,
                                       {8000, 16000, 32000})
                for st in (8000, 16000, 32000):
                    wr.write(kind='sd_extra', task=task, beta=0.05, width=w, lr=lr, seed=s, steps=st,
                             val=out[st]['val'], finite=fin)
                print(task, lr, s, round(time.time() - t0, 1), 's', flush=True)


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    part = argv[1]
    wr = Writer(os.path.join(HERE, f'rerun_{part}.jsonl'))
    print('code', CODE, flush=True)
    {'final': part_final, 'small': part_small, 'tune': part_tune, 'extra': part_extra}[part](wr)
    print('EXIT 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
