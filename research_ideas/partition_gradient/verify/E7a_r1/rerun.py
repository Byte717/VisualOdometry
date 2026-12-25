"""Reviewer E7a_r1: rerun a stratified sample of E7a from scratch.

Modes
  mine <tasks> [extra]   : my own reimplementation (own training loop with own K-FAC recording via retain_grad, own
                           sqrt/inverse-sqrt, own energy/stable ranks, own greedy allocator written as "repeatedly take
                           the best next component that fits"). Imports only data/model/batches/loss/evaluate from
                           code/common.py. Writes results/rerun_mine.jsonl. Also writes diagnostic fields
                           (output layer kept in full in both arms) for the confound check.
  builder <tasks>        : calls the builder's own e7a_sweep.process_net unchanged on the same sample; writes
                           results/rerun_builder.jsonl.
  wd0check               : e6c_kfac.train_record vs e7a_sweep.train_record_wd(wd=0) vs my trainer, recipe, seeds 0-2,
                           all tasks: bitwise equality of weights, biases, S_h, S_g. Writes results/wd0check.jsonl.
  tune                   : my rerun of the 18 E6a tuning rows (the recipe pick E7a builds on); results/rerun_tune.jsonl.
  wdweights <tasks>      : probe: weight decay on weights only (biases not decayed), wd 1e-2 and 3e-2, seeds 0-9;
                           results/probe_wdweights.jsonl.
Sample: every configuration of every task, 2 final seeds chosen by a fixed rotation, plus listed extra cases
(diverged / collapsed nets).
"""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PG = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PG, 'code'))
import common as C  # noqa: E402

TASKS = ['digits10', 'planted', 'global']
ORDER = ['steps0.25', 'recipe', 'steps4', 'steps8', 'lr0.01', 'lr0.03', 'lr0.1', 'lr0.3',
         'wd0.001', 'wd0.01', 'wd0.03', 'w32', 'w128', 'w256']
# recipes copied from SPEC_E7.md section 0 (checked against e6_lead_a tune rows in mode 'tune')
RECIPE = {'digits10': (0.03, 4000), 'planted': (0.03, 4000), 'global': (0.1, 2000)}
EXTRA = [('digits10', 'lr0.1', 9), ('digits10', 'lr0.1', 1), ('global', 'lr0.3', 5), ('planted', 'wd0.03', 2),
         ('global', 'steps8', 4), ('planted', 'lr0.3', 1)]


def my_configs(task):
    lr0, st0 = RECIPE[task]
    base = dict(lr=lr0, steps=st0, wd=0.0, width=64)
    out = {'recipe': dict(base)}
    for k in (0.25, 4, 8):
        out[f'steps{k:g}'] = dict(base, steps=int(round(st0 * k)))
    for lr in (0.01, 0.03, 0.1, 0.3):
        if lr != lr0:
            out[f'lr{lr:g}'] = dict(base, lr=lr)
    for wd in (1e-3, 1e-2, 3e-2):
        out[f'wd{wd:g}'] = dict(base, wd=wd)
    for w in (32, 128, 256):
        out[f'w{w}'] = dict(base, width=w)
    return out


def sample():
    out = []
    for ti, t in enumerate(TASKS):
        cids = [c for c in ORDER if c in my_configs(t)]
        for i, c in enumerate(cids):
            a = (3 * i + ti) % 10
            out += [(t, c, a), (t, c, (a + 5) % 10)]
    for e in EXTRA:
        if e not in out:
            out.append(e)
    return out


class Writer:
    def __init__(self, name):
        self.path = os.path.join(HERE, 'results', name + '.jsonl')
        h = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:16]
        self.code = h
        self.f = open(self.path, 'a', buffering=1)

    def write(self, **row):
        row.setdefault('code', self.code)
        row.setdefault('t', time.strftime('%Y-%m-%dT%H:%M:%S'))
        self.f.write(json.dumps(row) + '\n')
        self.f.flush()
        os.fsync(self.f.fileno())


# ----------------------------------------------------------------------------- my reimplementation

def my_train(D, width, lr, steps, seed, wd, record=True, wd_weights_only=False):
    """SGD(momentum 0.9) with coupled L2; K-FAC moments over steps j >= int(0.7 steps) via retain_grad."""
    m = C.MLP(D['d_in'], [width] * 5, D['n_out'], seed=seed)
    W0 = [L.weight.detach().clone() for L in m.layers]
    nL = len(m.layers)
    Sh = [torch.zeros(L.in_features, L.in_features, dtype=torch.float64) for L in m.layers]
    Sg = [torch.zeros(L.out_features, L.out_features, dtype=torch.float64) for L in m.layers]
    n_rec = 0
    if wd_weights_only:
        groups = [{'params': [L.weight for L in m.layers], 'weight_decay': wd},
                  {'params': [L.bias for L in m.layers], 'weight_decay': 0.0}]
        opt = torch.optim.SGD(groups, lr=lr, momentum=0.9)
    else:
        opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    bat = C.Batches(len(D['Xtr']), 64, seed)
    first = int(0.7 * steps)
    m.train()
    for j in range(steps):
        b = next(bat)
        rec = record and j >= first and j >= 1
        opt.zero_grad(set_to_none=True)
        x = D['Xtr'][b]
        ins, outs = [], []
        for i, L in enumerate(m.layers):
            if rec:
                ins.append(x.detach())
            z = L(x)
            if rec:
                z.retain_grad()
                outs.append(z)
            x = F.relu(z) if i < nL - 1 else z
        out = x.squeeze(-1) if x.shape[-1] == 1 else x
        loss = C.loss_fn(out, D['ytr'][b], D['n_out'])
        loss.backward()
        opt.step()
        if rec:
            B = x.shape[0]
            for i in range(nL):
                h = ins[i].double()
                Sh[i] += h.T @ h
                g = outs[i].grad.detach().double().reshape(B, -1) * B
                Sg[i] += g.T @ g
            n_rec += B
    if record:
        Sh = [s / n_rec for s in Sh]
        Sg = [s / n_rec for s in Sg]
    return m, W0, Sh, Sg


def my_sqrt(S):
    lam = 0.01 * float(torch.diagonal(S).mean())
    e, V = torch.linalg.eigh(S + lam * torch.eye(S.shape[0], dtype=S.dtype))
    e = torch.clamp(e, min=1e-12)
    r = torch.sqrt(e)
    return V @ torch.diag(r) @ V.T, V @ torch.diag(1.0 / r) @ V.T


def my_erank(s, frac=0.9):
    e = (s.double() ** 2).numpy()
    c = np.cumsum(e) / e.sum()
    return int(np.argmax(c >= frac)) + 1


def my_srank(s):
    s = s.double()
    return float((s ** 2).sum() / s.max() ** 2)


def my_greedy(spectra, costs, caps, budget):
    r = [1] * len(costs)
    used = sum(costs)
    while True:
        best, bv = None, -1.0
        for l in range(len(costs)):
            if r[l] < caps[l] and used + costs[l] <= budget:
                v = float(spectra[l][r[l]]) ** 2 / costs[l]
                if v > bv:
                    best, bv = l, v
        if best is None:
            return r
        r[best] += 1
        used += costs[best]


def lowrank(M, r):
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    return U[:, :r] @ torch.diag(S[:r]) @ Vh[:r, :]


@torch.no_grad()
def acc_with(m, Ws, D):
    keep = [L.weight.detach().clone() for L in m.layers]
    for L, w in zip(m.layers, Ws):
        L.weight.copy_(w.to(torch.float32))
    va = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0]
    te = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0]
    for L, w in zip(m.layers, keep):
        L.weight.copy_(w)
    return va, te


def all_finite(ts):
    return all(bool(torch.isfinite(t).all()) for t in ts)


@torch.no_grad()
def my_measure(task, cid, cfg, s, D, m, W0, Sh, Sg, diag=True):
    va = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0]
    te = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0]
    tra = C.evaluate(m, D['Xtr'], D['ytr'], D['n_out'])[0]
    base = dict(task=task, cfg=cid, seed=s, lr=cfg['lr'], steps=cfg['steps'], wd=cfg['wd'], width=cfg['width'])
    params = [L.weight for L in m.layers] + [L.bias for L in m.layers]
    div = not (all_finite(params) and all_finite(Sh) and all_finite(Sg))
    net = dict(base, kind='net', val=va, test=te, train_acc=tra, diverged=div)
    if div:
        return [net]
    W = [L.weight.detach().double() for L in m.layers]
    W0d = [w.double() for w in W0]
    dW = [a - b for a, b in zip(W, W0d)]
    met = [(my_sqrt(Sh[i]), my_sqrt(Sg[i])) for i in range(len(W))]
    kW = [met[i][1][0] @ W[i] @ met[i][0][0] for i in range(len(W))]
    kdW = [met[i][1][0] @ dW[i] @ met[i][0][0] for i in range(len(W))]
    sv = lambda M: torch.linalg.svdvals(M)  # noqa: E731
    layers = []
    for i in range(len(W)):
        layers.append(dict(norm_W0=float(torch.linalg.norm(W0d[i])), norm_dW=float(torch.linalg.norm(dW[i])),
                           erank_W=my_erank(sv(W[i])), erank_dW=my_erank(sv(dW[i])),
                           srank_W=my_srank(sv(W[i])), srank_dW=my_srank(sv(dW[i])),
                           erank_kW=my_erank(sv(kW[i])), erank_kdW=my_erank(sv(kdW[i]))))
    num = sum(float((d ** 2).sum()) for d in dW)
    den = sum(float((w ** 2).sum()) for w in W0d)
    net.update(R=num / den, layers=layers)
    rows = [net]
    shapes = [tuple(w.shape) for w in W]
    costs = [a + b for a, b in shapes]
    caps = [min(a, b) for a, b in shapes]
    specs = {'kfac-W': [sv(M) for M in kW], 'seed+kfac-dW': [sv(M) for M in kdW]}

    def build(arm, ranks, keep_out=False):
        out = []
        for i, r in enumerate(ranks):
            (A, Ai), (B, Bi) = met[i]
            if keep_out and i == len(ranks) - 1:
                out.append(W[i])
            elif arm == 'svd-W':
                out.append(lowrank(W[i], r))
            elif arm == 'seed+svd-dW':
                out.append(W0d[i] + lowrank(dW[i], r))
            elif arm == 'kfac-W':
                out.append(Bi @ lowrank(kW[i], r) @ Ai)
            elif arm == 'seed+kfac-dW':
                out.append(W0d[i] + Bi @ lowrank(kdW[i], r) @ Ai)
        return out

    for rho in (0.05, 0.1, 0.2, 0.3, 0.4):
        uni = [max(1, int(round(rho * c))) for c in caps]
        budget = sum(a * b for a, b in zip(uni, costs))
        plan = [] if rho > 0.2 else [(a, 'uniform') for a in ('svd-W', 'seed+svd-dW', 'kfac-W', 'seed+kfac-dW')]
        plan += [('kfac-W', 'greedy'), ('seed+kfac-dW', 'greedy')]
        for arm, alloc in plan:
            ranks = uni if alloc == 'uniform' else my_greedy(specs[arm], costs, caps, budget)
            cva, cte = acc_with(m, build(arm, ranks), D)
            stored = sum(a * b for a, b in zip(ranks, costs))
            rows.append(dict(base, kind='comp', rho=rho, arm=arm, alloc=alloc, ranks=ranks, stored=stored,
                             budget=budget, val=cva, test=cte))
        if diag and rho == 0.1:
            # confound check: output layer kept in full in both arms; hidden layers share the rest of the budget
            b2 = budget - uni[-1] * costs[-1]
            for arm in ('kfac-W', 'seed+kfac-dW'):
                rk = my_greedy(specs[arm][:-1], costs[:-1], caps[:-1], b2) + [caps[-1]]
                cva, cte = acc_with(m, build(arm, rk, keep_out=True), D)
                rows.append(dict(base, kind='diag_outfull', rho=rho, arm=arm, alloc='greedy', ranks=rk,
                                 stored_hidden=sum(a * b for a, b in zip(rk[:-1], costs[:-1])), budget_hidden=b2,
                                 val=cva, test=cte))
    return rows


# ----------------------------------------------------------------------------- modes

def run_mine(tasks, w):
    cache = {}
    for (t, c, s) in sample():
        if t not in tasks:
            continue
        cfg = my_configs(t)[c]
        if (t, s) not in cache:
            cache = {(t, s): C.TASKS[t](s)}
        D = cache[(t, s)]
        t0 = time.time()
        m, W0, Sh, Sg = my_train(D, cfg['width'], cfg['lr'], cfg['steps'], s, cfg['wd'])
        rows = my_measure(t, c, cfg, s, D, m, W0, Sh, Sg)
        for r in rows:
            w.write(**r)
        print(t, c, s, 'test', round(rows[0]['test'], 4), 'div', rows[0]['diverged'], 't', round(time.time() - t0, 1),
              flush=True)


def run_builder(tasks, w):
    import e7a_sweep as E
    for (t, c, s) in sample():
        if t not in tasks:
            continue
        cfg = E.configs(t)[c]
        D = C.TASKS[t](s)
        rows = E.process_net(t, c, cfg, s, D)
        for r in rows:
            w.write(**r)
        print(t, c, s, 'test', round(rows[0]['test'], 4), flush=True)


def run_wd0check(w):
    import e6c_kfac
    import e7a_sweep as E
    for t in TASKS:
        lr, st = RECIPE[t]
        for s in (0, 1, 2):
            D = C.TASKS[t](s)
            a = e6c_kfac.train_record(D, [64] * 5, lr, st, s)
            b = E.train_record_wd(D, [64] * 5, lr, st, s, 0.0)
            c = my_train(D, 64, lr, st, s, 0.0)
            res = {}
            for name, x in (('builder_wd0', b), ('mine', c)):
                ma, mx = a[0], x[0]
                res[name] = dict(
                    weights=all(torch.equal(p, q) for p, q in zip(ma.parameters(), mx.parameters())),
                    W0=all(torch.equal(p, q) for p, q in zip(a[1], x[1])),
                    Sh=all(torch.equal(p, q) for p, q in zip(a[2], x[2])),
                    Sg=all(torch.equal(p, q) for p, q in zip(a[3], x[3])),
                    max_abs_Sh=max(float((p - q).abs().max()) for p, q in zip(a[2], x[2])),
                    max_abs_Sg=max(float((p - q).abs().max()) for p, q in zip(a[3], x[3])))
            te = C.evaluate(a[0], D['Xte'], D['yte'], D['n_out'])[0]
            w.write(kind='wd0check', task=t, seed=s, e6c_test=te, **res)
            print(t, s, res, flush=True)


def run_tune(w):
    for t in TASKS:
        for lr in (0.01, 0.03, 0.1):
            for st in (2000, 4000):
                vals = []
                for s in (100, 101, 102):
                    D = C.TASKS[t](s)
                    m, _, _, _ = my_train(D, 64, lr, st, s, 0.0, record=False)
                    vals.append(C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0])
                w.write(kind='tune', task=t, lr=lr, steps=st, val=float(np.mean(vals)), vals=vals)
                print(t, lr, st, float(np.mean(vals)), flush=True)


def run_wdweights(tasks, w):
    for t in tasks:
        for wd in (1e-2, 3e-2):
            cfg = dict(my_configs(t)[f'wd{wd:g}'])
            for s in range(10):
                D = C.TASKS[t](s)
                m, W0, Sh, Sg = my_train(D, cfg['width'], cfg['lr'], cfg['steps'], s, wd, wd_weights_only=True)
                rows = my_measure(t, f'wd{wd:g}_weightsonly', cfg, s, D, m, W0, Sh, Sg, diag=False)
                for r in rows:
                    r['wd_weights_only'] = True
                    w.write(**r)
                print(t, wd, s, 'test', round(rows[0]['test'], 4), flush=True)


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    mode = argv[1]
    if mode == 'mine':
        run_mine(argv[2].split(','), Writer('rerun_mine'))
    elif mode == 'builder':
        run_builder(argv[2].split(','), Writer('rerun_builder'))
    elif mode == 'wd0check':
        run_wd0check(Writer('wd0check'))
    elif mode == 'tune':
        run_tune(Writer('rerun_tune'))
    elif mode == 'wdweights':
        run_wdweights(argv[2].split(','), Writer('probe_wdweights'))
    elif mode == 'list':
        sm = sample()
        print(len(sm), sm)
    print('done', mode, flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
