"""Review round 1 of E9: rerun a stratified sample from scratch with my own reimplementation, and compare bit for bit.

Independent of e9_lib / e9_run / e7a_sweep / e7b_lib / e8b_lib / e6c_kfac (none is imported). From the frozen test bed
code/common.py I use only the data (C.TASKS), the model class (C.MLP, its seeded init), the batch stream (C.Batches),
the loss (C.loss_fn) and C.evaluate; torch.optim.SGD is the optimiser the SPEC names.

My reimplementation
- base net: SGD(momentum 0.9, weight_decay lambda on all parameters), batch 64, stream Batches(n, 64, seed), recipe lr
  and steps; K-FAC moments recorded on steps s >= int(0.7 T) from my own manual forward (inputs h of every Linear) and
  retain_grad on every Linear output (per-example output gradient = grad x batch size); S = sum / count.
- metric: S + 0.01 mean(diag S) I, eigh, eigenvalues clamped at 1e-12, A = S^1/2, A^-1.
- arm target X: W (W-q, base 0, W_0 never used), W - W_0 (seed-q), W - a_T W_0 (seedA-q, a_T from my own recurrence).
- whitened SVD of B X A; greedy by sigma^2 / cost with the rank-1 floor; balanced factors; b-bit symmetric per-vector
  quantisation of U; refit V in the K-FAC metric with the ridge 1e-8 tr(H) / r; quantise V; W' = base + U V; biases
  fp32 as trained. Bytes from my own formulas.
- small rival: C.MLP(width w), SGD(lr, momentum 0.9, weight_decay lambda), stream Batches(n, 64, seed); fp32 and
  per-row int8 (one fp32 scale per row) evaluated at the grid step counts.

Usage: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python ../verify/E9_r1/rerun.py <part>
  part = comp_final | comp_tune | small
Writes verify/E9_r1/rerun_<part>.jsonl (append-only) and prints a comparison summary with 'EXIT 0' at the end.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402

RECIPE = {'digits10': (0.03, 4000), 'planted': (0.03, 4000), 'global': (0.1, 2000)}
LAMS = [0.0, 1e-3, 1e-2, 3e-2]
ARMS = ['W-q', 'seed-q', 'seedA-q']
BITS = [3, 4, 8]
BETAS = [1 / 32, 0.05, 0.1]
ACCTS = ['all', 'weights']


def rd(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


class Rec:
    def __init__(self, name):
        self.f = open(os.path.join(HERE, f'rerun_{name}.jsonl'), 'a', buffering=1)

    def write(self, **row):
        row['t'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        self.f.write(json.dumps(row) + '\n')
        self.f.flush()


# ----------------------------------------------------------------------------- my implementation

def aT(eta, lam, T, mu=0.9):
    a, m = 1.0, 0.0
    for _ in range(T):
        m = mu * m + lam * a
        a -= eta * m
    return a


def train_base(D, seed, lr, steps, lam):
    m = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed)
    W0 = [L.weight.detach().clone() for L in m.layers]
    nL = len(m.layers)
    Sh = [torch.zeros(L.in_features, L.in_features, dtype=torch.float64) for L in m.layers]
    Sg = [torch.zeros(L.out_features, L.out_features, dtype=torch.float64) for L in m.layers]
    cnt = 0
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9, weight_decay=lam)
    bat = C.Batches(len(D['Xtr']), 64, seed)
    start = int(0.7 * steps)
    X, y = D['Xtr'], D['ytr']
    m.train()
    for s in range(steps):
        b = next(bat)
        rec = s >= start
        h = X[b]
        zs = []
        for i, L in enumerate(m.layers):
            if rec:
                hd = h.detach().double()
                Sh[i] += hd.T @ hd
            z = L(h)
            if rec:
                z.retain_grad()
            zs.append(z)
            h = F.relu(z) if i < nL - 1 else z
        out = h.squeeze(-1) if h.shape[-1] == 1 else h
        opt.zero_grad(set_to_none=True)
        C.loss_fn(out, y[b], D['n_out']).backward()
        if rec:
            for i, z in enumerate(zs):
                d = z.grad.detach().double()
                d = d.reshape(d.shape[0], -1) * d.shape[0]
                Sg[i] += d.T @ d
            cnt += len(b)
        opt.step()
    Sh = [s / cnt for s in Sh]
    Sg = [s / cnt for s in Sg]
    return m, W0, Sh, Sg


def msqrt(S):
    S = S + 0.01 * torch.diagonal(S).mean() * torch.eye(len(S), dtype=S.dtype)
    e, V = torch.linalg.eigh(S)
    e = e.clamp_min(1e-12)
    return (V * e.sqrt()) @ V.T, (V * e.rsqrt()) @ V.T


def comp_bytes(m, n, b):
    return math.ceil(m * b / 8) + math.ceil(n * b / 8) + 8


def qvec(v, b):
    qm = 2 ** (b - 1) - 1
    amax = float(v.abs().max())
    if amax == 0.0:
        return v.clone()
    sc = amax / qm
    return torch.clamp(torch.round(v / sc), -qm, qm) * sc


def greedy(spec, costs, caps, avail):
    r = [1] * len(costs) if sum(costs) <= avail else [0] * len(costs)
    used = sum(c * x for c, x in zip(costs, r))
    cand = sorted(((-(float(spec[l][k]) ** 2) / costs[l], l, k) for l in range(len(costs))
                   for k in range(r[l], caps[l])))
    for _, l, k in cand:
        if k == r[l] and used + costs[l] <= avail:
            r[l] += 1
            used += costs[l]
    return r, used


def factors(P, S, Qh, r, Bi, Ai):
    s = S[:r].sqrt()
    U = Bi @ (P[:, :r] * s)
    V = (s[:, None] * Qh[:r]) @ Ai
    if r > 0:
        nu, nv = U.norm(dim=0), V.norm(dim=1)
        c = torch.where((nu > 0) & (nv > 0), (nv / nu.clamp_min(1e-300)).sqrt(), torch.ones_like(nu))
        U, V = U * c, V / c[:, None]
    return U, V


def refit(Uq, G, X):
    r = Uq.shape[1]
    H = Uq.T @ G @ Uq
    eps = 1e-8 * float(torch.trace(H)) / r
    return torch.linalg.solve(H + eps * torch.eye(r, dtype=H.dtype), Uq.T @ G @ X)


class Net:
    def __init__(self, task, lam, seed):
        self.task, self.lam, self.seed = task, lam, seed
        self.D = C.TASKS[task](seed)
        lr, T = RECIPE[task]
        m, W0, Sh, Sg = train_base(self.D, seed, lr, T, lam)
        self.m = m
        self.W = [L.weight.detach().double().clone() for L in m.layers]
        self.W0 = [w.double().clone() for w in W0]
        self.bias = [L.bias.detach().clone() for L in m.layers]
        self.shapes = [tuple(w.shape) for w in self.W]
        self.met = [(msqrt(a), msqrt(g)) for a, g in zip(Sh, Sg)]
        self.a_T = aT(lr, lam, T)
        self.shell = C.MLP(self.D['d_in'], [64] * 5, self.D['n_out'], seed=0)
        self.svd = {}

    def target(self, arm):
        if arm == 'W-q':
            return None, self.W  # no base: W_0 is not used at all
        if arm == 'seed-q':
            base = self.W0
        else:
            base = [self.a_T * w for w in self.W0]
        return base, [w - b for w, b in zip(self.W, base)]

    def ev(self, Ws, test=True):
        with torch.no_grad():
            for L, W, b in zip(self.shell.layers, Ws, self.bias):
                L.weight.copy_(W.float())
                L.bias.copy_(b)
        D = self.D
        va = C.evaluate(self.shell, D['Xva'], D['yva'], D['n_out'])[0]
        te = C.evaluate(self.shell, D['Xte'], D['yte'], D['n_out'])[0] if test else None
        return va, te

    def arm(self, arm, b, beta, acct, test):
        base, X = self.target(arm)
        if arm not in self.svd:
            out = []
            for l in range(len(X)):
                (A, Ai), (B, Bi) = self.met[l]
                P, S, Qh = torch.linalg.svd((B @ X[l]) @ A, full_matrices=False)
                out.append((P, S, Qh))
            self.svd[arm] = out
        sv = self.svd[arm]
        budget = int(math.floor(beta * 4 * sum(m * n for m, n in self.shapes) + 1e-9))
        seed_b = 0 if arm == 'W-q' else 8
        over = seed_b + ((4 * sum(m for m, _ in self.shapes) + len(self.shapes)) if acct == 'all' else 0)
        costs = [comp_bytes(m, n, b) for m, n in self.shapes]
        ranks, used = greedy([s[1] for s in sv], costs, [min(m, n) for m, n in self.shapes], budget - over)
        Ws = []
        for l, r in enumerate(ranks):
            (A, Ai), (B, Bi) = self.met[l]
            P, S, Qh = sv[l]
            U, V = factors(P, S, Qh, r, Bi, Ai)
            if r > 0:
                Uq = U.clone()
                for k in range(r):
                    Uq[:, k] = qvec(U[:, k], b)
                Vr = refit(Uq, B.T @ B, X[l])
                Vq = Vr.clone()
                for k in range(r):
                    Vq[k, :] = qvec(Vr[k, :], b)
                upd = Uq @ Vq
            else:
                upd = torch.zeros_like(X[l])
            Ws.append(upd if base is None else base[l] + upd)
        va, te = self.ev(Ws, test)
        return dict(ranks=ranks, bytes=over + used, budget=budget, val=va, test=te)


def qrows(W):
    Wq = W.clone()
    for i in range(W.shape[0]):
        Wq[i] = qvec(W[i], 8)
    return Wq


def train_small(task, w, lr, lam, seed, eval_steps, test):
    D = C.TASKS[task](seed)
    m = C.MLP(D['d_in'], [w] * 5, D['n_out'], seed=seed)
    sh = C.MLP(D['d_in'], [w] * 5, D['n_out'], seed=seed)
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9, weight_decay=lam)
    bat = C.Batches(len(D['Xtr']), 64, seed)
    out = {}
    m.train()
    for s in range(max(eval_steps)):
        b = next(bat)
        opt.zero_grad(set_to_none=True)
        C.loss_fn(m(D['Xtr'][b]), D['ytr'][b], D['n_out']).backward()
        opt.step()
        if s + 1 in eval_steps:
            with torch.no_grad():
                for Ls, Lm in zip(sh.layers, m.layers):
                    Ls.weight.copy_(qrows(Lm.weight.detach()))
                    Ls.bias.copy_(Lm.bias.detach())
            r = {}
            for kind, net in (('small', m), ('small-q8', sh)):
                r[kind] = {'val': C.evaluate(net, D['Xva'], D['yva'], D['n_out'])[0]}
                if test:
                    r[kind]['test'] = C.evaluate(net, D['Xte'], D['yte'], D['n_out'])[0]
            out[s + 1] = r
    finite = all(bool(torch.isfinite(p).all()) for p in m.parameters())
    return out, finite


# ----------------------------------------------------------------------------- parts

def load_arms(name):
    A, N = {}, {}
    for r in rd(os.path.join(ROOT, 'results', name + '.jsonl')):
        if r['kind'] == 'arm':
            A[(r['task'], r['lam'], r['seed'], r['arm'], r['b'], r['beta'], r['acct'])] = r
        elif r['kind'] == 'net':
            N[(r['task'], r['lam'], r['seed'])] = r
    return A, N


def part_comp(split):
    rec = Rec('comp_' + split)
    if split == 'final':
        A, N = load_arms('e9_comp_final')
        plan = [(t, lam, s) for t in ('digits10', 'planted', 'global') for lam in LAMS for s in (0, 7)]
        test = True
    else:
        A, N = load_arms('e9_comp_tune')
        plan = [(t, lam, 101) for t in ('digits10', 'planted', 'global') for lam in LAMS]
        test = False
    n = same = 0
    diffs = []
    for task, lam, seed in plan:
        t0 = time.time()
        net = Net(task, lam, seed)
        va, te = net.ev(net.W, test)
        ref = N[(task, lam, seed)]
        ok = (va == ref['val']) and (te == ref['test'])
        rec.write(kind='net', task=task, lam=lam, seed=seed, val=va, test=te, a_T=net.a_T, ref_val=ref['val'],
                  ref_test=ref['test'], equal=ok)
        n += 1
        same += ok
        if not ok:
            diffs.append(('net', task, lam, seed, va, ref['val'], te, ref['test']))
        for arm in ARMS:
            for b in BITS:
                for beta in BETAS:
                    for acct in ACCTS:
                        o = net.arm(arm, b, beta, acct, test)
                        ref = A[(task, lam, seed, arm, b, beta, acct)]
                        ok = (o['ranks'] == ref['ranks'] and o['bytes'] == ref['bytes'] and o['val'] == ref['val']
                              and o['test'] == ref.get('test'))
                        rec.write(kind='arm', task=task, lam=lam, seed=seed, arm=arm, b=b, beta=beta, acct=acct, **o,
                                  ref_ranks=ref['ranks'], ref_bytes=ref['bytes'], ref_val=ref['val'],
                                  ref_test=ref.get('test'), equal=ok)
                        n += 1
                        same += ok
                        if not ok:
                            diffs.append(('arm', task, lam, seed, arm, b, beta, acct, o['ranks'], ref['ranks'],
                                          o['val'], ref['val'], o['test'], ref.get('test')))
        print(task, lam, seed, 'done', round(time.time() - t0, 1), 's; equal so far', same, '/', n, flush=True)
    print(f'comp {split}: rows compared {n}, bit-identical {same}', flush=True)
    for d in diffs[:30]:
        print('  DIFF', d, flush=True)
    return 0


def part_small():
    rec = Rec('small')
    F = {}
    for f in ('e9_small_final_f0', 'e9_small_final_f1'):
        for r in rd(os.path.join(ROOT, 'results', f + '.jsonl')):
            if r['kind'] == 'final':
                F[(r['task'], r['small_kind'], r['width'], r['lr'], r['steps'], r['lam'], r['seed'])] = r
    T = {}
    for f in ('e9_small_tune_a', 'e9_small_tune_b'):
        for r in rd(os.path.join(ROOT, 'results', f + '.jsonl')):
            if r['kind'] == 'tune_seed':
                T[(r['task'], r['width'], r['lr'], r['lam'], r['seed'], r['steps'])] = r
    # final: (task, width, lr, steps, lam, seeds)
    finals = [('digits10', 20, 0.01, 4000, 1e-2, (0, 7)),   # HE9 / HE11 primary rival (small-q8)
              ('digits10', 20, 0.03, 8000, 0.0, (0, 7)),    # HE11 lambda-0 pick (small-q8)
              ('digits10', 20, 0.01, 2000, 1e-2, (3,)),     # near-tie runner-up
              ('planted', 11, 0.01, 8000, 0.0, (0, 7)),     # HE9 rival (small)
              ('global', 11, 0.03, 8000, 0.0, (0, 7)),      # HE9 rival (small)
              ('digits10', 33, 0.1, 2000, 1e-3, (0, 1)),    # collapsing all-bytes 0.1 pick (seed 0 collapsed)
              ('global', 23, 0.1, 8000, 0.0, (1, 2))]       # collapsing global small-q8 own pick (seed 1 collapsed)
    n = same = 0
    for task, w, lr, st, lam, seeds in finals:
        for s in seeds:
            out, fin = train_small(task, w, lr, lam, s, {st}, True)
            for kind in ('small', 'small-q8'):
                ref = F.get((task, kind, w, lr, st, lam, s))
                if ref is None:
                    continue
                ok = out[st][kind]['val'] == ref['val'] and out[st][kind]['test'] == ref['test'] and fin == ref['finite']
                rec.write(kind='final', task=task, small_kind=kind, width=w, lr=lr, steps=st, lam=lam, seed=s,
                          val=out[st][kind]['val'], test=out[st][kind]['test'], ref_val=ref['val'],
                          ref_test=ref['test'], equal=ok)
                n += 1
                same += ok
                print('final', task, kind, w, lr, st, lam, s, out[st][kind], 'ref', ref['val'], ref['test'], ok, flush=True)
    tunes = [('digits10', 20, 0.01, 1e-2, 101), ('planted', 11, 0.01, 0.0, 102), ('global', 11, 0.03, 0.0, 100),
             ('global', 23, 0.1, 0.0, 100), ('planted', 23, 0.01, 3e-2, 100), ('digits10', 9, 0.03, 1e-3, 102)]
    for task, w, lr, lam, s in tunes:
        out, fin = train_small(task, w, lr, lam, s, {2000, 4000, 8000}, False)
        for st in (2000, 4000, 8000):
            ref = T[(task, w, lr, lam, s, st)]
            ok = out[st]['small']['val'] == ref['val_small'] and out[st]['small-q8']['val'] == ref['val_q8']
            rec.write(kind='tune', task=task, width=w, lr=lr, lam=lam, seed=s, steps=st,
                      val_small=out[st]['small']['val'], val_q8=out[st]['small-q8']['val'], ref_small=ref['val_small'],
                      ref_q8=ref['val_q8'], equal=ok)
            n += 1
            same += ok
            print('tune', task, w, lr, lam, s, st, out[st], 'ref', ref['val_small'], ref['val_q8'], ok, flush=True)
    print(f'small: rows compared {n}, bit-identical {same}', flush=True)
    return 0


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    part = argv[1]
    if part == 'comp_final':
        rc = part_comp('final')
    elif part == 'comp_tune':
        rc = part_comp('tune')
    elif part == 'small':
        rc = part_small()
    else:
        raise SystemExit(part)
    print('EXIT', rc, flush=True)
    return rc


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
