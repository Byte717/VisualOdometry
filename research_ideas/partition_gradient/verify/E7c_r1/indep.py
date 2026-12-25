"""Reviewer E7c round 1: independent reimplementation of the E7c arms from the SPEC text (SPEC_E7.md, E7c).

Uses from the frozen test bed (code/common.py) only: the tasks, MLP (for the seeded W0 and the warm-up net),
Batches, loss_fn and evaluate. Everything else is written here without reading the builder's helpers:
  - start statistics at W0 (no hooks: pre-activations kept with retain_grad), from Batches(n, 64, 3000 + s)
    (the builder's deviation 1), G = mean over 50 batches of the gradient of the mean loss;
  - damped matrix square roots with scipy.linalg.sqrtm and an explicit inverse;
  - greedy allocation as a priority queue (next component of each layer, sigma^2 / (m + n));
  - uniform ranks by the rho rule; He-uniform V from a generator seeded 50,000 + s (builder's deviation 6);
  - ginit / gboth: V rows = q_k^T A^-1 rescaled to norm sqrt(2), U = 0;
  - warm-proj: own warm-up loop recording S_h, S_g over its last 30% of steps, truncation in the K-FAC metric,
    U = B^-1 P S^1/2, V = S^1/2 Q^T A^-1, base reset to W0, warm-up biases kept, stream continued;
  - own LoRA forward and own SGD loop (torch.optim.SGD, momentum 0.9).
Compares the intermediate objects against the builder's (via e7c_run, only for the comparison) and the final
val/test against the recorded rows. Records: verify/E7c_r1/indep.jsonl.

Usage: cd verify/E7c_r1 && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python indep.py
"""
import heapq
import json
import math
import os
import sys
import time
import warnings

import numpy as np
import scipy.linalg as sla
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402

OUT = os.path.join(HERE, 'indep.jsonl')


def shapes_of(D):
    dims = [D['d_in']] + [64] * 5 + [D['n_out']]
    return [(b, a) for a, b in zip(dims[:-1], dims[1:])]


def budget_of(D, beta):
    def wv(w):
        dims = [D['d_in']] + [w] * 5 + [D['n_out']]
        return sum(a * b for a, b in zip(dims[:-1], dims[1:]))
    w = max(x for x in range(1, 65) if wv(x) <= beta * wv(64))
    return wv(w)


def uniform(D, budget):
    sh = shapes_of(D)
    out = None
    for k in range(1, 201):
        rho = round(0.005 * k, 3)
        r = [max(1, round(rho * min(m, n))) for m, n in sh]
        if sum(ri * (m + n) for ri, (m, n) in zip(r, sh)) <= budget:
            out = r
    return out


def greedy_pq(spectra, shapes, budget):
    r = [1] * len(shapes)
    cost = [m + n for m, n in shapes]
    cap = [min(m, n) for m, n in shapes]
    used = sum(cost)
    heap = [(-(float(s[1]) ** 2) / cost[l], l) for l, s in enumerate(spectra) if cap[l] > 1]
    heapq.heapify(heap)
    while heap:
        _, l = heapq.heappop(heap)
        if used + cost[l] > budget:
            continue  # this layer is blocked for good (its later components cost the same)
        r[l] += 1
        used += cost[l]
        if r[l] < cap[l]:
            heapq.heappush(heap, (-(float(spectra[l][r[l]]) ** 2) / cost[l], l))
    return r


def msqrt(S, damp=0.01):
    S = S + damp * np.trace(S) / len(S) * np.eye(len(S))
    A = np.real(sla.sqrtm(S))
    A = (A + A.T) / 2
    return A, np.linalg.inv(A)


def fwd_record(layers, x):
    """Forward through Linear layers with ReLU between; returns output, layer inputs and pre-activations."""
    ins, pres = [], []
    for i, L in enumerate(layers):
        ins.append(x.detach())
        z = L(x)
        z.retain_grad()
        pres.append(z)
        x = F.relu(z) if i < len(layers) - 1 else z
    out = x.squeeze(-1) if x.shape[-1] == 1 else x
    return out, ins, pres


def start_stats(D, seed, nb=50):
    net = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed)
    nL = len(net.layers)
    G = [np.zeros(tuple(L.weight.shape)) for L in net.layers]
    Sh = [np.zeros((L.in_features, L.in_features)) for L in net.layers]
    Sg = [np.zeros((L.out_features, L.out_features)) for L in net.layers]
    n = 0
    bat = C.Batches(len(D['Xtr']), 64, 3000 + seed)
    for _ in range(nb):
        b = next(bat)
        net.zero_grad(set_to_none=True)
        out, ins, pres = fwd_record(net.layers, D['Xtr'][b])
        C.loss_fn(out, D['ytr'][b], D['n_out']).backward()
        B = len(b)
        for i, L in enumerate(net.layers):
            G[i] += L.weight.grad.double().numpy()
            h = ins[i].double().numpy()
            d = pres[i].grad.double().numpy() * B  # per-example gradient of that example's loss
            Sh[i] += h.T @ h
            Sg[i] += d.T @ d
        n += B
    return [g / nb for g in G], [s / n for s in Sh], [s / n for s in Sg]


class LoRA(torch.nn.Module):
    def __init__(self, W0, U, V, b, beta=False):
        super().__init__()
        self.W0 = [w.detach().clone() for w in W0]
        self.U = torch.nn.ParameterList([torch.nn.Parameter(torch.as_tensor(u, dtype=torch.float32).clone()) for u in U])
        self.V = torch.nn.ParameterList([torch.nn.Parameter(torch.as_tensor(v, dtype=torch.float32).clone()) for v in V])
        self.b = torch.nn.ParameterList([torch.nn.Parameter(torch.as_tensor(x, dtype=torch.float32).clone()) for x in b])
        self.beta = torch.nn.ParameterList([torch.nn.Parameter(torch.ones(())) for _ in W0]) if beta else None

    def forward(self, x):
        for i in range(len(self.W0)):
            w0 = self.W0[i] if self.beta is None else self.beta[i] * self.W0[i]
            x = F.linear(x, w0 + self.U[i] @ self.V[i], self.b[i])
            if i < len(self.W0) - 1:
                x = F.relu(x)
        return x.squeeze(-1) if x.shape[-1] == 1 else x


def train(model, D, bat, steps, lr):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    for _ in range(steps):
        b = next(bat)
        opt.zero_grad(set_to_none=True)
        C.loss_fn(model(D['Xtr'][b]), D['ytr'][b], D['n_out']).backward()
        opt.step()


def warm_up(D, seed, lr, wsteps):
    net = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed)
    W0 = [L.weight.detach().clone() for L in net.layers]
    Sh = [np.zeros((L.in_features, L.in_features)) for L in net.layers]
    Sg = [np.zeros((L.out_features, L.out_features)) for L in net.layers]
    n = 0
    start = int(0.7 * wsteps)
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    bat = C.Batches(len(D['Xtr']), 64, seed)
    for s in range(wsteps):
        b = next(bat)
        opt.zero_grad(set_to_none=True)
        out, ins, pres = fwd_record(net.layers, D['Xtr'][b])
        C.loss_fn(out, D['ytr'][b], D['n_out']).backward()
        if s >= start:
            for i in range(len(net.layers)):
                h = ins[i].double().numpy()
                d = pres[i].grad.double().numpy() * len(b)
                Sh[i] += h.T @ h
                Sg[i] += d.T @ d
            n += len(b)
        opt.step()
    return net, W0, [x / n for x in Sh], [x / n for x in Sg], bat


def build(arm, D, seed, beta, lr, steps):
    sh = shapes_of(D)
    budget = budget_of(D, beta)
    m0 = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed)
    W0 = [L.weight.detach().clone() for L in m0.layers]
    info = {}
    if arm == 'warm-proj':
        wsteps = int(round(0.1 * steps))
        net, W0w, Sh, Sg, bat = warm_up(D, seed, lr, wsteps)
        assert all(torch.equal(a, b) for a, b in zip(W0w, W0))
        Us, Vs, spectra, svds, mets = [], [], [], [], []
        for L, w0, sh_, sg_ in zip(net.layers, W0, Sh, Sg):
            dW = (L.weight.detach() - w0).double().numpy()
            if not np.isfinite(dW).all():
                raise FloatingPointError('warm-up diverged')
            A, Ai = msqrt(sh_)
            B, Bi = msqrt(sg_)
            P, S, Qh = np.linalg.svd(B @ dW @ A, full_matrices=False)
            spectra.append(S)
            svds.append((P, S, Qh))
            mets.append((A, Ai, B, Bi))
        ranks = greedy_pq(spectra, sh, budget)
        for r, (P, S, Qh), (A, Ai, B, Bi) in zip(ranks, svds, mets):
            q = np.sqrt(S[:r])
            Us.append(Bi @ (P[:, :r] * q))
            Vs.append((q[:, None] * Qh[:r]) @ Ai)
        info['factor_norms'] = [[round(float(np.linalg.norm(u)), 4), round(float(np.linalg.norm(v)), 4)] for u, v in zip(Us, Vs)]
        model = LoRA(W0, Us, Vs, [L.bias.detach() for L in net.layers])
        info.update(ranks=ranks, stored=sum(u.size + v.size for u, v in zip(Us, Vs)))
        return model, bat, steps - wsteps, info
    if arm in ('lora-u', 'lora-u-beta', 'lora-ginit'):
        ranks = uniform(D, budget)
    if arm in ('lora-galloc', 'lora-ginit', 'lora-gboth'):
        G, Sh, Sg = start_stats(D, seed)
        Ms, mets = [], []
        for g, s1, s2 in zip(G, Sh, Sg):
            A, Ai = msqrt(s1)
            B, _ = msqrt(s2)
            Ms.append(B @ g @ A)
            mets.append(Ai)
        info['G'], info['Ms'] = G, Ms
        if arm != 'lora-ginit':
            ranks = greedy_pq([np.linalg.svd(M, compute_uv=False) for M in Ms], sh, budget)
    if arm in ('lora-ginit', 'lora-gboth'):
        Vs = []
        for r, M, Ai in zip(ranks, Ms, mets):
            _, _, Qh = np.linalg.svd(M, full_matrices=False)
            V = Qh[:r] @ Ai
            V = V / np.linalg.norm(V, axis=1, keepdims=True) * math.sqrt(2.0)
            Vs.append(V)
    else:
        g = torch.Generator().manual_seed(50_000 + seed)
        Vs = []
        for r, (m, n) in zip(ranks, sh):
            bd = math.sqrt(6.0 / n)
            Vs.append(torch.empty(r, n).uniform_(-bd, bd, generator=g))
    Us = [np.zeros((m, r)) for r, (m, _) in zip(ranks, sh)]
    model = LoRA(W0, Us, Vs, [np.zeros(m) for m, _ in sh], beta=(arm == 'lora-u-beta'))
    info.update(ranks=ranks, stored=sum(r * (m + n) for r, (m, n) in zip(ranks, sh)) + (6 if arm == 'lora-u-beta' else 0),
                V=Vs)
    return model, C.Batches(len(D['Xtr']), 64, seed), steps, info


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    warnings.filterwarnings('ignore', message='Full backward hook is firing')
    import e7c_run as E  # only for comparing intermediate objects
    rows = []
    for f in ('e7c_final_primary_s0', 'e7c_final_primary_s1'):
        rows += C.read_jsonl(f)
    idx = {(r['task'], r['beta'], r['arm'], r['seed']): r for r in rows}
    fo = open(OUT, 'a', buffering=1)
    plan = [(t, 0.1, a, s) for t in ['digits10', 'planted', 'global']
            for a in ['lora-u', 'lora-u-beta', 'lora-galloc', 'lora-ginit', 'lora-gboth', 'warm-proj'] for s in (0, 7)]
    plan += [('planted', 0.05, 'lora-gboth', 3), ('global', 0.05, 'warm-proj', 3), ('digits10', 0.05, 'lora-galloc', 9)]
    for task, beta, arm, s in plan:
        o = idx[(task, beta, arm, s)]
        D = C.TASKS[task](s)
        t0 = time.time()
        row = dict(task=task, beta=beta, arm=arm, seed=s, lr=o['lr'], steps=o['steps'])
        model, bat, n, info = build(arm, D, s, beta, o['lr'], o['steps'])
        row.update(ranks=info['ranks'], stored=info['stored'], ranks_match=info['ranks'] == o['ranks'],
                   stored_match=info['stored'] == o['stored'])
        # compare intermediate objects with the builder's
        if arm in ('lora-galloc', 'lora-ginit', 'lora-gboth'):
            _, Gb, Shb, Sgb = E.start_stats(D, s)
            row['G_maxrel'] = max(float(np.abs(g - gb.numpy()).max() / np.abs(gb.numpy()).max()) for g, gb in zip(info['G'], Gb))
            met = [(E.sqrt_pair(a), E.sqrt_pair(b)) for a, b in zip(Shb, Sgb)]
            Mb = [B @ g @ A for g, ((A, _), (B, _)) in zip(Gb, met)]
            row['M_maxrel'] = max(float(np.abs(m - mb.numpy()).max() / np.abs(mb.numpy()).max()) for m, mb in zip(info['Ms'], Mb))
        if arm in ('lora-ginit', 'lora-gboth'):
            mb, _, _, ib = E.build(arm, D, s, beta, lr=o['lr'], steps=o['steps'])
            # singular vectors have a sign ambiguity: compare up to the sign of each row
            diffs = []
            for v, vb in zip(info['V'], mb.V):
                vb = vb.detach().double().numpy()
                sgn = np.sign((v * vb).sum(1, keepdims=True))
                diffs.append(float(np.abs(v * sgn - vb).max()))
            row['V_maxabs_diff_upto_sign'] = max(diffs)
            row['V_row_norms_ok'] = all(np.allclose(np.linalg.norm(v, axis=1), math.sqrt(2)) for v in info['V'])
        if arm == 'warm-proj':
            row['factor_norms'] = info['factor_norms']
            row['factor_norms_orig'] = o.get('factor_norms')
        train(model, D, bat, n, o['lr'])
        with torch.no_grad():
            va, vl = C.evaluate(model, D['Xva'], D['yva'], D['n_out'])
            te, tl = C.evaluate(model, D['Xte'], D['yte'], D['n_out'])
        row.update(val=va, test=te, orig_val=o['val'], orig_test=o['test'], test_equal=te == o['test'],
                   test_diff_pts=round(100 * (te - o['test']), 3), val_loss=vl, orig_val_loss=o['val_loss'],
                   wall_s=round(time.time() - t0, 2), t=time.strftime('%Y-%m-%dT%H:%M:%S'))
        fo.write(json.dumps(row) + '\n')
        fo.flush()
        print(task, beta, arm, s, 'ranks', row['ranks_match'], 'test', round(te, 4), round(o['test'], 4),
              {k: row[k] for k in row if k.endswith('maxrel') or k.startswith('V_')}, flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
