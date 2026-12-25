"""Review E7c round 2: independent reimplementation of the repair control arms lora-ufill and lora-ginit-fill
(and a V check of lora-gboth), written from SPEC_E7 E7c and the e7c_fill.py docstring.

Uses common.py only for data (TASKS), the seeded init (MLP), Batches, loss_fn and evaluate. Everything else is
mine: the uniform and fill ranks, the start statistics (no hooks: gradients of the pre-activations by autograd,
in float64 accumulation), the damped square roots (numpy eigh), the whitened SVD (numpy), the He-uniform V draw,
the LoRA forward and the SGD-with-momentum loop.

Records: indep_fill.jsonl (this folder): one row per final run (val, test, ranks, stored, the builder's test and
whether they are identical) and one row per V check (max abs difference to the builder's V up to row sign).
Usage (from this folder): indep_fill.py
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402

OUT = os.path.join(HERE, 'indep_fill.jsonl')


def shapes_of(D):
    d = [D['d_in']] + [64] * 5 + [D['n_out']]
    return [(d[i + 1], d[i]) for i in range(6)]  # (out m, in n)


def budget(D, beta):
    def wv(w):
        d = [D['d_in']] + [w] * 5 + [D['n_out']]
        return sum(d[i] * d[i + 1] for i in range(6))
    w = 1
    while wv(w + 1) <= beta * wv(64):
        w += 1
    return wv(w)


def ranks_uniform(sh, bud):
    best = None
    for k in range(1, 201):
        rho = round(0.005 * k, 3)
        rk = [max(1, round(rho * min(m, n))) for m, n in sh]
        if sum(r * (m + n) for r, (m, n) in zip(rk, sh)) <= bud:
            best = rk
    return best


def ranks_fill(sh, bud):
    rk = list(ranks_uniform(sh, bud))
    left = bud - sum(r * (m + n) for r, (m, n) in zip(rk, sh))
    while True:
        added = False
        for i, (m, n) in enumerate(sh):
            if rk[i] < min(m, n) and m + n <= left:
                rk[i] += 1
                left -= m + n
                added = True
        if not added:
            return rk


def greedy(sig, sh, bud):
    rk = [1] * len(sh)
    used = sum(m + n for m, n in sh)
    cand = sorted(((float(sig[l][k]) ** 2 / (m + n), l, k) for l, (m, n) in enumerate(sh) for k in range(1, min(m, n))),
                  reverse=True)
    for _, l, k in cand:
        m, n = sh[l]
        if k == rk[l] and used + m + n <= bud:
            rk[l] += 1
            used += m + n
    return rk


def start_stats(D, seed, nb=50):
    """At W0, 50 batches of Batches(n, 64, 3000 + seed): G_l (mean gradient of the batch-mean loss), S_h, S_g."""
    W0 = [L.weight.detach().clone() for L in C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed).layers]
    nL = len(W0)
    G = [np.zeros(tuple(w.shape)) for w in W0]
    Sh = [np.zeros((w.shape[1], w.shape[1])) for w in W0]
    Sg = [np.zeros((w.shape[0], w.shape[0])) for w in W0]
    cnt = 0
    bat = C.Batches(len(D['Xtr']), 64, 3000 + seed)
    for _ in range(nb):
        idx = next(bat)
        x, y = D['Xtr'][idx], D['ytr'][idx]
        Ws = [w.clone().requires_grad_(True) for w in W0]
        hs, zs, h = [], [], x
        for i in range(nL):
            hs.append(h)
            z = h @ Ws[i].T  # biases are 0 at the start
            zs.append(z)
            h = torch.relu(z) if i < nL - 1 else z
        out = h.squeeze(-1) if h.shape[-1] == 1 else h
        loss = C.loss_fn(out, y, D['n_out'])
        gz = torch.autograd.grad(loss, zs + Ws)
        B = x.shape[0]
        for i in range(nL):
            dz = gz[i].detach().double().numpy() * B
            hh = hs[i].detach().double().numpy()
            Sg[i] += dz.T @ dz
            Sh[i] += hh.T @ hh
            G[i] += gz[nL + i].detach().double().numpy()
        cnt += B
    return W0, [g / nb for g in G], [s / cnt for s in Sh], [s / cnt for s in Sg]


def sqrt_damped(S):
    S = S + 0.01 * np.mean(np.diag(S)) * np.eye(len(S))
    e, V = np.linalg.eigh(S)
    e = np.clip(e, 1e-12, None)
    return (V * np.sqrt(e)) @ V.T, (V / np.sqrt(e)) @ V.T


def grad_dirs(G, Sh, Sg):
    Ms, Ais = [], []
    for g, sh, sg in zip(G, Sh, Sg):
        A, Ai = sqrt_damped(sh)
        Bm, _ = sqrt_damped(sg)
        Ms.append(Bm @ g @ A)
        Ais.append(Ai)
    return Ms, Ais


def V_from(Ms, Ais, rk):
    Vs = []
    for M, Ai, r in zip(Ms, Ais, rk):
        _, _, Vh = np.linalg.svd(M, full_matrices=False)
        V = Vh[:r] @ Ai
        V = V / np.linalg.norm(V, axis=1, keepdims=True) * math.sqrt(2.0)
        Vs.append(torch.tensor(V, dtype=torch.float32))
    return Vs


def V_he(rk, sh, seed):
    g = torch.Generator().manual_seed(50_000 + seed)
    return [torch.empty(r, n).uniform_(-math.sqrt(6.0 / n), math.sqrt(6.0 / n), generator=g) for r, (m, n) in zip(rk, sh)]


def train(D, W0, Vs, seed, lr, steps):
    Us = [torch.zeros(w.shape[0], v.shape[0], requires_grad=True) for w, v in zip(W0, Vs)]
    Vs = [v.clone().requires_grad_(True) for v in Vs]
    bs = [torch.zeros(w.shape[0], requires_grad=True) for w in W0]
    params = Us + Vs + bs  # momentum buffers per parameter; the order does not change the per-parameter update
    buf = [None] * len(params)

    def fwd(x):
        h = x
        for i, w0 in enumerate(W0):
            h = Fn.linear(h, w0 + Us[i] @ Vs[i], bs[i])
            if i < len(W0) - 1:
                h = torch.relu(h)
        return h.squeeze(-1) if h.shape[-1] == 1 else h

    bat = C.Batches(len(D['Xtr']), 64, seed)
    for _ in range(steps):
        idx = next(bat)
        for p in params:
            p.grad = None
        C.loss_fn(fwd(D['Xtr'][idx]), D['ytr'][idx], D['n_out']).backward()
        with torch.no_grad():
            for j, p in enumerate(params):
                g = p.grad
                buf[j] = g.clone() if buf[j] is None else buf[j].mul_(0.9).add_(g)
                p.add_(buf[j], alpha=-lr)
    with torch.no_grad():
        class Wrap(torch.nn.Module):
            def forward(self, x):
                return fwd(x)
        m = Wrap()
        return C.evaluate(m, D['Xva'], D['yva'], D['n_out']), C.evaluate(m, D['Xte'], D['yte'], D['n_out'])


def builder_rows():
    rows = {}
    for f in ('e7c_fill_final_s0', 'e7c_fill_final_s1', 'e7c_final_primary_s0', 'e7c_final_primary_s1'):
        for r in C.read_jsonl(f):
            rows[(r['task'], r['beta'], r['arm'], r['seed'])] = r
    return rows


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    import warnings
    warnings.filterwarnings('ignore', message='Full backward hook is firing')
    import e7c_fill as BF  # builder's code: only to compare V (no training through it here)
    import e7c_run as BE
    R = builder_rows()
    f = open(OUT, 'a', buffering=1)
    # 1. fill ranks for every task and beta
    for t in ['digits10', 'planted', 'global']:
        D = C.TASKS[t](0)
        sh = shapes_of(D)
        for b in (0.05, 0.1):
            bud = budget(D, b)
            rk = ranks_fill(sh, bud)
            rec = [r for k, r in R.items() if k[0] == t and k[1] == b and k[2] == 'lora-ufill']
            ok = all(r['ranks'] == rk and r['stored'] == sum(x * (m + n) for x, (m, n) in zip(rk, sh)) and r['budget'] == bud for r in rec)
            f.write(json.dumps(dict(kind='fill_ranks', task=t, beta=b, budget=bud, ranks=rk, identical=ok, n_rows=len(rec))) + '\n')
            print('fill ranks', t, b, rk, ok, flush=True)
    # 2. V checks and finals
    plan = [(t, 0.1, s) for t in ['digits10', 'planted', 'global'] for s in (0, 8)] + \
           [(t, 0.05, 8) for t in ['digits10', 'planted', 'global']]
    for t, b, s in plan:
        D = C.TASKS[t](s)
        sh = shapes_of(D)
        bud = budget(D, b)
        W0, G, Sh, Sg = start_stats(D, s)
        Ms, Ais = grad_dirs(G, Sh, Sg)
        rk_fill = ranks_fill(sh, bud)
        # V check: lora-ginit-fill and lora-gboth against the builder's construction
        net_b, _, _ = BF.make('lora-ginit-fill', D, s, b, None, None)
        mine = V_from(Ms, Ais, rk_fill)
        dv = max(float(torch.minimum((vb.detach() - vm).abs().amax(1), (vb.detach() + vm).abs().amax(1)).max())
                 for vb, vm in zip(net_b.V, mine))
        gb_rk = greedy([np.linalg.svd(M, compute_uv=False) for M in Ms], sh, bud)
        net_g, _, _, info_g = BE.build('lora-gboth', D, s, b, lr=0.01, steps=4000)
        dvg = max(float(torch.minimum((vb.detach() - vm).abs().amax(1), (vb.detach() + vm).abs().amax(1)).max())
                  for vb, vm in zip(net_g.V, V_from(Ms, Ais, gb_rk)))
        u0 = all(float(u.abs().max()) == 0 for u in list(net_b.U) + list(net_g.U))
        f.write(json.dumps(dict(kind='V_check', task=t, beta=b, seed=s, ginit_fill_max_abs_diff_upto_sign=dv,
                                gboth_ranks_mine=gb_rk, gboth_ranks_builder=info_g['ranks'], gboth_ranks_same=gb_rk == info_g['ranks'],
                                gboth_max_abs_diff_upto_sign=dvg, U_zero_at_start=u0,
                                row_norms=[round(float(x), 6) for v in mine for x in v.norm(dim=1)][:4])) + '\n')
        print('V check', t, b, s, f'ginit-fill {dv:.2e}', f'gboth {dvg:.2e}', 'ranks same', gb_rk == info_g['ranks'], flush=True)
        for arm in ('lora-ufill', 'lora-ginit-fill'):
            br = R[(t, b, arm, s)]
            Vs = V_he(rk_fill, sh, s) if arm == 'lora-ufill' else mine
            t0 = time.time()
            (va, vl), (te, tl) = train(D, W0, Vs, s, br['lr'], br['steps'])
            f.write(json.dumps(dict(kind='final', task=t, beta=b, arm=arm, seed=s, lr=br['lr'], steps=br['steps'], ranks=rk_fill,
                                    val=va, val_loss=vl, test=te, test_loss=tl, builder_val=br['val'], builder_test=br['test'],
                                    identical=(va == br['val'] and te == br['test'] and tl == br['test_loss']),
                                    test_diff_points=100 * (te - br['test']), wall_s=round(time.time() - t0, 2))) + '\n')
            print('final', t, b, arm, s, te, br['test'], te == br['test'], flush=True)
    f.close()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
