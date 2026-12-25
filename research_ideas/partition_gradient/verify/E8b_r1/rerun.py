"""Review round 1 of E8b: rerun from scratch with my own reimplementation of the E8b arms.

Shared, frozen test bed only: common.py (data, MLP, evaluate) and e6c_kfac.train_record / picked_recipes (the base
nets and their K-FAC moments, as SPEC_E8 prescribes). Everything else is written here from SPEC_E8 section E8b,
without importing e7b_lib, e8b_lib, e7b_posthoc or e8b_run:
- K-FAC square roots (damping 0.01 x mean diagonal), checked equal to e6c_kfac.sqrt_pair;
- whitened SVD of B dW A and balanced factors u_k = B^-1 p_k sqrt(s_k), v_k = sqrt(s_k) q_k^T A^-1, rescaled to
  equal norms;
- b-bit symmetric per-vector quantiser, qmax = 2^(b-1) - 1;
- the refit V = (Uq^T G Uq + eps I)^-1 Uq^T G dW, eps = 1e-8 tr(Uq^T G Uq) / r, G = B^T B;
- error tables E_l(r, b) after quantisation (plain and refit);
- byte function ceil(m b / 8) + ceil(n b / 8) + 8, budget floor(beta 4 sum m n), seed 8 bytes, biases in 'all';
- greedy by sigma^2 / cost with E7b's rank-1 floor; an exact DP written as an exact-cost knapsack;
- evaluation of W_0 + Uq Vq (float32 net, trained biases) on val (and test for final seeds).
Also recorded per net: the refit before quantising V against a direct least-squares solve that keeps A
(vec form, Kronecker product), and my own count of the cells where the refit is worse than the original V.

Run: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python ../verify/E8b_r1/rerun.py <tune|final> [task] [seeds]
Output: verify/E8b_r1/rerun_<part>.jsonl (append-only), printed progress.
"""
import copy
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402
from e6c_kfac import picked_recipes, sqrt_pair, train_record  # noqa: E402

CODE = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:16]
BITS = [2, 3, 4, 8]
BETAS = [1 / 32, 0.05, 0.1]
BN = {1 / 32: '1/32', 0.05: '0.05', 0.1: '0.1'}
ARMS = [f'q{b}' for b in BITS] + [f'q{b}-refit' for b in BITS] + ['qmix', 'qmix-refit']
MODES = {'weights': False, 'all': True}


class Writer:
    def __init__(self, path):
        self.f = open(path, 'a', buffering=1)

    def write(self, **row):
        row.setdefault('code', CODE)
        row.setdefault('t', time.strftime('%Y-%m-%dT%H:%M:%S'))
        self.f.write(json.dumps(row) + '\n')
        self.f.flush()
        os.fsync(self.f.fileno())


# ----------------------------------------------------------------------------- my reimplementation

def my_sqrt(S, damp=0.01):
    S2 = S + damp * torch.diagonal(S).mean() * torch.eye(S.shape[0], dtype=S.dtype)
    e, V = torch.linalg.eigh(S2)
    e = e.clamp_min(1e-12)
    return (V * e.sqrt()) @ V.T, (V * e.rsqrt()) @ V.T


def my_factors(svd, r):
    P, S, Qh, Bi, Ai = svd
    s = S[:r].sqrt()
    U = P[:, :r] * s
    V = s[:, None] * Qh[:r]
    U = Bi @ U
    V = V @ Ai
    if r > 0:
        nu, nv = U.norm(dim=0), V.norm(dim=1)
        c = torch.where((nu > 0) & (nv > 0), (nv / nu.clamp_min(1e-300)).sqrt(), torch.ones_like(nu))
        U = U * c
        V = V / c[:, None]
    return U, V


def my_q(v, b):
    qmax = 2 ** (b - 1) - 1
    amax = float(v.abs().max())
    if amax == 0.0:
        return v.clone()
    sc = amax / qmax
    return torch.clamp(torch.round(v / sc), -qmax, qmax) * sc


def q_cols(U, b):
    out = U.clone()
    for k in range(U.shape[1]):
        out[:, k] = my_q(U[:, k], b)
    return out


def q_rows(V, b):
    out = V.clone()
    for k in range(V.shape[0]):
        out[k, :] = my_q(V[k, :], b)
    return out


def my_refit(Uq, G, dW):
    r = Uq.shape[1]
    H = Uq.T @ G @ Uq
    eps = 1e-8 * float(torch.trace(H)) / r
    return torch.linalg.solve(H + eps * torch.eye(r, dtype=H.dtype), Uq.T @ G @ dW)


def kerr(B, A, R):
    return float(((B @ R) @ A).pow(2).sum())


def cbytes(m, n, b):
    return -(-m * b // 8) + -(-n * b // 8) + 8


def budget_of(shapes, beta):
    return int(math.floor(beta * 4 * sum(m * n for m, n in shapes) + 1e-9))


def bias_of(shapes):
    return 4 * sum(m for m, _ in shapes)


def my_greedy(spectra, costs, caps, avail):
    L = len(costs)
    r = [1] * L if sum(costs) <= avail else [0] * L
    used = sum(c * x for c, x in zip(costs, r))
    items = sorted((-(float(spectra[l][k]) ** 2) / costs[l], l, k) for l in range(L) for k in range(r[l], caps[l]))
    for _, l, k in items:
        if k == r[l] and used + costs[l] <= avail:
            r[l] += 1
            used += costs[l]
    return r, used


def my_dp(options, avail):
    F = np.full(avail + 1, math.inf)
    F[0] = 0.0
    back = []
    for opts in options:
        G = np.full(avail + 1, math.inf)
        arg = np.full(avail + 1, -1, dtype=np.int64)
        for i, (c, e, _) in enumerate(opts):
            if c > avail:
                continue
            cand = np.full(avail + 1, math.inf)
            cand[c:] = F[:avail + 1 - c] + e
            upd = cand < G
            G[upd] = cand[upd]
            arg[upd] = i
        back.append(arg)
        F = G
    c = int(np.argmin(F))
    tot = float(F[c])
    idx = [0] * len(options)
    for l in reversed(range(len(options))):
        i = int(back[l][c])
        idx[l] = i
        c -= options[l][i][0]
    return idx, tot


class MyNet:
    def __init__(self, task, seed):
        self.task, self.seed = task, seed
        self.D = C.TASKS[task](seed)
        lr, steps, _ = picked_recipes()[task]
        t0 = time.time()
        m, W0, Sh, Sg = train_record(self.D, [64] * 5, lr, steps, seed)
        self.train_s = time.time() - t0
        self.m = m
        self.shell = copy.deepcopy(m)
        self.shapes = [tuple(L.weight.shape) for L in m.layers]
        self.W0 = [w.double().clone() for w in W0]
        self.dW = [L.weight.detach().double() - w0 for L, w0 in zip(m.layers, self.W0)]
        self.bias = [L.bias.detach().clone() for L in m.layers]
        self.AB = []
        self.sqrt_equal = True
        for sh, sg in zip(Sh, Sg):
            A, Ai = my_sqrt(sh)
            B, Bi = my_sqrt(sg)
            ra, rb = sqrt_pair(sh), sqrt_pair(sg)
            self.sqrt_equal &= all(torch.equal(x, y) for x, y in zip((A, Ai, B, Bi), (*ra, *rb)))
            self.AB.append((A, Ai, B, Bi))
        self.svd = []
        for l in range(len(self.shapes)):
            A, Ai, B, Bi = self.AB[l]
            M = (B @ self.dW[l]) @ A
            P, S, Qh = torch.linalg.svd(M, full_matrices=False)
            self.svd.append((P, S, Qh, Bi, Ai))

    def tables(self):
        """plain[l][b][r], refit[l][b][r]; my own refit-monotonicity count with the violating cells."""
        self.plain, self.refit, self.viol = [], [], []
        npairs = 0
        for l, (m, n) in enumerate(self.shapes):
            A, Ai, B, Bi = self.AB[l]
            G = B.T @ B
            dW = self.dW[l]
            e0 = kerr(B, A, dW)
            P, S, Qh, _, _ = self.svd[l]
            pl = {b: [e0] for b in BITS}
            rf = {b: [e0] for b in BITS}
            for r in range(1, len(S) + 1):
                U, V = my_factors(self.svd[l], r)
                for b in BITS:
                    Uq = q_cols(U, b)
                    pl[b].append(kerr(B, A, dW - Uq @ q_rows(V, b)))
                    Vr = my_refit(Uq, G, dW)
                    rf[b].append(kerr(B, A, dW - Uq @ q_rows(Vr, b)))
                    pp, pr = kerr(B, A, dW - Uq @ V), kerr(B, A, dW - Uq @ Vr)
                    npairs += 1
                    if pr > pp * (1 + 1e-9) + 1e-300:
                        self.viol.append((l, r, b, pp / e0, pr / e0))
            self.plain.append(pl)
            self.refit.append(rf)
        self.npairs = npairs

    def layer_w(self, l, r, b, refit):
        if r == 0:
            return self.W0[l].clone(), 0.0
        A, Ai, B, Bi = self.AB[l]
        U, V = my_factors(self.svd[l], r)
        Uq = q_cols(U, b)
        if refit:
            Vq = q_rows(my_refit(Uq, B.T @ B, self.dW[l]), b)
        else:
            Vq = q_rows(V, b)
        return self.W0[l] + Uq @ Vq, kerr(B, A, self.dW[l] - Uq @ Vq)

    def evaluate(self, Ws, test):
        with torch.no_grad():
            for L, W, bb in zip(self.shell.layers, Ws, self.bias):
                L.weight.copy_(W.float())
                L.bias.copy_(bb)
        va = C.evaluate(self.shell, self.D['Xva'], self.D['yva'], self.D['n_out'])[0]
        te = C.evaluate(self.shell, self.D['Xte'], self.D['yte'], self.D['n_out'])[0] if test else None
        return va, te

    def kron_check(self, l, r, b):
        """Refit (before V is quantised) against an independent least-squares solve that keeps A:
        min_V |B (dW - Uq V) A|_F, vec form: vec(B Uq V A) = (A^T kron B Uq) vec(V)."""
        A, Ai, B, Bi = self.AB[l]
        U, V = my_factors(self.svd[l], r)
        Uq = q_cols(U, b)
        Vr = my_refit(Uq, B.T @ B, self.dW[l])
        Kmat = torch.kron(A.T.contiguous(), B @ Uq)
        rhs = ((B @ self.dW[l]) @ A).T.reshape(-1)  # column-major vec
        sol = torch.linalg.lstsq(Kmat, rhs).solution
        Vk = sol.reshape(self.shapes[l][1], r).T  # vec(V) column-major -> V (r x n)
        rel = float((Vr - Vk).abs().max() / Vk.abs().max())
        ok_ = kerr(B, A, self.dW[l] - Uq @ Vk)
        oc = kerr(B, A, self.dW[l] - Uq @ Vr)
        return dict(layer=l, r=r, b=b, V_max_rel_diff=rel, obj_refit=oc, obj_kron=ok_,
                    obj_rel_diff=abs(oc - ok_) / ok_)


def run_net(task, seed, phase, w):
    t0 = time.time()
    net = MyNet(task, seed)
    test = phase == 'final'
    va, te = net.evaluate([L.weight.detach().double() for L in net.m.layers], test)
    w.write(kind='full', phase=phase, task=task, seed=seed, val=va, test=te, sqrt_equal=bool(net.sqrt_equal),
            train_s=round(net.train_s, 2))
    net.tables()
    w.write(kind='tables', phase=phase, task=task, seed=seed, shapes=net.shapes,
            spectra=[[float(x) for x in s[1]] for s in net.svd],
            plain=[{str(b): t[b] for b in BITS} for t in net.plain],
            refit=[{str(b): t[b] for b in BITS} for t in net.refit])
    w.write(kind='refit_mono', phase=phase, task=task, seed=seed, n_pairs=net.npairs, violations=len(net.viol),
            cells=[list(v) for v in net.viol])
    for (l, r, b) in [(1, 8, 3), (0, 4, 2), (len(net.shapes) - 1, 1, 3)]:
        w.write(kind='kron_check', phase=phase, task=task, seed=seed, **net.kron_check(l, r, b))
    caps = [min(m, n) for m, n in net.shapes]
    for mode, cb in MODES.items():
        for beta in BETAS:
            budget = budget_of(net.shapes, beta)
            bias = bias_of(net.shapes) if cb else 0
            avail = budget - 8 - bias
            for arm in ARMS:
                refit = arm.endswith('-refit')
                tabs = net.refit if refit else net.plain
                if arm.startswith('qmix'):
                    opts = []
                    for (m, n), t in zip(net.shapes, tabs):
                        o = [(0, t[2][0], (0, None))]
                        for b in BITS:
                            for r in range(1, len(t[b])):
                                o.append((r * cbytes(m, n, b), t[b][r], (r, b)))
                        opts.append(o)
                    idx, pe = my_dp(opts, avail)
                    ranks = [opts[l][i][2][0] for l, i in enumerate(idx)]
                    bits = [opts[l][i][2][1] for l, i in enumerate(idx)]
                else:
                    b = int(arm[1:].split('-')[0])
                    ranks, _ = my_greedy([s[1] for s in net.svd], [cbytes(m, n, b) for m, n in net.shapes], caps,
                                         avail)
                    bits = [b if r > 0 else None for r in ranks]
                    pe = sum(t[2][0] if r == 0 else t[b][r] for t, r in zip(tabs, ranks))
                fbytes = sum(r * cbytes(m, n, bb) for r, bb, (m, n) in zip(ranks, bits, net.shapes) if r > 0)
                Ws, errs = [], []
                for l, (r, bb) in enumerate(zip(ranks, bits)):
                    W_, e_ = net.layer_w(l, r, bb, refit)
                    Ws.append(W_)
                    errs.append(e_ if r > 0 else tabs[l][2][0])
                va, te = net.evaluate(Ws, test)
                w.write(kind='arm', phase=phase, task=task, seed=seed, mode=mode, beta=beta, beta_name=BN[beta],
                        arm=arm, ranks=ranks, bits=bits, factor_bytes=fbytes, bytes=8 + fbytes + bias, budget=budget,
                        budget_ok=8 + fbytes + bias <= budget, pred_E=pe, built_E=float(sum(errs)), val=va, test=te)
    print(task, seed, phase, 'done', round(time.time() - t0, 1), 's', flush=True)


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    part = argv[1]
    tasks = [argv[2]] if argc > 2 and argv[2] != 'all' else ['digits10', 'planted', 'global']
    if argc > 3:
        seeds = [int(x) for x in argv[3].split(',')]
    else:
        seeds = [100, 101, 102] if part == 'tune' else list(range(10))
    w = Writer(os.path.join(HERE, f'rerun_{part}.jsonl'))
    print('code', CODE, 'part', part, 'tasks', tasks, 'seeds', seeds, flush=True)
    for task in tasks:
        for s in seeds:
            run_net(task, s, part, w)
    print('EXIT 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
