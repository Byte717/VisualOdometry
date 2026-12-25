"""E7b (SPEC_E7.md): byte accounting, per-vector quantisation, allocators and factor construction.

Library module, shared by e7b_posthoc.py, e7b_small.py, e7b_test_bytes.py and e7b_analyze.py.

Conventions
- A weight matrix is m x n (out x in), as in torch's nn.Linear.
- A low-rank component k of a layer is a pair of vectors u_k (length m) and v_k (length n); the stored
  update is sum_k u_k v_k^T = U V with U = [u_1 .. u_r] (m x r) and V (r x n).
- Bytes are counted for weights only; biases are stored in full (fp32) in every arm and reported
  separately (bias_bytes).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED_BYTES = 8
BETAS = [1 / 32, 0.05, 0.1, 0.2]
BETA_NAMES = {1 / 32: '1/32', 0.05: '0.05', 0.1: '0.1', 0.2: '0.2'}


# ----------------------------------------------------------------------------- byte accounting

def dense_weight_values(shapes):
    return sum(m * n for m, n in shapes)


def budget_bytes(shapes, beta):
    """Budget = beta x (4 x sum_l m_l n_l) bytes, floored to whole bytes."""
    return int(math.floor(beta * 4 * dense_weight_values(shapes) + 1e-9))


def lowrank_component_bytes(m, n, prec):
    """Bytes of one low-rank component (u of length m, v of length n).

    fp32: 4 (m + n). int8: (m + n) values of 1 byte + 2 fp32 scales (8 bytes).
    int4: each vector packed two values per byte, ceil(m / 2) + ceil(n / 2), + 8 bytes of scales.
    """
    if prec == 'fp32':
        return 4 * (m + n)
    if prec == 'int8':
        return (m + n) + 8
    if prec == 'int4':
        return math.ceil(m / 2) + math.ceil(n / 2) + 8
    raise ValueError(prec)


def index_bits(m, n):
    return int(math.ceil(math.log2(m * n))) if m * n > 1 else 0


def sparse_layer_bytes(m, n, k):
    """k kept fp32 entries in an m x n layer: 4k value bytes + min(bitmap, coordinate list) index bytes."""
    if k == 0:
        return 0
    bitmap = math.ceil(m * n / 8)
    coords = math.ceil(k * index_bits(m, n) / 8)
    return 4 * k + min(bitmap, coords)


def sign_layer_bytes(m, n):
    """1 bit per entry + one fp32 scale."""
    return math.ceil(m * n / 8) + 4


def bias_bytes(shapes):
    return 4 * sum(m for m, _ in shapes)


def mlp_shapes(d_in, widths, n_out):
    d = [d_in] + list(widths) + [n_out]
    return [(b, a) for a, b in zip(d[:-1], d[1:])]  # (out, in)


def small_dense_width(d_in, n_out, budget, depth=5):
    """Largest equal width w with 4 x (weight values) <= budget (fp32)."""
    w = 0
    while 4 * dense_weight_values(mlp_shapes(d_in, [w + 1] * depth, n_out)) <= budget:
        w += 1
    return w


def small_dense_q8_bytes(d_in, n_out, w, depth=5):
    shapes = mlp_shapes(d_in, [w] * depth, n_out)
    return dense_weight_values(shapes) + 4 * sum(m for m, _ in shapes)  # 1 byte per value + one fp32 scale per row


def small_dense_q8_width(d_in, n_out, budget, depth=5):
    w = 0
    while small_dense_q8_bytes(d_in, n_out, w + 1, depth) <= budget:
        w += 1
    return w


# ----------------------------------------------------------------------------- quantisation

def quantise_vec(v, bits):
    """Symmetric per-vector quantisation; returns the dequantised vector, the integer codes and the scale."""
    qmax = {8: 127, 4: 7}[bits]
    amax = float(v.abs().max())
    if amax == 0.0:
        return v.clone(), torch.zeros_like(v), 0.0
    scale = amax / qmax
    q = torch.clamp(torch.round(v / scale), -qmax, qmax)
    return q * scale, q, scale


def quantise_factors(U, V, bits):
    """Quantise each column u_k of U and each row v_k of V with its own scale (dequantised result)."""
    Uq, Vq = U.clone(), V.clone()
    for k in range(U.shape[1]):
        Uq[:, k] = quantise_vec(U[:, k], bits)[0]
        Vq[k, :] = quantise_vec(V[k, :], bits)[0]
    return Uq, Vq


def quantise_rows(W, bits=8):
    Wq = W.clone()
    for i in range(W.shape[0]):
        Wq[i] = quantise_vec(W[i], bits)[0]
    return Wq


# ----------------------------------------------------------------------------- factors

def whitened_svd(X, A=None, Ai=None, B=None, Bi=None):
    """SVD of M = B X A (B, A optional = identity). Returns (P, S, Qh) of M and the back-maps (Bi, Ai)."""
    M = X
    if B is not None:
        M = B @ M
    if A is not None:
        M = M @ A
    P, S, Qh = torch.linalg.svd(M, full_matrices=False)
    return P, S, Qh


def factors_from_svd(P, S, Qh, r, Bi=None, Ai=None, balance=True):
    """u_k = B^-1 p_k sqrt(sigma_k) (columns of U), v_k = sqrt(sigma_k) q_k^T A^-1 (rows of V).

    balance=True (used everywhere in E7b) then rescales each pair to equal norms, u_k c_k and v_k / c_k with
    c_k = sqrt(|v_k| / |u_k|). The product u_k v_k^T is unchanged and symmetric per-vector quantisation is
    invariant to the rescaling (up to float rounding); it only matters for recovery tuning, where the
    unbalanced split (|u| ~ 1e2, |v| ~ 1e-3, because S_g ~ 1e-9 at the end of training) makes SGD diverge."""
    s = S[:r].sqrt()
    U = P[:, :r] * s
    V = s[:, None] * Qh[:r]
    if Bi is not None:
        U = Bi @ U
    if Ai is not None:
        V = V @ Ai
    if balance and r > 0:
        nu, nv = U.norm(dim=0), V.norm(dim=1)
        c = torch.where((nu > 0) & (nv > 0), (nv / nu.clamp_min(1e-300)).sqrt(), torch.ones_like(nu))
        U = U * c
        V = V / c[:, None]
    return U, V


# ----------------------------------------------------------------------------- allocators

def greedy(spectra, costs, caps, budget):
    """E6d's greedy rule with byte costs.

    One global list of components (layer l, index k) ordered by sigma_k^2 / cost_l; a component is taken
    if it is the next one of its layer and it fits. Every layer starts at rank 1 if all rank-1 components
    fit together; otherwise every layer starts at rank 0 (all components compete). Returns (ranks, used).
    """
    L = len(costs)
    if sum(costs) <= budget:
        r = [1] * L
    else:
        r = [0] * L
    used = sum(c * x for c, x in zip(costs, r))
    cand = sorted(((-(float(spectra[l][k]) ** 2) / costs[l], l, k)
                   for l in range(L) for k in range(r[l], caps[l])))
    for _, l, k in cand:
        if k == r[l] and used + costs[l] <= budget:
            r[l] += 1
            used += costs[l]
    return r, used


def loss_greedy(loss_of, costs, caps, budget):
    """Loss-greedy allocation: start at rank 1 per layer (rank 0 if the rank-1 floor does not fit); at each
    step try the next component of every layer that still fits and take the largest calibration-loss
    decrease per byte (even if no trial lowers the loss); stop when no component fits.

    loss_of(ranks) -> float. Returns (ranks, used, n_loss_evals, trace of (layer, loss)).
    """
    L = len(costs)
    r = [1] * L if sum(costs) <= budget else [0] * L
    used = sum(c * x for c, x in zip(costs, r))
    cur = loss_of(r)
    n_eval = 1
    trace = []
    while True:
        best = None
        for l in range(L):
            if r[l] < caps[l] and used + costs[l] <= budget:
                r2 = list(r)
                r2[l] += 1
                lo = loss_of(r2)
                n_eval += 1
                gain = (cur - lo) / costs[l]
                if best is None or gain > best[0]:
                    best = (gain, l, lo)
        if best is None:
            return r, used, n_eval, trace
        _, l, lo = best
        r[l] += 1
        used += costs[l]
        cur = lo
        trace.append((l, lo))


def sparse_select(scores, shapes, budget):
    """Keep the entries with the largest score under one global threshold so that
    sum_l sparse_layer_bytes(m_l, n_l, k_l) <= budget. Bisection on the number K of kept entries
    (bytes are non-decreasing in K). Returns (masks, ks, used, threshold)."""
    flat = np.concatenate([s.reshape(-1).cpu().numpy() for s in scores])
    lay = np.concatenate([np.full(s.numel(), l) for l, s in enumerate(scores)])
    order = np.argsort(-flat, kind='stable')
    lay_sorted = lay[order]
    L = len(shapes)
    onehot = np.zeros((len(flat) + 1, L), dtype=np.int64)
    onehot[np.arange(1, len(flat) + 1), lay_sorted] = 1
    cum = np.cumsum(onehot, axis=0)  # cum[K, l] = number of the top-K entries in layer l

    def nbytes(K):
        return sum(sparse_layer_bytes(m, n, int(cum[K, l])) for l, (m, n) in enumerate(shapes))

    lo, hi = 0, len(flat)  # nbytes(0) = 0 <= budget
    if nbytes(hi) <= budget:
        lo = hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if nbytes(mid) <= budget:
            lo = mid
        else:
            hi = mid
    K = lo
    keep = np.zeros(len(flat), dtype=bool)
    keep[order[:K]] = True
    masks, off = [], 0
    for s in scores:
        masks.append(torch.as_tensor(keep[off:off + s.numel()].reshape(s.shape)))
        off += s.numel()
    thr = float(flat[order[K - 1]]) if K > 0 else float('inf')
    return masks, [int(cum[K, l]) for l in range(L)], nbytes(K), thr


# ----------------------------------------------------------------------------- models

def set_and_eval(shell, Ws, bs, D, C, test):
    """Copy float64 weights / biases into an MLP shell (float32) and evaluate on val (and test)."""
    with torch.no_grad():
        for L, W, b in zip(shell.layers, Ws, bs):
            L.weight.copy_(W.float())
            L.bias.copy_(b.float())
    va = C.evaluate(shell, D['Xva'], D['yva'], D['n_out'])[0]
    te = C.evaluate(shell, D['Xte'], D['yte'], D['n_out'])[0] if test else None
    return va, te


def calib_loss(Ws, bs, X, y, n_out, C):
    with torch.no_grad():
        h = X
        n = len(Ws)
        for i, (W, b) in enumerate(zip(Ws, bs)):
            h = F.linear(h, W.float(), b.float())
            if i < n - 1:
                h = F.relu(h)
        out = h.squeeze(-1) if h.shape[-1] == 1 else h
        return float(C.loss_fn(out, y, n_out))


class FactorNet(nn.Module):
    """W_l = base_l + U_l V_l (base_l = W_0,l for seed arms, 0 for kfac-W arms); biases trainable.

    float64 parameters, so that the step-0 weights equal the post-hoc weights exactly. Layers with rank 0
    keep W_l = base_l (frozen). `bits` (8 or 4): factors are re-quantised per vector when weights are read
    for evaluation."""

    def __init__(self, bases, Us, Vs, biases, bits=None):
        super().__init__()
        self.bases = [b.double().clone() for b in bases]
        self.U = nn.ParameterList()
        self.V = nn.ParameterList()
        self.idx = []
        for U, V in zip(Us, Vs):
            if U is None or U.shape[1] == 0:
                self.idx.append(None)
            else:
                self.U.append(nn.Parameter(U.double().clone()))
                self.V.append(nn.Parameter(V.double().clone()))
                self.idx.append(len(self.U) - 1)
        self.b = nn.ParameterList(nn.Parameter(b.double().clone()) for b in biases)
        self.bits = bits

    def weight(self, i, quant=False):
        j = self.idx[i]
        if j is None:
            return self.bases[i]
        U, V = self.U[j], self.V[j]
        if quant and self.bits is not None:
            U, V = quantise_factors(U.detach(), V.detach(), self.bits)
        return self.bases[i] + U @ V

    def forward(self, x):
        h = x.double()
        n = len(self.bases)
        for i in range(n):
            h = F.linear(h, self.weight(i), self.b[i])
            if i < n - 1:
                h = F.relu(h)
        out = h.float()
        return out.squeeze(-1) if out.shape[-1] == 1 else out

    @torch.no_grad()
    def eval_weights(self):
        return [self.weight(i, quant=True).detach() for i in range(len(self.bases))], [b.detach() for b in self.b]


class LoRAScratch(nn.Module):
    """Frozen seeded W_0 + trainable fp32 U V of one uniform rank r; U = 0, V He-uniform (bound sqrt(6 / n)).
    A layer where r (m + n) >= m n is stored and trained in full instead (cheaper). Biases trainable."""

    def __init__(self, C, D, r, seed, widths=(64,) * 5):
        super().__init__()
        base = C.MLP(D['d_in'], list(widths), D['n_out'], seed=seed)
        g = torch.Generator().manual_seed(seed + 777)
        self.W0 = []
        self.U, self.V, self.Wfull = nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
        self.b = nn.ParameterList()
        self.kind = []
        for L in base.layers:
            m, n = L.weight.shape
            self.b.append(nn.Parameter(L.bias.detach().clone()))
            rl = min(r, min(m, n))
            if rl * (m + n) < m * n:
                self.W0.append(L.weight.detach().clone())
                self.U.append(nn.Parameter(torch.zeros(m, rl)))
                bound = math.sqrt(6.0 / n)
                self.V.append(nn.Parameter(torch.empty(rl, n).uniform_(-bound, bound, generator=g)))
                self.kind.append(('lr', len(self.U) - 1, rl))
            else:
                self.W0.append(None)
                self.Wfull.append(nn.Parameter(L.weight.detach().clone()))
                self.kind.append(('full', len(self.Wfull) - 1, None))

    def weight(self, i):
        k, j, _ = self.kind[i]
        return self.W0[i] + self.U[j] @ self.V[j] if k == 'lr' else self.Wfull[j]

    def forward(self, x):
        n = len(self.kind)
        for i in range(n):
            x = F.linear(x, self.weight(i), self.b[i])
            if i < n - 1:
                x = F.relu(x)
        return x.squeeze(-1) if x.shape[-1] == 1 else x


def lora_bytes(shapes, r):
    tot = SEED_BYTES
    for m, n in shapes:
        rl = min(r, min(m, n))
        tot += 4 * rl * (m + n) if rl * (m + n) < m * n else 4 * m * n
    return tot


def lora_rank(shapes, budget):
    """Largest uniform rank r >= 1 with lora_bytes <= budget; 0 if even r = 1 does not fit."""
    r = 0
    while r < max(min(m, n) for m, n in shapes) and lora_bytes(shapes, r + 1) <= budget:
        r += 1
    return r
