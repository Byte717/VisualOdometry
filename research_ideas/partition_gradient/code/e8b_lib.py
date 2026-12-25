"""E8b (SPEC_E8.md, section E8b): precision chosen per layer by the K-FAC model.

Library module, shared by e8b_run.py, e8b_test_bytes.py and e8b_analyze.py. It builds on e7b_lib (byte
budget, greedy allocator, balanced factors from the whitened SVD) and adds:
- b-bit symmetric per-vector quantisation, b in {2, 3, 4, 8}, qmax = 2^(b-1) - 1 (b = 2: levels -1, 0, +1
  times the scale). The steps are the same as e7b_lib.quantise_vec, so at b = 4 and 8 the result is the same
  bit for bit (unit-tested in e8b_test_bytes.py and asserted on the recorded arms in e8b_run.py);
- the bytes of one low-rank component at b bits: ceil(m b / 8) + ceil(n b / 8) + 8 (two fp32 scales);
- the refit of V to the quantised U in the K-FAC metric;
- the per-layer error tables E_l(r, b) = |B (Delta W - What(r, b)) A|_F^2, measured after quantisation;
- an exact dynamic programme over layers with the budget in 1-byte units, and a brute-force reference.

Conventions as e7b_lib: a weight is m x n (out x in); a component k is u_k (length m) and v_k (length n);
U = [u_1 .. u_r] (m x r), V (r x n); the stored update is U V; W' = W_0 + U V.
"""
import itertools
import math

import numpy as np
import torch

import e7b_lib as E

BITS = [2, 3, 4, 8]


# ----------------------------------------------------------------------------- bytes

def qmax_of(b):
    return 2 ** (b - 1) - 1


def component_bytes(m, n, b):
    """Bytes of one component at b bits: each vector packed on its own (ceil), plus two fp32 scales."""
    return math.ceil(m * b / 8) + math.ceil(n * b / 8) + 8


def avail_bytes(shapes, beta, count_bias):
    """(budget, bias bytes counted, bytes left for factors). Seed 8 bytes always counted."""
    budget = E.budget_bytes(shapes, beta)
    bias = E.bias_bytes(shapes) if count_bias else 0
    return budget, bias, budget - E.SEED_BYTES - bias


# ----------------------------------------------------------------------------- quantisation

def quantise_vec_b(v, b):
    """Symmetric per-vector quantisation at b bits; the same steps as e7b_lib.quantise_vec.
    Returns (dequantised vector, integer codes, scale)."""
    qmax = qmax_of(b)
    amax = float(v.abs().max())
    if amax == 0.0:
        return v.clone(), torch.zeros_like(v), 0.0
    scale = amax / qmax
    q = torch.clamp(torch.round(v / scale), -qmax, qmax)
    return q * scale, q, scale


def quantise_cols_b(U, b):
    Uq = U.clone()
    for k in range(U.shape[1]):
        Uq[:, k] = quantise_vec_b(U[:, k], b)[0]
    return Uq


def quantise_rows_b(V, b):
    Vq = V.clone()
    for k in range(V.shape[0]):
        Vq[k, :] = quantise_vec_b(V[k, :], b)[0]
    return Vq


def quantise_factors_b(U, V, b):
    """Each column u_k of U and each row v_k of V with its own scale (as e7b_lib.quantise_factors)."""
    return quantise_cols_b(U, b), quantise_rows_b(V, b)


# ----------------------------------------------------------------------------- refit

def refit_V(Uq, G, dW):
    """V = (U_q^T G U_q + eps I)^-1 U_q^T G dW, eps = 1e-8 tr(U_q^T G U_q) / r; G = B^T B.

    This minimises |B (dW - U_q V) A|_F^2 over V (A drops out because it is invertible), up to the ridge."""
    r = Uq.shape[1]
    if r == 0:
        return Uq.new_zeros(0, dW.shape[1])
    H = Uq.T @ G @ Uq
    eps = 1e-8 * float(torch.trace(H)) / r
    return torch.linalg.solve(H + eps * torch.eye(r, dtype=H.dtype), Uq.T @ G @ dW)


def werr(B, A, R):
    """|B R A|_F^2."""
    return float(((B @ R) @ A).pow(2).sum())


def layer_factors(svd_l, r, b, refit, G=None, dW=None):
    """Stored (dequantised) factors of one layer at rank r and b bits, plain or refit. r = 0 gives empty factors."""
    P, S, Qh, Bi, Ai = svd_l
    U, V = E.factors_from_svd(P, S, Qh, r, Bi=Bi, Ai=Ai)
    if r == 0:
        return U, V
    if not refit:
        return quantise_factors_b(U, V, b)
    Uq = quantise_cols_b(U, b)
    return Uq, quantise_rows_b(refit_V(Uq, G, dW), b)


def layer_tables(svd_l, A, B, dW, bits=BITS):
    """E_l(r, b) for r = 0..min(m, n), plain and refit, measured after quantisation.

    Returns (plain, refit, viol, n_pairs, max_excess): plain[b][r], refit[b][r] lists of floats; viol counts the
    (r, b) where the refit before quantising V has a larger error than the original V with the same quantised U
    (the refit is the least-squares optimum up to its tiny ridge, so this should not happen beyond rounding:
    tolerance 1e-9 relative); max_excess = max over (r, b) of pre_refit / pre_plain - 1."""
    P, S, Qh, Bi, Ai = svd_l
    cap = len(S)
    G = B.T @ B
    e0 = werr(B, A, dW)
    plain = {b: [e0] for b in bits}
    refit = {b: [e0] for b in bits}
    viol, n_pairs, max_excess = 0, 0, -math.inf
    for r in range(1, cap + 1):
        U, V = E.factors_from_svd(P, S, Qh, r, Bi=Bi, Ai=Ai)
        for b in bits:
            Uq, Vq = quantise_factors_b(U, V, b)
            plain[b].append(werr(B, A, dW - Uq @ Vq))
            Vr = refit_V(Uq, G, dW)
            refit[b].append(werr(B, A, dW - Uq @ quantise_rows_b(Vr, b)))
            pre_plain = werr(B, A, dW - Uq @ V)
            pre_refit = werr(B, A, dW - Uq @ Vr)
            n_pairs += 1
            if pre_plain > 0:
                max_excess = max(max_excess, pre_refit / pre_plain - 1)
            if pre_refit > pre_plain * (1 + 1e-9) + 1e-300:
                viol += 1
    return plain, refit, viol, n_pairs, max_excess


def tail_of(S, r):
    """sum_{k >= r} sigma_k^2 (the unquantised truncation error in the whitened metric)."""
    return float(S[r:].pow(2).sum())


# ----------------------------------------------------------------------------- allocation

def dp_alloc(options, avail):
    """Exact DP over layers with the budget in 1-byte units.

    options[l] = list of (cost in whole bytes, error, tag); every layer must contain a zero-cost option.
    Minimises sum_l error subject to sum_l cost <= avail. f_l(c) = min error of layers 0..l with total cost <= c.
    Ties go to the earlier option in the list. Returns (indices per layer, total error, total cost)."""
    avail = int(avail)
    if avail < 0:
        raise ValueError('negative budget')
    f = np.zeros(avail + 1)
    choice = []
    for opts in options:
        g = np.full(avail + 1, np.inf)
        ch = np.full(avail + 1, -1, dtype=np.int64)
        for i, (c, e, _) in enumerate(opts):
            c = int(c)
            if c > avail:
                continue
            cand = e + f[:avail + 1 - c]
            seg, chs = g[c:], ch[c:]
            better = cand < seg
            seg[better] = cand[better]
            chs[better] = i
        if not np.isfinite(g).all():
            raise ValueError('a layer has no zero-cost option')
        f = g
        choice.append(ch)
    idx = [None] * len(options)
    cap = avail
    for l in reversed(range(len(options))):
        i = int(choice[l][cap])
        idx[l] = i
        cap -= int(options[l][i][0])
    tot_e = float(sum(options[l][i][1] for l, i in enumerate(idx)))
    tot_c = int(sum(options[l][i][0] for l, i in enumerate(idx)))
    return idx, tot_e, tot_c


def brute_alloc(options, avail):
    """Reference: enumerate every combination (tiny cases only). Returns (best total error, its indices)."""
    best = (math.inf, None)
    for combo in itertools.product(*[range(len(o)) for o in options]):
        c = sum(options[l][i][0] for l, i in enumerate(combo))
        if c > avail:
            continue
        e = sum(options[l][i][1] for l, i in enumerate(combo))
        if e < best[0]:
            best = (e, list(combo))
    return best


def mix_options(shapes, tables, bits=BITS):
    """Options for qmix: (r x component_bytes(m, n, b), E_l(r, b), (r, b)); r = 0 once, as (0, None)."""
    out = []
    for (m, n), tab in zip(shapes, tables):
        opts = [(0, tab[bits[0]][0], (0, None))]
        for b in bits:
            cb = component_bytes(m, n, b)
            for r in range(1, len(tab[b])):
                opts.append((r * cb, tab[b][r], (r, b)))
        out.append(opts)
    return out


def noquant_options(shapes, spectra, cost_fn):
    """Options for check 4: one precision, quantisation off: (r x cost, sigma^2 tail, r)."""
    out = []
    for (m, n), S in zip(shapes, spectra):
        cb = cost_fn(m, n)
        out.append([(r * cb, tail_of(S, r), r) for r in range(len(S) + 1)])
    return out
