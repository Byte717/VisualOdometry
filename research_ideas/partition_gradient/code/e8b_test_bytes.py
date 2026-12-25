"""E8b: unit tests of the b-bit byte accounting, b-bit quantisation, refit and the DP allocator.

Run: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python e8b_test_bytes.py
Prints one line per check and 'ALL PASS' at the end; the exit code is 0 only if every check passes.
"""
import math

import numpy as np
import torch

import e7b_lib as E
import e8b_lib as Q
from e6c_kfac import sqrt_pair

FAILS = []


def check(name, got, want):
    ok = got == want
    print(('PASS ' if ok else 'FAIL ') + name + f': got {got}, want {want}', flush=True)
    if not ok:
        FAILS.append(name)


def close(name, got, want, tol=1e-12):
    ok = abs(got - want) <= tol * max(1.0, abs(want))
    print(('PASS ' if ok else 'FAIL ') + name + f': got {got:.15g}, want {want:.15g}', flush=True)
    if not ok:
        FAILS.append(name)


def truth(name, ok, detail=''):
    print(('PASS ' if ok else 'FAIL ') + name + (': ' + detail if detail else ''), flush=True)
    if not ok:
        FAILS.append(name)


def rand_spd(n, g):
    X = torch.randn(n, 3 * n, generator=g, dtype=torch.float64)
    return X @ X.T / (3 * n)


def main(argc: int, *argv: str) -> int:
    # ------------------------------------------------------------------ bytes, hand-computed
    check('qmax b=2', Q.qmax_of(2), 1)
    check('qmax b=3', Q.qmax_of(3), 3)
    check('qmax b=4', Q.qmax_of(4), 7)
    check('qmax b=8', Q.qmax_of(8), 127)
    # 64 x 64: ceil(64 b / 8) twice + 8
    check('64x64 b=2', Q.component_bytes(64, 64, 2), 16 + 16 + 8)
    check('64x64 b=3', Q.component_bytes(64, 64, 3), 24 + 24 + 8)
    check('64x64 b=4', Q.component_bytes(64, 64, 4), 32 + 32 + 8)
    check('64x64 b=8', Q.component_bytes(64, 64, 8), 64 + 64 + 8)
    # 10 x 64 (digits10 output layer): ceil(20/8) = 3, ceil(30/8) = 4, ceil(40/8) = 5, 10
    check('10x64 b=2', Q.component_bytes(10, 64, 2), 3 + 16 + 8)
    check('10x64 b=3', Q.component_bytes(10, 64, 3), 4 + 24 + 8)
    check('10x64 b=4', Q.component_bytes(10, 64, 4), 5 + 32 + 8)
    check('10x64 b=8', Q.component_bytes(10, 64, 8), 10 + 64 + 8)
    # 1 x 64 (binary output layer): ceil(b/8) = 1 for every b
    check('1x64 b=2', Q.component_bytes(1, 64, 2), 1 + 16 + 8)
    check('1x64 b=3', Q.component_bytes(1, 64, 3), 1 + 24 + 8)
    check('1x64 b=4', Q.component_bytes(1, 64, 4), 1 + 32 + 8)
    check('1x64 b=8', Q.component_bytes(1, 64, 8), 1 + 64 + 8)
    # 64 x 20 (planted / global input layer): ceil(40/8) = 5, ceil(60/8) = 8, ceil(80/8) = 10, 20
    check('64x20 b=2', Q.component_bytes(64, 20, 2), 16 + 5 + 8)
    check('64x20 b=3', Q.component_bytes(64, 20, 3), 24 + 8 + 8)
    check('64x20 b=4', Q.component_bytes(64, 20, 4), 32 + 10 + 8)
    check('64x20 b=8', Q.component_bytes(64, 20, 8), 64 + 20 + 8)
    check('3x5 b=3', Q.component_bytes(3, 5, 3), 2 + 2 + 8)  # ceil(9/8) = 2, ceil(15/8) = 2
    # the SPEC: equal to E7b's int4 and int8 costs
    for m, n in [(64, 64), (10, 64), (1, 64), (64, 20), (3, 5), (7, 9)]:
        check(f'equals E7b int8 {m}x{n}', Q.component_bytes(m, n, 8), E.lowrank_component_bytes(m, n, 'int8'))
        check(f'equals E7b int4 {m}x{n}', Q.component_bytes(m, n, 4), E.lowrank_component_bytes(m, n, 'int4'))
    # budgets left for factors (seed 8 bytes; biases counted only in the all-bytes mode)
    sh_d = E.mlp_shapes(64, [64] * 5, 10)
    sh_p = E.mlp_shapes(20, [64] * 5, 1)
    check('avail digits10 0.05 weights', Q.avail_bytes(sh_d, 0.05, False), (4224, 0, 4216))
    check('avail digits10 0.05 all', Q.avail_bytes(sh_d, 0.05, True), (4224, 1320, 2896))
    check('avail digits10 1/32 all', Q.avail_bytes(sh_d, 1 / 32, True), (2640, 1320, 1312))
    check('avail digits10 0.1 weights', Q.avail_bytes(sh_d, 0.1, False), (8448, 0, 8440))
    check('avail planted 1/32 all', Q.avail_bytes(sh_p, 1 / 32, True), (2216, 1284, 924))
    check('avail planted 0.05 weights', Q.avail_bytes(sh_p, 0.05, False), (3545, 0, 3537))
    # q2 rank 1 everywhere on digits10: 5 x 40 + 27 = 227 bytes; q3: 5 x 56 + 36 = 316
    check('q2 rank-1 floor digits10', sum(Q.component_bytes(m, n, 2) for m, n in sh_d), 227)
    check('q3 rank-1 floor digits10', sum(Q.component_bytes(m, n, 3) for m, n in sh_d), 316)
    check('q8 rank-1 floor planted', sum(Q.component_bytes(m, n, 8) for m, n in sh_p), 92 + 4 * 136 + 73)

    # ------------------------------------------------------------------ quantisation, hand-computed
    v = torch.tensor([0.5, -1.27, 0.0, 0.3], dtype=torch.float64)
    d2, q2, s2 = Q.quantise_vec_b(v, 2)  # scale 1.27; v / s = 0.394, -1, 0, 0.236
    check('b=2 codes', q2.tolist(), [0.0, -1.0, 0.0, 0.0])
    close('b=2 scale', s2, 1.27)
    d3, q3, s3 = Q.quantise_vec_b(v, 3)  # scale 1.27 / 3; v / s = 1.18, -3, 0, 0.709
    check('b=3 codes', q3.tolist(), [1.0, -3.0, 0.0, 1.0])
    close('b=3 dequantised 0', float(d3[0]), 1.27 / 3)
    d4, q4, s4 = Q.quantise_vec_b(v, 4)  # scale 1.27 / 7; v / s = 2.76, -7, 0, 1.65
    check('b=4 codes', q4.tolist(), [3.0, -7.0, 0.0, 2.0])
    d8, q8, s8 = Q.quantise_vec_b(v, 8)
    check('b=8 codes', q8.tolist(), [50.0, -127.0, 0.0, 30.0])
    close('b=8 scale', s8, 0.01)
    # round half to even (torch.round): b = 3, amax 3 -> scale 1; 0.5 -> 0, 1.5 -> 2, 2.5 -> 2
    w = torch.tensor([3.0, 0.5, 1.5, 2.5, -2.5], dtype=torch.float64)
    check('b=3 half-to-even codes', Q.quantise_vec_b(w, 3)[1].tolist(), [3.0, 0.0, 2.0, 2.0, -2.0])
    z = torch.zeros(5, dtype=torch.float64)
    dz, qz, sz = Q.quantise_vec_b(z, 2)
    check('zero vector', (dz.tolist(), qz.tolist(), sz), ([0.0] * 5, [0.0] * 5, 0.0))
    # number of levels: at most 2 qmax + 1
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4000, generator=g, dtype=torch.float64)
    for b in Q.BITS:
        nlev = len(set(Q.quantise_vec_b(x, b)[1].tolist()))
        truth(f'b={b} levels <= 2 qmax + 1', nlev <= 2 * Q.qmax_of(b) + 1, f'{nlev} levels')

    # ------------------------------------------------------------------ bit-for-bit equal to e7b_lib at b = 4, 8
    g = torch.Generator().manual_seed(1)
    nbad = {4: 0, 8: 0}
    ntest = 0
    for i in range(600):
        n = [1, 3, 10, 20, 64][i % 5]
        scale = [1e-9, 1e-3, 1.0, 1e3][i % 4]
        v = torch.randn(n, generator=g, dtype=torch.float64) * scale
        if i % 37 == 0:
            v = torch.zeros(n, dtype=torch.float64)
        ntest += 1
        for b in (4, 8):
            a1, c1, s1 = Q.quantise_vec_b(v, b)
            a2, c2, s2 = E.quantise_vec(v, b)
            if not (torch.equal(a1, a2) and torch.equal(c1, c2) and s1 == s2):
                nbad[b] += 1
    check(f'quantise_vec_b == e7b quantise_vec, b=4, {ntest} vectors', nbad[4], 0)
    check(f'quantise_vec_b == e7b quantise_vec, b=8, {ntest} vectors', nbad[8], 0)
    for (m, n, r) in [(64, 64, 9), (10, 64, 3), (64, 20, 5), (1, 64, 1)]:
        U = torch.randn(m, r, generator=g, dtype=torch.float64) * 30
        V = torch.randn(r, n, generator=g, dtype=torch.float64) * 1e-3
        for b in (4, 8):
            Uq1, Vq1 = Q.quantise_factors_b(U, V, b)
            Uq2, Vq2 = E.quantise_factors(U, V, b)
            truth(f'quantise_factors_b == e7b, {m}x{n} r={r} b={b}', torch.equal(Uq1, Uq2) and torch.equal(Vq1, Vq2))

    # ------------------------------------------------------------------ refit: closed form vs lstsq
    g = torch.Generator().manual_seed(2)
    m, n, r = 12, 9, 4
    dW = torch.randn(m, n, generator=g, dtype=torch.float64)
    (A, Ai), (B, Bi) = sqrt_pair(rand_spd(n, g)), sqrt_pair(rand_spd(m, g))
    P, S, Qh = E.whitened_svd(dW, A=A, B=B)
    U, V = E.factors_from_svd(P, S, Qh, r, Bi=Bi, Ai=Ai)
    G = B.T @ B
    for b in (2, 3):
        Uq = Q.quantise_cols_b(U, b)
        Vc = Q.refit_V(Uq, G, dW)
        Vl = torch.linalg.lstsq(B @ Uq, B @ dW).solution
        rel = float((Vc - Vl).abs().max() / Vl.abs().max())
        truth(f'refit closed form vs lstsq b={b}', rel < 1e-6, f'max rel diff {rel:.2e}')
        e_ref = Q.werr(B, A, dW - Uq @ Vc)
        e_old = Q.werr(B, A, dW - Uq @ V)
        truth(f'refit error <= original V error b={b}', e_ref <= e_old, f'{e_ref:.6g} <= {e_old:.6g}')
    # unquantised truncation error equals the sigma^2 tail
    for rr in range(0, min(m, n) + 1):
        Uf, Vf = E.factors_from_svd(P, S, Qh, rr, Bi=Bi, Ai=Ai)
        close(f'unquantised error = sigma^2 tail r={rr}', Q.werr(B, A, dW - Uf @ Vf), Q.tail_of(S, rr), tol=1e-9)

    # ------------------------------------------------------------------ DP: hand-computed case
    opts = [[(0, 10.0, 'a0'), (3, 4.0, 'a1'), (5, 1.0, 'a2')],
            [(0, 8.0, 'b0'), (2, 4.5, 'b1'), (4, 2.0, 'b2')]]
    # budget 6: best (a1, b1) = 8.5 at cost 5; budget 7: (a2, b1) = 5.5; budget 9: (a2, b2) = 3; budget 0: 18
    check('DP hand budget 6', Q.dp_alloc(opts, 6), ([1, 1], 8.5, 5))
    check('DP hand budget 7', Q.dp_alloc(opts, 7), ([2, 1], 5.5, 7))
    check('DP hand budget 9', Q.dp_alloc(opts, 9), ([2, 2], 3.0, 9))
    check('DP hand budget 0', Q.dp_alloc(opts, 0), ([0, 0], 18.0, 0))
    # DP beats greedy by sigma^2 / cost on a hand case: layer 0 one component sigma^2 = 7 at cost 3,
    # layer 1 two components sigma^2 = 4, 4 at cost 2 each, budget 4. Greedy (ratio 7/3 > 4/2) takes layer 0
    # (tail 0 + 8 = 8); the DP takes layer 1 at rank 2 (tail 7 + 0 = 7).
    spectra = [torch.tensor([math.sqrt(7.0)], dtype=torch.float64), torch.tensor([2.0, 2.0], dtype=torch.float64)]
    gr, used = E.greedy(spectra, [3, 2], [1, 2], 4)
    check('greedy hand ranks', (gr, used), ([1, 0], 3))
    nq = [[(r * c, Q.tail_of(S_, r), r) for r in range(len(S_) + 1)] for S_, c in zip(spectra, [3, 2])]
    idx, te, tc = Q.dp_alloc(nq, 4)
    check('DP hand ranks (quantisation off)', [nq[l][i][2] for l, i in enumerate(idx)], [0, 2])
    close('DP hand tail', te, 7.0)

    # ------------------------------------------------------------------ DP vs brute force, tiny 2-layer case
    g = torch.Generator().manual_seed(3)
    shapes = [(3, 4), (2, 3)]
    tables = []
    for (m, n) in shapes:
        dW = torch.randn(m, n, generator=g, dtype=torch.float64)
        (A, Ai), (B, Bi) = sqrt_pair(rand_spd(n, g)), sqrt_pair(rand_spd(m, g))
        P, S, Qh = E.whitened_svd(dW, A=A, B=B)
        plain, refit, viol, npairs, mx = Q.layer_tables((P, S, Qh, Bi, Ai), A, B, dW)
        tables.append((plain, refit))
        check(f'refit violations tiny {m}x{n}', viol, 0)
    for kind in (0, 1):
        opts = Q.mix_options(shapes, [t[kind] for t in tables])
        maxc = sum(max(o[0] for o in op) for op in opts)
        nbad = 0
        for avail in range(0, maxc + 3):
            idx, te, tc = Q.dp_alloc(opts, avail)
            be, bidx = Q.brute_alloc(opts, avail)
            if not (abs(te - be) <= 1e-12 * max(1.0, be) and tc <= avail):
                nbad += 1
        check(f'DP == brute force, tiny 2-layer, {"refit" if kind else "plain"}, budgets 0..{maxc + 2}', nbad, 0)
    # random option lists with ties and non-monotone errors
    rng = np.random.default_rng(4)
    nbad = 0
    for t in range(300):
        opts = []
        for l in range(2 + t % 2):
            k = int(rng.integers(1, 6))
            opts.append([(0, float(rng.integers(5, 20)), 0)] +
                        [(int(rng.integers(1, 12)), float(rng.integers(0, 20)), j) for j in range(1, k)])
        avail = int(rng.integers(0, 30))
        idx, te, tc = Q.dp_alloc(opts, avail)
        be, _ = Q.brute_alloc(opts, avail)
        if te != be or tc > avail:
            nbad += 1
    check('DP == brute force, 300 random integer cases (2-3 layers, ties)', nbad, 0)

    print('ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}', flush=True)
    return 0 if not FAILS else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
