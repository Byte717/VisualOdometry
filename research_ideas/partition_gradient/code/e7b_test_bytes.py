"""E7b: unit tests of the byte accounting, quantisation and allocators on tiny hand-computed cases.

Run: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python e7b_test_bytes.py
Prints one line per check and 'ALL PASS' at the end; exit code 0 only if every check passes.
"""
import math

import torch

import e7b_lib as E

FAILS = []


def check(name, got, want):
    ok = got == want
    print(('PASS ' if ok else 'FAIL ') + name + f': got {got}, want {want}', flush=True)
    if not ok:
        FAILS.append(name)


def close(name, got, want, tol=1e-9):
    ok = abs(got - want) <= tol
    print(('PASS ' if ok else 'FAIL ') + name + f': got {got:.12g}, want {want:.12g}', flush=True)
    if not ok:
        FAILS.append(name)


def main(argc: int, *argv: str) -> int:
    # --- low-rank component bytes
    check('fp32 64x64 component', E.lowrank_component_bytes(64, 64, 'fp32'), 512)        # 4 x 128
    check('int8 64x64 component', E.lowrank_component_bytes(64, 64, 'int8'), 136)        # 128 + 8
    check('int4 64x64 component', E.lowrank_component_bytes(64, 64, 'int4'), 72)         # 32 + 32 + 8
    check('fp32 10x64 component', E.lowrank_component_bytes(10, 64, 'fp32'), 296)        # 4 x 74
    check('int8 64x20 component', E.lowrank_component_bytes(64, 20, 'int8'), 92)         # 84 + 8
    check('int4 1x64 component', E.lowrank_component_bytes(1, 64, 'int4'), 41)           # ceil(1/2) + 32 + 8
    # --- sparse bytes: 4k + min(bitmap, coordinate list)
    check('index bits 64x64', E.index_bits(64, 64), 12)                                   # log2 4096
    check('index bits 64x20', E.index_bits(64, 20), 11)                                   # 1280 -> 11 bits
    check('index bits 1x64', E.index_bits(1, 64), 6)
    check('sparse 64x64 k=10', E.sparse_layer_bytes(64, 64, 10), 40 + 15)                 # ceil(120/8) = 15 < 512
    check('sparse 64x64 k=400', E.sparse_layer_bytes(64, 64, 400), 1600 + 512)            # coords 600 > bitmap 512
    check('sparse 64x64 k=0', E.sparse_layer_bytes(64, 64, 0), 0)
    check('sparse 1x64 k=3', E.sparse_layer_bytes(1, 64, 3), 12 + 3)                      # ceil(18/8) = 3 < 8
    check('sparse 64x20 k=5', E.sparse_layer_bytes(64, 20, 5), 20 + 7)                    # ceil(55/8) = 7 < 160
    # --- sign bytes: ceil(mn/8) + 4
    check('sign 64x64', E.sign_layer_bytes(64, 64), 516)
    check('sign 10x64', E.sign_layer_bytes(10, 64), 84)
    check('sign 1x64', E.sign_layer_bytes(1, 64), 12)
    check('sign 64x20', E.sign_layer_bytes(64, 20), 164)
    # --- budgets and shapes
    sh_d = E.mlp_shapes(64, [64] * 5, 10)
    sh_p = E.mlp_shapes(20, [64] * 5, 1)
    check('digits10 shapes', sh_d, [(64, 64)] * 5 + [(10, 64)])
    check('digits10 weight values', E.dense_weight_values(sh_d), 21120)
    check('planted weight values', E.dense_weight_values(sh_p), 17728)
    check('budget digits10 beta 0.05', E.budget_bytes(sh_d, 0.05), 4224)                  # 0.05 x 84480
    check('budget planted beta 1/32', E.budget_bytes(sh_p, 1 / 32), 2216)                 # 70912 / 32
    check('budget planted beta 0.05', E.budget_bytes(sh_p, 0.05), 3545)                   # floor 3545.6
    check('bias bytes digits10', E.bias_bytes(sh_d), 4 * 330)
    # sign arm at 1/32: 5 x 516 + 84 + seed 8 = 2672 vs budget 2640 (32 bytes over: 6 scales + seed)
    check('sign arm digits10 bytes', E.SEED_BYTES + sum(E.sign_layer_bytes(m, n) for m, n in sh_d), 2672)
    check('budget digits10 beta 1/32', E.budget_bytes(sh_d, 1 / 32), 2640)
    # --- small dense widths: digits10 4w^2 + 74w <= 1056 -> w = 9 (990; w = 10 gives 1140)
    check('small-dense width digits10 0.05', E.small_dense_width(64, 10, 4224), 9)
    # planted 4w^2 + 21w <= 886 -> w = 12 (828; w = 13 gives 949)
    check('small-dense width planted 0.05', E.small_dense_width(20, 1, 3545), 12)
    # q8 digits10: 4w^2 + 74w + 4 (5w + 10) <= 4224 -> w = 22 (4044; w = 23 gives 4318)
    check('small-dense-q8 bytes digits10 w=22', E.small_dense_q8_bytes(64, 10, 22), 4044)
    check('small-dense-q8 width digits10 0.05', E.small_dense_q8_width(64, 10, 4224), 22)
    # --- lora-scratch uniform rank
    check('lora bytes planted r=1', E.lora_bytes(sh_p, 1), 8 + 4 * 84 + 4 * 4 * 128 + 4 * 64)  # out layer full
    check('lora rank planted 0.05', E.lora_rank(sh_p, 3545), 1)                           # r=2: 8+672+4096+256 > 3545
    check('lora rank digits10 1/32 (infeasible)', E.lora_rank(sh_d, 2640), 0)            # r=1 costs 2864
    # --- quantisation
    v = torch.tensor([0.5, -1.27, 0.0, 0.3], dtype=torch.float64)
    deq, q, sc = E.quantise_vec(v, 8)
    close('int8 scale', sc, 0.01)
    check('int8 codes', q.tolist(), [50.0, -127.0, 0.0, 30.0])
    deq4, q4, sc4 = E.quantise_vec(v, 4)
    close('int4 scale', sc4, 1.27 / 7)
    check('int4 codes', q4.tolist(), [3.0, -7.0, 0.0, 2.0])                              # 2.756 -> 3, 1.654 -> 2
    close('int4 dequantised 0', float(deq4[0]), 3 * 1.27 / 7)
    # --- greedy: costs [10, 20], spectra [[3,2,1],[5,4]], caps [3,2], budget 45
    # floor [1,1] (30); candidates 0.8 (l1,k1) -> 50 > 45 skip; 0.4 (l0,k1) -> 40 take; 0.1 -> 50 skip
    r, used = E.greedy([[3, 2, 1], [5, 4]], [10, 20], [3, 2], 45)
    check('greedy ranks', r, [2, 1])
    check('greedy used', used, 40)
    # budget 25 < floor 30: start at 0; 1.25 (l1,k0) -> 20 take; 0.9 (l0,k0) -> 30 skip; rest skip
    r, used = E.greedy([[3, 2, 1], [5, 4]], [10, 20], [3, 2], 25)
    check('greedy ranks (floor does not fit)', r, [0, 1])
    check('greedy used (floor does not fit)', used, 20)
    # --- loss-greedy with a scripted loss: loss = 10 - a[r0] - b[r1]
    a, b = [0, 5, 6, 6.5], [0, 8, 12]
    r, used, nev, _ = E.loss_greedy(lambda rr: 10 - a[rr[0]] - b[rr[1]], [10, 20], [3, 2], 50)
    # start [1,1] (30, loss -3); trial l0: -4 -> 0.1/byte; l1: -7 -> 0.2/byte -> take l1 (50); nothing fits
    check('loss-greedy ranks', r, [1, 2])
    check('loss-greedy used', used, 50)
    # --- sparse selection: two layers 1x4 (2 index bits) and 1x2 (1 bit), budget 13 bytes
    s1 = torch.tensor([[4.0, 1.0, 3.0, 0.5]])
    s2 = torch.tensor([[2.0, 0.1]])
    # K=1 (4.0, layer0): 4 + ceil(2/8)=1 -> 5; K=2 (+3.0 l0): 8+1 = 9; K=3 (+2.0 l1): 9 + 4+1 = 14 > 13
    masks, ks, used, thr = E.sparse_select([s1, s2], [(1, 4), (1, 2)], 13)
    check('sparse ks', ks, [2, 0])
    check('sparse used', used, 9)
    check('sparse mask l0', masks[0].tolist(), [[True, False, True, False]])
    # --- factor construction equals B^-1 [B X A]_r A^-1
    g = torch.Generator().manual_seed(0)
    X = torch.randn(6, 5, generator=g, dtype=torch.float64)
    Sa = torch.randn(5, 5, generator=g, dtype=torch.float64)
    Sb = torch.randn(6, 6, generator=g, dtype=torch.float64)
    A = Sa @ Sa.T + torch.eye(5, dtype=torch.float64)
    B = Sb @ Sb.T + torch.eye(6, dtype=torch.float64)
    Ai, Bi = torch.linalg.inv(A), torch.linalg.inv(B)
    P, S, Qh = E.whitened_svd(X, A=A, B=B)
    U, V = E.factors_from_svd(P, S, Qh, 2, Bi=Bi, Ai=Ai)
    Pm, Sm, Qm = torch.linalg.svd(B @ X @ A, full_matrices=False)
    ref = Bi @ ((Pm[:, :2] * Sm[:2]) @ Qm[:2]) @ Ai
    close('factor product equals metric truncation', float((U @ V - ref).abs().max()), 0.0, tol=1e-10)
    Uu, Vu = E.factors_from_svd(P, S, Qh, 2, Bi=Bi, Ai=Ai, balance=False)
    close('balanced pair has equal norms', float((U.norm(dim=0) - V.norm(dim=1)).abs().max()), 0.0, tol=1e-12)
    close('balancing keeps the product', float((U @ V - Uu @ Vu).abs().max()), 0.0, tol=1e-10)
    # per-vector quantisation is invariant to the rescaling: deq(c u) deq(v / c)^T = deq(u) deq(v)^T
    for bits in (8, 4):
        Uq, Vq = E.quantise_factors(U, V, bits)
        Uq2, Vq2 = E.quantise_factors(Uu, Vu, bits)
        close(f'int{bits} quantised product invariant to balancing', float((Uq @ Vq - Uq2 @ Vq2).abs().max()), 0.0,
              tol=1e-10)
    print('ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}', flush=True)
    return 0 if not FAILS else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
