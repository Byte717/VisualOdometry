"""S3: K-block loops (one shared matrix per matrix type for K consecutive blocks + per-application LoRA), in48.
Objective J = sum_u tr((W_u - W_s - Delta_u) C_u' (.)^T), C_u' ridged as ps_tie (eps tr(C)/d). Block-coordinate descent:
  Delta_u = trunc_r((W_u - W_s) S_u) S_u^-1   (Eckart-Young per application, S_u = C_u'^1/2)
  W_s     = [sum_u (W_u - Delta_u) C_u'] [sum_u C_u']^-1   (exact least squares)
each step non-increasing in J. Init W_s = [sum_u W_u C_u'][sum C_u']^-1 (Delta = 0). Blocks chain-I3-aligned
(block g[j] aligned to aligned g[j-1]). Saves per application the eigenvalues of X_u^T X_u (or X_u X_u^T) at the
final W_s, so J_u(r) = tail_r for every r at that W_s (achievable; an upper bound on the re-optimised J).
Usage: s3_loops.py <tag> <r_t> <b1> <b2> ... (0-based DINOv2 block indices as in tying.F9)"""
import time
import numpy as np
import torch
from common import *  # noqa: F401,F403

ITERS = 12


def ridge_inplace(C):
    """C' = (C + C^T)/2 + eps tr(C)/d I, in place (tying.ridge_moment maths), Cholesky-checked."""
    C.add_(C.T.clone()).mul_(0.5)
    lam = EPS * float(torch.trace(C)) / C.shape[0]
    C.diagonal().add_(lam)
    assert int(torch.linalg.cholesky_ex(C)[1]) == 0
    return C


def lean_split_ws(Wa, Wb, r, Ca, Cb):
    """W_s of tying.ps_tie (2r split, PS metric) with fewer temporaries: G = trunc_2r(D P^1/2) P^-1/2 split into
    Delta_a (components 1..r) and Delta_b = -(r+1..2r); W_s = (Wa - Da + Wb - Db)/2 + F (Ca' - Cb')(Ca' + Cb')^-1 / 2."""
    D = Wa - Wb
    Car, Cbr = ridge_inplace(Ca.clone()), ridge_inplace(Cb.clone())
    L = torch.linalg.cholesky(Car + Cbr)
    Y = torch.linalg.solve_triangular(L, Car, upper=False)
    Z = torch.linalg.solve_triangular(L, Cbr, upper=False)
    P = Y.T @ Z
    del Y, Z
    P = (P + P.T) / 2
    ev, Qp = torch.linalg.eigh(P)
    del P
    rt_ = ev.clamp_min(1e-15 * float(ev.max())).sqrt()
    U, s, Vt = torch.linalg.svd((D @ Qp) * rt_ @ Qp.T, full_matrices=False)
    n = min(2 * r, min(D.shape))
    Vt = ((Vt[:n] @ Qp) / rt_) @ Qp.T
    del Qp
    Da = (U[:, :r] * s[:r]) @ Vt[:r]
    Db = -((U[:, r:n] * s[r:n]) @ Vt[r:n])
    F = D - (Da - Db)
    Cd = Car - Cbr
    del Car, Cbr
    corr = torch.cholesky_solve(Cd @ F.T, L).T / 2
    return ((Wa - Da) + (Wb - Db)) / 2 + corr


def main(argc, *argv):
    tag, rt_arg, init = argv[1], argv[2], argv[3]
    g = [int(x) for x in argv[4:]]
    if rt_arg.startswith('plan:'):                        # per-application ranks from an S7 plan: plan:<scenario>|<unit>
        scen, unit = rt_arg[5:].split('|')
        ch = json.load(open(f'{OUT}/s7_layouts.json'))[scen]['choices'][unit]
        RANKS = {m: {k: (1024 if r == 'untie' else int(r)) for k, r in zip(g, ch[m])} for m in MATS}
        rt = max(max(v.values()) for v in RANKS.values())
        rt_tag = 'plan'
    else:
        rt = int(rt_arg)
        RANKS = {m: {k: rt for k in g} for m in MATS}
        rt_tag = str(rt)
    t0 = time.time()
    from s5b_sharedbasis import load_chain
    als = load_chain()                                    # global chain frame (block 1); exact symmetry per group
    sd = load_sd()
    W32 = {}
    for k in g:
        p = bparams(sd, k)
        if k in als:
            p = T.aligned_params(p, als[k], H)
        W32[k] = {m: p[m + '.weight'].to(torch.float32) for m in MATS}
        del p
    del sd
    sp = json.load(open(SPECTRA))
    Nbar = {(int(r['pair'].split('-')[0]), r['matrix']): r['N'] for r in sp['items']}
    Nbar.update({(int(r['pair'].split('-')[1]), r['matrix']): r['N'] for r in sp['items']})
    res = dict(tag=tag, group=g, r_t=rt_arg, ranks=RANKS, init=init, iters=ITERS, items={})
    WS_SAVE = {}
    for m in MATS:
        t1 = time.time()
        o, i = SHAPES[m]
        st = load_stats('in')
        Ws0 = None
        if init == 'split':                               # PS split W_s of the central adjacent pair (lean ps_tie)
            ca, cb = g[len(g) // 2 - 1], g[len(g) // 2]
            CA, _ = block_C(st, ca, als.get(ca), (m,))
            CB, _ = block_C(st, cb, als.get(cb), (m,))
            Ws0 = lean_split_ws(W32[ca][m].to(torch.float64), W32[cb][m].to(torch.float64),
                                min(RANKS[m][ca], RANKS[m][cb], 512), CA[m], CB[m])
            del CA, CB
        Q, e, Ns = {}, {}, {}
        Csum = None
        big = i > 1024                                    # fc2: keep S_k = C_k'^1/2 in float32 (memory), compute in float64
        Sk = {}
        for k in g:
            C, _ = block_C(st, k, als.get(k), (m,))
            Wk = W32[k][m].to(torch.float64)
            Ns[k] = jerr(Wk, C[m])
            Cr = ridge_inplace(C.pop(m))
            del C
            if Csum is None:
                Csum = Cr.clone()
            else:
                Csum += Cr
            ek, Qk = torch.linalg.eigh(Cr)
            del Cr
            ek = ek.clamp_min(0)
            if big:
                Sk[k] = ((Qk * ek.sqrt()) @ Qk.T).to(torch.float32)
                del Qk
            else:
                Q[k], e[k] = Qk, ek
        del st
        Lc = torch.linalg.cholesky(Csum)
        del Csum
        Csum_inv = torch.cholesky_inverse(Lc)
        del Lc
        W = {k: W32[k][m].to(torch.float64) for k in g}

        def Cmul(X, k):            # X C_k'
            if big:
                S = Sk[k].to(torch.float64)
                return (X @ S) @ S
            return ((X @ Q[k]) * e[k]) @ Q[k].T

        def Smul(X, k):            # X S_k
            if big:
                return X @ Sk[k].to(torch.float64)
            return ((X @ Q[k]) * e[k].sqrt()) @ Q[k].T

        Dl = {k: torch.zeros_like(W[k]) for k in g}
        R = sum(Cmul(W[k], k) for k in g)                 # sum_k (W_k - Delta_k) C_k', kept incrementally

        def ws():
            return R @ Csum_inv

        if Ws0 is None:
            Ws = ws()
        else:                                             # start from the split W_s: Delta_u = 0, R consistent later
            Ws = Ws0
        trace = []
        for it in range(ITERS + 1):
            Js, ev = {}, {}
            for k in g:                                   # Gauss-Seidel: W_s re-solved after every application
                X = Smul(W[k] - Ws, k)
                if i <= o:
                    lam, V = torch.linalg.eigh(X.T @ X)
                    lam, V = lam.flip(0).clamp_min(0), V.flip(1)
                    Vr = V[:, :RANKS[m][k]]
                    Sinv = (Q[k] / e[k].clamp_min(1e-300).sqrt()) @ Q[k].T
                    new = ((X @ Vr) @ Vr.T) @ Sinv
                    del Sinv
                else:
                    lam, Uv = torch.linalg.eigh(X @ X.T)
                    lam, Uv = lam.flip(0).clamp_min(0), Uv.flip(1)
                    Ur = Uv[:, :RANKS[m][k]]
                    new = Ur @ (Ur.T @ (W[k] - Ws))
                ev[k] = lam.numpy()
                Js[k] = float(lam[RANKS[m][k]:].sum())
                del X
                if it < ITERS:
                    R = R - Cmul(new - Dl[k], k)
                    Dl[k] = new
                    if it > 0:                            # sweep 0 is Jacobi (all Delta_u for the initial W_s)
                        Ws = ws()
            if it == 0:
                Ws = ws()
            # trace: J at the W_s each application saw (exact for the last application; diagnostic for the others)
            obj = sum(Js[k] / Nbar[(k, m)] for k in g)
            trace.append(obj)
            if it == ITERS:
                break
        # final, consistent evaluation at the last W_s
        Js, ev = {}, {}
        for k in g:
            X = Smul(W[k] - Ws, k)
            lam = torch.linalg.eigvalsh(X.T @ X if i <= o else X @ X.T).flip(0).clamp_min(0)
            ev[k] = lam.numpy()
            Js[k] = float(lam[RANKS[m][k]:].sum())
            del X
        trace.append(sum(Js[k] / Nbar[(k, m)] for k in g))
        res['items'][m] = dict(out=o, inp=i, trace=trace, N={k: Ns[k] for k in g},
                               Nbar={k: Nbar[(k, m)] for k in g},
                               ev={k: ev[k].tolist() for k in g}, seconds=time.time() - t1)
        print(f'{tag} {m}: obj trace {trace[0]:.5f} -> {trace[-1]:.5f}  {time.time() - t1:.1f}s rss {rss_gb():.2f}',
              flush=True)
        WS_SAVE[m] = Ws.clone()
        del Q, e, Sk, Csum_inv, W, Dl, Ws, R
    res['seconds'] = time.time() - t0
    res['max_rss_gb'] = rss_gb()
    torch.save(WS_SAVE, f'{OUT}/s3_{tag}_r{rt_tag}_{init}_Ws.pt')
    dump(f'{OUT}/s3_{tag}_r{rt_tag}_{init}.json', res)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
