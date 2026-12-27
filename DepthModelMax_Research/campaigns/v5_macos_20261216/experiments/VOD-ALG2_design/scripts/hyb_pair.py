"""HYB worked example: composed width-prune + PS-tie of one F9 pair's MLP on DINOv2-L train statistics (CPU, float64).

Per pair (a, b) (0-based block indices, b I3-MLP-aligned to a exactly as tying.compute_alignment does for the MLP):
  joint OBS path on the fc2 input (sum of the two applications' OBS increments, damp 0.01) -> common keep sets K;
  for each width k: ridge targets What_u = W_K + W_P S_PK (S_KK + lam I)^-1 (centred, lam = eps mean diag S_KK),
  then the (centred) PS tie of (What_a, What_b) with metric S_KK (ridged 1e-4 tr/k), 2r split, closed form via
  G = Pi_2r D (Pi = projector on the top eigenvectors of D P D^T); errors in-sample (in48) and held-out (ho48), with
  the fit means in the private bias. fc1: PS (uncentred, ridge 1e-4) of the kept rows; spectra and held-out errors.
Read-only inputs; writes only under this scratch directory. Diagnostic, unregistered.
"""
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod')
WEIGHTS = ROOT / 'weights/dinov2/dinov2_vitl14_pretrain.pth'
STATS_IN = ROOT / 'alloc/VOD-E020_alloc_stats_in48/input_stats.pt'
STATS_HO = ROOT / 'alloc/VOD-E020_alloc_stats_ho48/input_stats.pt'
OUT = Path(__file__).resolve().parent / 'out'
F64 = torch.float64
KGRID = (4096, 3584, 3072, 2560, 2048, 1536)
REVAL = (0, 15, 50, 101, 150, 200, 300)
RIDGE_EPS = (1e-9, 0.1)
PS_EPS = 1e-4
RSS_CAP_GB = 2.8


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9      # macOS: bytes


def guard(tag: str) -> None:
    if rss_gb() > RSS_CAP_GB:
        raise MemoryError(f'{tag}: max RSS {rss_gb():.2f} GB > {RSS_CAP_GB}')


def ridge_spd(C: torch.Tensor, eps: float) -> torch.Tensor:
    n = C.shape[0]
    return C + (eps * float(C.diagonal().sum()) / n) * torch.eye(n, dtype=F64)


def tr_quad(R: torch.Tensor, S: torch.Tensor, w=None) -> float:
    """tr(diag(w) R S R^T) (S may be float32: the product is formed in S's dtype, summed in float64)."""
    Rs = R.to(S.dtype)
    Q = ((Rs @ S) * Rs).to(F64)
    return float(Q.sum() if w is None else (Q.sum(1) * w).sum())


def joint_obs(Ws, Sigs, n_steps: int, damp: float = 0.01, compact: float = 0.75):
    """Greedy joint OBS removal of common fc2 input columns for several applications (same rule as
    widthprune.obs_path per application; the step removes argmin_j sum_u ||V_u[:, j]||^2 / Hinv_u[j, j]).
    H_u = Sigma_u + delta_u I is formed on the selected subset at each refresh (not stored)."""
    m = Sigs[0].shape[0]
    deltas = [damp * float(S.diagonal().mean()) for S in Sigs]
    everyone = torch.arange(m)

    def refresh(sel):
        keep = torch.zeros(m, dtype=torch.bool)
        keep[sel] = True
        rem = everyone[~keep]
        st = []
        for W, S, dl in zip(Ws, Sigs, deltas):
            Hsel = S[sel]
            Hss = Hsel[:, sel].clone()
            Hss.diagonal().add_(dl)
            Hinv = torch.cholesky_inverse(torch.linalg.cholesky(Hss))
            del Hss
            Hinv = (Hinv + Hinv.T) / 2
            V = W[:, sel].clone()
            if len(rem):
                V += (W[:, rem] @ Hsel[:, rem].T) @ Hinv
            del Hsel
            st.append([Hinv, V])
        return st

    idx = everyone.clone()
    st = refresh(idx)
    alive = torch.ones(m, dtype=torch.bool)
    order, incr = [], []
    for s in range(n_steps):
        sc = sum((V * V).sum(0) / Hinv.diagonal() for Hinv, V in st)
        sc[~alive] = math.inf
        j = int(torch.argmin(sc))
        order.append(int(idx[j]))
        incr.append(float(sc[j]))
        for pair in st:
            Hinv, V = pair
            c = Hinv[:, j].clone()
            p = float(c[j])
            V.addr_(V[:, j].clone(), c, alpha=-1.0 / p)
            Hinv.addr_(c, c, alpha=-1.0 / p)
        alive[j] = False
        if s + 1 < n_steps and int(alive.sum()) <= compact * len(alive):
            idx = idx[alive]
            alive = torch.ones(len(idx), dtype=torch.bool)
            del st
            st = refresh(idx)
    del st
    return np.asarray(order), np.asarray(incr)


def mom(obj, k, which, perm=None):
    C = obj['stats'][k][which].to(F64)
    mu = obj['means'][k][which].to(F64)
    if perm is not None:
        C = C[perm][:, perm]
        mu = mu[perm]
    return C, mu


def main(argc: int, *argv: str) -> int:
    import signal
    signal.alarm(880)                       # hard 15-min wall-clock limit (SIGALRM terminates)
    torch.set_num_threads(2)
    a, b = int(argv[1]), int(argv[2])
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / f'pair_{a}_{b}.log', 'w')

    def say(msg):
        line = f'[{time.time() - t0:7.1f}s rss {rss_gb():.2f}GB] {msg}'
        print(line, flush=True)
        log.write(line + '\n')
        log.flush()

    sd = torch.load(str(WEIGHTS), map_location='cpu', weights_only=True, mmap=True)
    g = lambda k, n: sd[f'blocks.{k}.{n}'].to(F64).clone()
    W1 = {u: g(k, 'mlp.fc1.weight') for u, k in (('a', a), ('b', b))}
    W2 = {u: g(k, 'mlp.fc2.weight') for u, k in (('a', a), ('b', b))}
    g2 = {u: g(k, 'ls2.gamma') for u, k in (('a', a), ('b', b))}
    S = W1['a'] @ W1['b'].T + W2['a'].T @ W2['b']
    rows, cols = linear_sum_assignment(S.numpy(), maximize=True)
    mp = torch.as_tensor(cols[np.argsort(rows)])
    del S
    W1['b'] = W1['b'][mp]
    W2['b'] = W2['b'][:, mp]
    say(f'pair ({a},{b}): I3 MLP alignment, units moved {int((mp != torch.arange(len(mp))).sum())}')
    sin = torch.load(str(STATS_IN), map_location='cpu', weights_only=True, mmap=True)
    sho = torch.load(str(STATS_HO), map_location='cpu', weights_only=True, mmap=True)
    Sig_in, mu_in, Sig_ho, mu_ho, o_ho = {}, {}, {}, {}, {}
    C1_in, C1_ho = {}, {}
    for u, k in (('a', a), ('b', b)):
        perm = mp if u == 'b' else None
        C, mu = mom(sin, k, 'fc2', perm)
        Sig_in[u] = C - torch.outer(mu, mu)
        mu_in[u] = mu
        C, mu = mom(sho, k, 'fc2', perm)
        Sig_ho[u] = C - torch.outer(mu, mu)
        mu_ho[u] = mu
        o = mu_ho[u] - mu_in[u]
        Sig_ho[u] = (Sig_ho[u] + torch.outer(o, o)).to(torch.float32)   # around the fit mean (bias uses it)
        del C
        C1_in[u] = mom(sin, k, 'fc1')[0]
        C1_ho[u] = mom(sho, k, 'fc1')[0]
    del sin, sho, sd
    import gc
    gc.collect()
    guard('stats')
    m, d = W2['a'].shape[1], W2['a'].shape[0]
    rec = dict(pair=[a, b], d=d, m=m, kgrid=list(KGRID), reval=list(REVAL), ridge_eps=list(RIDGE_EPS), ps_eps=PS_EPS,
               gamma2_meansq={u: float((g2[u] ** 2).mean()) for u in g2},
               energy_in={u: tr_quad(W2[u], Sig_in[u]) for u in W2},
               energy_ho={u: tr_quad(W2[u], Sig_ho[u]) for u in W2},
               energy_in_g={u: tr_quad(W2[u], Sig_in[u], g2[u] ** 2) for u in W2},
               energy_fc1_in={u: tr_quad(W1[u], C1_in[u]) for u in W1})
    say(f'energies {rec["energy_in"]}; gamma2 mean sq {rec["gamma2_meansq"]}')
    n_steps = m - min(KGRID)
    order, incr = joint_obs([W2['a'], W2['b']], [Sig_in['a'], Sig_in['b']], n_steps)
    say(f'joint OBS path: {n_steps} removals, damped increments sum {incr.sum():.4g}')
    guard('obs')
    rec['obs_incr_cum'] = {int(m - k): float(incr[:m - k].sum()) for k in KGRID}
    rows_out = []
    fc1_rows = []
    for k in KGRID:
        keep = torch.ones(m, dtype=torch.bool)
        keep[torch.as_tensor(order[:m - k], dtype=torch.long)] = False
        K = torch.nonzero(keep).flatten()
        P = torch.nonzero(~keep).flatten()
        for eps in RIDGE_EPS:
            What, Sch_in, Sch_ho, bc_in, bc_ho = {}, {}, {}, {}, {}
            for u in ('a', 'b'):
                W = W2[u]
                SKK = Sig_in[u][K][:, K]
                if len(P):
                    SKP = Sig_in[u][K][:, P]
                    lam = eps * float(SKK.diagonal().mean())
                    Lr = torch.linalg.cholesky(SKK + lam * torch.eye(len(K), dtype=F64))
                    A = torch.cholesky_solve(SKP @ W[:, P].T, Lr).T
                    del Lr, SKP
                else:
                    A = torch.zeros(d, len(K), dtype=F64)
                What[u] = W[:, K] + A
                R = torch.zeros_like(W)
                R[:, P] = W[:, P]
                R[:, K] = -A
                Sch_in[u], Sch_ho[u] = tr_quad(R, Sig_in[u]), tr_quad(R, Sig_ho[u])
                R[:, K] = 0
                bc_in[u], bc_ho[u] = tr_quad(R, Sig_in[u]), tr_quad(R, Sig_ho[u])
                del R, A, SKK
            # PS tie of the compensated targets in the metric S_KK (ridged)
            Ca = ridge_spd(Sig_in['a'][K][:, K], PS_EPS)
            Cdiff = ridge_spd(Sig_in['b'][K][:, K], PS_EPS)          # = Cb for now
            L = torch.linalg.cholesky(Ca + Cdiff)
            Cdiff.neg_().add_(Ca)                                     # Ca - Cb
            Y = torch.linalg.solve_triangular(L, Ca, upper=False)     # P = Ca (Ca + Cb)^-1 Cb = Ca - Y^T Y
            Dh = What['a'] - What['b']
            DY = Dh @ Y.T
            M = Dh @ Ca @ Dh.T - DY @ DY.T
            del Y, DY, Ca
            M = (M + M.T) / 2
            lam_, U = torch.linalg.eigh(M)
            lam_, U = lam_.flip(0).clamp_min(0), U.flip(1)
            tails = torch.cat([torch.flip(torch.cumsum(torch.flip(lam_, [0]), 0), [0]), torch.zeros(1, dtype=F64)])
            del M
            guard(f'k{k} ps')
            for r in REVAL:
                n = min(2 * r, d, len(K))
                Ua, Ub = U[:, :r], U[:, r:n]
                Da = Ua @ (Ua.T @ Dh)
                Db = -(Ub @ (Ub.T @ Dh))
                F = Dh - (Da - Db)
                corr = torch.cholesky_solve(Cdiff @ F.T, L).T / 2
                Ws = (What['a'] - Da + What['b'] - Db) / 2 + corr
                row = dict(pair=f'{a}-{b}', k=k, ridge_eps=eps, r=r, n=n, ps_tail_in=float(tails[n]))
                for u, Dl in (('a', Da), ('b', Db)):
                    We = Ws + Dl
                    E_t = What[u] - We
                    row[f'tie_in_{u}'] = tr_quad(E_t, Sig_in[u][K][:, K])
                    R = W2[u].clone()
                    R[:, K] -= We
                    row[f'tot_in_{u}'] = tr_quad(R, Sig_in[u])
                    row[f'tot_ho_{u}'] = tr_quad(R, Sig_ho[u])
                    row[f'tot_ho_g_{u}'] = tr_quad(R, Sig_ho[u], g2[u] ** 2)
                    row[f'sch_in_{u}'] = Sch_in[u]
                    row[f'sch_ho_{u}'] = Sch_ho[u]
                    row[f'bc_in_{u}'] = bc_in[u]
                    row[f'bc_ho_{u}'] = bc_ho[u]
                    del R, We, E_t
                rows_out.append(row)
                del Ua, Ub, Da, Db, F, corr, Ws
            rec.setdefault('ps_tails', {})[f'{k}|{eps:g}'] = tails[:min(len(tails), 1025)].tolist()[::1]
            del L, Cdiff, U, lam_, Dh, What
            gc.collect()
            guard(f'k{k} eval')
            say(f'k {k} eps {eps:g}: Schur in a/b {Sch_in["a"]:.4g}/{Sch_in["b"]:.4g} ho {Sch_ho["a"]:.4g}/'
                f'{Sch_ho["b"]:.4g}; ps tail r101 {float(tails[min(202, len(tails) - 1)]):.4g}')
        # fc1 PS of the kept rows (uncentred, ridge 1e-4), spectra + held-out at REVAL
        Ca = ridge_spd(C1_in['a'], PS_EPS)
        Cb = ridge_spd(C1_in['b'], PS_EPS)
        L = torch.linalg.cholesky(Ca + Cb)
        Pm = torch.linalg.solve_triangular(L, Ca, upper=False).T @ torch.linalg.solve_triangular(L, Cb, upper=False)
        Pm = (Pm + Pm.T) / 2
        e, Q = torch.linalg.eigh(Pm)
        r_ = e.clamp_min(1e-15 * float(e.max())).sqrt()
        Ph, Pih = (Q * r_) @ Q.T, (Q / r_) @ Q.T
        D1 = W1['a'][K] - W1['b'][K]
        Uu, s, Vt = torch.linalg.svd(D1 @ Ph, full_matrices=False)
        s2 = s ** 2
        tails1 = torch.cat([torch.flip(torch.cumsum(torch.flip(s2, [0]), 0), [0]), torch.zeros(1, dtype=F64)])
        for r in REVAL + (206, 409):
            n = min(2 * r, d)
            VtP = Vt[:n] @ Pih
            Da = (Uu[:, :r] * s[:r]) @ VtP[:r]
            Db = -((Uu[:, r:n] * s[r:n]) @ VtP[r:n])
            F = D1 - (Da - Db)
            corr = torch.cholesky_solve((Ca - Cb) @ F.T, L).T / 2
            Ws = (W1['a'][K] - Da + W1['b'][K] - Db) / 2 + corr
            fr = dict(pair=f'{a}-{b}', k=k, r=r, tail_in=float(tails1[n]),
                      E_in=sum(tr_quad(W1[u][K] - Ws - Dl, C1_in[u]) for u, Dl in (('a', Da), ('b', Db))),
                      E_ho=sum(tr_quad(W1[u][K] - Ws - Dl, C1_ho[u]) for u, Dl in (('a', Da), ('b', Db))),
                      energy_rows_in=sum(tr_quad(W1[u][K], C1_in[u]) for u in ('a', 'b')))
            fc1_rows.append(fr)
        say(f'k {k} fc1: tail r0 {float(tails1[0]):.4g} r101 {float(tails1[202]):.4g} r206 {float(tails1[412]):.4g}')
        del Ca, Cb, L, Pm, Q, Ph, Pih, D1, Uu, s, Vt
    rec['rows'] = rows_out
    rec['fc1_rows'] = fc1_rows
    rec['seconds'] = time.time() - t0
    rec['max_rss_gb'] = rss_gb()
    rec['inputs'] = dict(weights=str(WEIGHTS), stats_in=str(STATS_IN), stats_ho=str(STATS_HO))
    with open(OUT / f'pair_{a}_{b}.json', 'w') as f:
        json.dump(rec, f)
    say(f'done; wrote {OUT / f"pair_{a}_{b}.json"}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
