"""HYB worked example, part 2: fc1 tie error of a composed (width-pruned + PS-tied) pair MLP expressed in MLP-output
(fc2-output) units, so that fc1 and fc2 moves of one pair share a currency.

Transfer (first order, K-FAC-style factorisation, DERIVED approximation): the fc1 pre-activation error dz = E1 x feeds
GELU and fc2, so the MLP-output error is W2_K (g'(z) * dz); with g' independent of x and of the error direction,
  E||W2_K (g' * E1 x)||^2 ~= tr(Q E1 C1 E1^T),  Q = (W2_K^T W2_K) o (g1 g1^T + diag(g2 - g1^2)),
g1 = E[g'(z_j)], g2 = E[g'(z_j)^2] under a per-unit Gaussian z_j ~ N(m_j, s_j^2) whose m_j, s_j are EXACT from the fc1
input moments (m = W1 mu_x + b1, s^2 = diag(W1 Sigma_x W1^T)); checked by predicting E[GELU(z_j)] against the measured
fc2-input mean. Joint OBS keep sets as in hyb_pair.py (recomputed; order saved). CPU float64, read-only inputs.
"""
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hyb_pair as HP  # noqa: E402

F64 = torch.float64
R1 = (0, 10, 25, 50, 75, 101, 150, 206, 250, 300, 409)


def gelu_moments(m: torch.Tensor, s: torch.Tensor, n: int = 80):
    x, w = np.polynomial.hermite.hermgauss(n)
    x = torch.as_tensor(x, dtype=F64)
    w = torch.as_tensor(w, dtype=F64) / math.sqrt(math.pi)
    z = m[:, None] + math.sqrt(2.0) * s[:, None] * x[None, :]
    Phi = 0.5 * (1 + torch.erf(z / math.sqrt(2.0)))
    phi = torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    gp = Phi + z * phi
    g = z * Phi
    return (gp * w).sum(1), (gp * gp * w).sum(1), (g * w).sum(1), (g * g * w).sum(1)


def main(argc: int, *argv: str) -> int:
    import signal
    signal.alarm(880)
    torch.set_num_threads(2)
    a, b = int(argv[1]), int(argv[2])
    t0 = time.time()
    out = HP.OUT
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / f'pairq_{a}_{b}.log', 'w')

    def say(msg):
        line = f'[{time.time() - t0:7.1f}s rss {HP.rss_gb():.2f}GB] {msg}'
        print(line, flush=True)
        log.write(line + '\n')
        log.flush()

    sd = torch.load(str(HP.WEIGHTS), map_location='cpu', weights_only=True, mmap=True)
    g = lambda k, n: sd[f'blocks.{k}.{n}'].to(F64).clone()
    W1 = {u: g(k, 'mlp.fc1.weight') for u, k in (('a', a), ('b', b))}
    b1 = {u: g(k, 'mlp.fc1.bias') for u, k in (('a', a), ('b', b))}
    W2 = {u: g(k, 'mlp.fc2.weight') for u, k in (('a', a), ('b', b))}
    S = W1['a'] @ W1['b'].T + W2['a'].T @ W2['b']
    rows, cols = linear_sum_assignment(S.numpy(), maximize=True)
    mp = torch.as_tensor(cols[np.argsort(rows)])
    del S
    W1['b'], b1['b'], W2['b'] = W1['b'][mp], b1['b'][mp], W2['b'][:, mp]
    sin = torch.load(str(HP.STATS_IN), map_location='cpu', weights_only=True, mmap=True)
    sho = torch.load(str(HP.STATS_HO), map_location='cpu', weights_only=True, mmap=True)
    Sig2 = {}
    C1_in, C1_ho, mu1, mu2_meas, c2_meas = {}, {}, {}, {}, {}
    for u, k in (('a', a), ('b', b)):
        perm = mp if u == 'b' else None
        C, mu = HP.mom(sin, k, 'fc2', perm)
        Sig2[u] = C - torch.outer(mu, mu)
        mu2_meas[u], c2_meas[u] = mu, C.diagonal().clone()
        del C
        C1_in[u], mu1[u] = HP.mom(sin, k, 'fc1')
        C1_ho[u] = HP.mom(sho, k, 'fc1')[0]
    del sin, sho, sd
    order, incr = HP.joint_obs([W2['a'], W2['b']], [Sig2['a'], Sig2['b']], 4096 - min(HP.KGRID))
    del Sig2
    say('joint OBS recomputed')
    gm = {}
    check = {}
    for u in ('a', 'b'):
        Sx = C1_in[u] - torch.outer(mu1[u], mu1[u])
        m = W1[u] @ mu1[u] + b1[u]
        s = ((W1[u] @ Sx) * W1[u]).sum(1).clamp_min(1e-12).sqrt()
        g1, g2, e1, e2 = gelu_moments(m, s)
        gm[u] = (g1, g2)
        rel = (e1 - mu2_meas[u]).abs() / (mu2_meas[u].abs() + 1e-3)
        check[u] = dict(mean_pred_vs_meas_corr=float(np.corrcoef(e1.numpy(), mu2_meas[u].numpy())[0, 1]),
                        msq_pred_vs_meas_corr=float(np.corrcoef(e2.numpy(), c2_meas[u].numpy())[0, 1]),
                        mean_abs_rel_err_median=float(rel.median()), g1_mean=float(g1.mean()), g2_mean=float(g2.mean()))
    say(f'Gaussian GELU check {check}')
    rows_out = []
    for k in HP.KGRID:
        keep = torch.ones(4096, dtype=torch.bool)
        keep[torch.as_tensor(order[:4096 - k], dtype=torch.long)] = False
        K = torch.nonzero(keep).flatten()
        Q = {}
        for u in ('a', 'b'):
            g1, g2 = gm[u][0][K], gm[u][1][K]
            WK = W2[u][:, K]
            G = WK.T @ WK
            dg = G.diagonal().clone()
            G.mul_(torch.outer(g1, g1))
            G.diagonal().copy_(dg * g2)
            Q[u] = G
            del WK
        Ca = HP.ridge_spd(C1_in['a'], HP.PS_EPS)
        Cb = HP.ridge_spd(C1_in['b'], HP.PS_EPS)
        L = torch.linalg.cholesky(Ca + Cb)
        Pm = torch.linalg.solve_triangular(L, Ca, upper=False).T @ torch.linalg.solve_triangular(L, Cb, upper=False)
        Pm = (Pm + Pm.T) / 2
        e, V = torch.linalg.eigh(Pm)
        r_ = e.clamp_min(1e-15 * float(e.max())).sqrt()
        Ph, Pih = (V * r_) @ V.T, (V / r_) @ V.T
        D1 = W1['a'][K] - W1['b'][K]
        U, s, Vt = torch.linalg.svd(D1 @ Ph, full_matrices=False)
        for r in R1:
            n = min(2 * r, 1024)
            VtP = Vt[:n] @ Pih
            Da = (U[:, :r] * s[:r]) @ VtP[:r]
            Db = -((U[:, r:n] * s[r:n]) @ VtP[r:n])
            F = D1 - (Da - Db)
            corr = torch.cholesky_solve((Ca - Cb) @ F.T, L).T / 2
            Ws = (W1['a'][K] - Da + W1['b'][K] - Db) / 2 + corr
            row = dict(pair=f'{a}-{b}', k=k, r1=r)
            for u, Dl in (('a', Da), ('b', Db)):
                E = W1[u][K] - Ws - Dl
                EC_in = E @ C1_in[u]
                EC_ho = E @ C1_ho[u]
                row[f'fc1_in_{u}'] = float((EC_in * E).sum())
                row[f'fc1_ho_{u}'] = float((EC_ho * E).sum())
                M_in = EC_in @ E.T
                M_ho = EC_ho @ E.T
                row[f'out_in_{u}'] = float((Q[u] * M_in).sum())
                row[f'out_ho_{u}'] = float((Q[u] * M_ho).sum())
                del E, EC_in, EC_ho, M_in, M_ho
            rows_out.append(row)
        say(f'k {k}: fc1 out-units in r0 {rows_out[-len(R1)]["out_in_a"] + rows_out[-len(R1)]["out_in_b"]:.4g} '
            f'r101 {[x for x in rows_out if x["k"] == k and x["r1"] == 101][0]["out_in_a"] + [x for x in rows_out if x["k"] == k and x["r1"] == 101][0]["out_in_b"]:.4g}')
        del Q, Ca, Cb, L, Pm, V, Ph, Pih, D1, U, s, Vt
        HP.guard(f'q k{k}')
    rec = dict(pair=[a, b], gelu_check=check, rows=rows_out, order=[int(x) for x in order],
               obs_incr=[float(x) for x in incr], seconds=time.time() - t0, max_rss_gb=HP.rss_gb())
    json.dump(rec, open(out / f'pairq_{a}_{b}.json', 'w'))
    say('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
