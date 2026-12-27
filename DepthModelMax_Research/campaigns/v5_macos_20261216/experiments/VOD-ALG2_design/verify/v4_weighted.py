"""Verifier V4: re-implement the pair-MLP option errors (wf, best, best_tied, best_full_width) for one pair and split
them per application, with and without the LayerScale gamma2^2 output weighting, and with the fc1 transfer Q formed
from the ORIGINAL kept fc2 columns (as in hyb_pair_q) or from the EFFECTIVE (compensated/tied) fc2 weights.
Train statistics only (in48 fit, ho48 evaluation). CPU float64, 2 threads, read-only inputs."""
import json, math, resource, signal, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod')
WEIGHTS = ROOT / 'weights/dinov2/dinov2_vitl14_pretrain.pth'
SIN = ROOT / 'alloc/VOD-E020_alloc_stats_in48/input_stats.pt'
SHO = ROOT / 'alloc/VOD-E020_alloc_stats_ho48/input_stats.pt'
HYB = Path('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/out')
OUT = Path(__file__).resolve().parent
F = torch.float64


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def ridge(C, eps):
    n = C.shape[0]
    return C + eps * float(C.diagonal().sum()) / n * torch.eye(n, dtype=F)


def quad(R, S, w=None):
    Rs = R.to(S.dtype)
    Q = ((Rs @ S) * Rs).to(F)
    return float(Q.sum() if w is None else (Q.sum(1) * w).sum())


def gelu_mom(m, s, n=80):
    x, w = np.polynomial.hermite.hermgauss(n)
    x = torch.as_tensor(x, dtype=F); w = torch.as_tensor(w, dtype=F) / math.sqrt(math.pi)
    z = m[:, None] + math.sqrt(2.0) * s[:, None] * x[None, :]
    gp = 0.5 * (1 + torch.erf(z / math.sqrt(2.0))) + z * torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    return (gp * w).sum(1), (gp * gp * w).sum(1)


def ps_tie(Ta, Tb, Ca, Cb, r):
    """PS tie of targets (Ta, Tb) (out x k) in metrics Ca, Cb (k x k, already ridged; Cb is overwritten); 2r split.
    J = tr(F P F^T), P = Ca (Ca+Cb)^-1 Cb = Ca - Ca (Ca+Cb)^-1 Ca, G = Pi_2r D (top eigenprojector of D P D^T)."""
    L = torch.linalg.cholesky(Ca + Cb)
    Y = torch.linalg.solve_triangular(L, Ca, upper=False)
    D = Ta - Tb
    DY = D @ Y.T
    M = (D @ Ca) @ D.T - DY @ DY.T
    del Y, DY
    M = (M + M.T) / 2
    lam, U = torch.linalg.eigh(M)
    U = U.flip(1)
    n = min(2 * r, D.shape[0], D.shape[1])
    Ua, Ub = U[:, :r], U[:, r:n]
    Da = Ua @ (Ua.T @ D)
    Db = -(Ub @ (Ub.T @ D))
    Fm = D - (Da - Db)
    Cb.neg_().add_(Ca)                                   # Ca - Cb
    Ws = (Ta - Da + Tb - Db) / 2 + torch.cholesky_solve(Cb @ Fm.T, L).T / 2
    return Ws + Da, Ws + Db


def main(argc, *argv):
    signal.alarm(880)
    torch.set_num_threads(2)
    a, b = int(argv[1]), int(argv[2])
    key = f'{a}-{b}'
    t0 = time.time()
    fr = json.load(open(HYB / 'hyb_frontier.json'))[key]
    order = json.load(open(HYB / f'pairq_{a}_{b}.json'))['order']
    opts = {'wf': (4096, fr['wf']['r1'], fr['wf']['r2'])}
    for nm in ('best', 'best_tied', 'best_full_width'):
        o = fr[nm]
        opts[nm] = (int(o['k']), o['r1'], o['r2'])
    sd = torch.load(str(WEIGHTS), map_location='cpu', weights_only=True, mmap=True)
    g = lambda k, n: sd[f'blocks.{k}.{n}'].to(F).clone()
    W1 = {u: g(k, 'mlp.fc1.weight') for u, k in (('a', a), ('b', b))}
    b1 = {u: g(k, 'mlp.fc1.bias') for u, k in (('a', a), ('b', b))}
    W2 = {u: g(k, 'mlp.fc2.weight') for u, k in (('a', a), ('b', b))}
    gam = {u: g(k, 'ls2.gamma') ** 2 for u, k in (('a', a), ('b', b))}
    S = W1['a'] @ W1['b'].T + W2['a'].T @ W2['b']
    rows, cols = linear_sum_assignment(S.numpy(), maximize=True)
    mp = torch.as_tensor(cols[np.argsort(rows)])
    W1['b'], b1['b'], W2['b'] = W1['b'][mp], b1['b'][mp], W2['b'][:, mp]
    sin = torch.load(str(SIN), map_location='cpu', weights_only=True, mmap=True)
    sho = torch.load(str(SHO), map_location='cpu', weights_only=True, mmap=True)
    Sin, Sho, muin, C1in, C1ho, mu1 = {}, {}, {}, {}, {}, {}
    for u, k in (('a', a), ('b', b)):
        pm = mp if u == 'b' else torch.arange(4096)
        C = sin['stats'][k]['fc2'].to(F)[pm][:, pm]; mu = sin['means'][k]['fc2'].to(F)[pm]
        Sin[u] = C - torch.outer(mu, mu); muin[u] = mu
        C = sho['stats'][k]['fc2'].to(F)[pm][:, pm]; muh = sho['means'][k]['fc2'].to(F)[pm]
        o = muh - mu
        Sho[u] = (C - torch.outer(muh, muh) + torch.outer(o, o)).to(torch.float32)
        del C
        C1in[u] = sin['stats'][k]['fc1'].to(F); mu1[u] = sin['means'][k]['fc1'].to(F)
        C1ho[u] = sho['stats'][k]['fc1'].to(F)
    del sin, sho, sd
    gm = {}
    for u in ('a', 'b'):
        Sx = C1in[u] - torch.outer(mu1[u], mu1[u])
        m = W1[u] @ mu1[u] + b1[u]
        s = ((W1[u] @ Sx) * W1[u]).sum(1).clamp_min(1e-12).sqrt()
        gm[u] = gelu_mom(m, s)
    print(f'[{time.time()-t0:.0f}s rss {rss():.2f}] loaded', flush=True)
    res = dict(pair=key, options={})
    for nm, (k, r1, r2) in opts.items():
        keep = torch.ones(4096, dtype=torch.bool)
        keep[torch.as_tensor(order[:4096 - k], dtype=torch.long)] = False
        K = torch.nonzero(keep).flatten(); P = torch.nonzero(~keep).flatten()
        T = {}
        import gc; gc.collect()
        for u in ('a', 'b'):
            if len(P):
                SKK = Sin[u][K][:, K]
                lam = 0.1 * float(SKK.diagonal().mean())
                SKK.diagonal().add_(lam)
                Lr = torch.linalg.cholesky(SKK)
                del SKK
                A = torch.cholesky_solve(Sin[u][K][:, P] @ W2[u][:, P].T, Lr).T
                T[u] = W2[u][:, K] + A
                del Lr, A
            else:
                T[u] = W2[u][:, K].clone()
        if r2 == 'untie':
            Weff = dict(T)
        else:
            Ca = ridge(Sin['a'][K][:, K], 1e-4); Cb = ridge(Sin['b'][K][:, K], 1e-4)
            Wa_, Wb_ = ps_tie(T['a'], T['b'], Ca, Cb, int(r2))
            Weff = {'a': Wa_, 'b': Wb_}
            del Ca, Cb
        rec = dict(k=k, r1=r1, r2=r2)
        for u in ('a', 'b'):
            R = W2[u].clone(); R[:, K] -= Weff[u]
            rec[f'e2_{u}'] = quad(R, Sho[u]); rec[f'e2g_{u}'] = quad(R, Sho[u], gam[u])
            rec[f'e2in_{u}'] = quad(R, Sin[u])
        # fc1
        if r1 == 'untie':
            for u in ('a', 'b'):
                for t in ('e1o', 'e1og', 'e1e', 'e1eg'):
                    rec[f'{t}_{u}'] = 0.0
        else:
            Ca = ridge(C1in['a'], 1e-4); Cb = ridge(C1in['b'], 1e-4)
            Wa1, Wb1 = ps_tie(W1['a'][K], W1['b'][K], Ca, Cb, int(r1))
            E = {'a': W1['a'][K] - Wa1, 'b': W1['b'][K] - Wb1}
            for u in ('a', 'b'):
                H = E[u] @ C1ho[u] @ E[u].T                       # k x k
                g1, g2 = gm[u][0][K], gm[u][1][K]
                dg = H.diagonal() * g2
                H.mul_(g1[:, None]).mul_(g1[None, :])
                H.diagonal().copy_(dg)                            # H = (g1 g1^T + diag(g2 - g1^2)) o M
                for t, Wm, w in (('e1o', W2[u][:, K], None), ('e1og', W2[u][:, K], gam[u]),
                                 ('e1e', Weff[u], None), ('e1eg', Weff[u], gam[u])):
                    rows_ = ((Wm @ H) * Wm).sum(1)                # (W H W^T)_oo = sum_jk W_oj W_ok H_jk
                    rec[f'{t}_{u}'] = float(rows_.sum() if w is None else (rows_ * w).sum())
                del H
            del Ca, Cb, E
        for t in ('e2', 'e2g', 'e2in', 'e1o', 'e1og', 'e1e', 'e1eg'):
            rec[t] = rec[f'{t}_a'] + rec[f'{t}_b']
        res['options'][nm] = rec
        print(f'[{time.time()-t0:.0f}s rss {rss():.2f}] {nm} {k},{r1},{r2}: e2 {rec["e2"]:.4f} e1o {rec["e1o"]:.4f} '
              f'| e2g {rec["e2g"]:.4f} e1og {rec["e1og"]:.4f} | e1e {rec["e1e"]:.4f} e1eg {rec["e1eg"]:.4f}', flush=True)
        json.dump(res, open(OUT / f'v4_{a}_{b}.partial.json', 'w'), indent=1)
        if rss() > 2.95:
            raise MemoryError('rss')
    wf = res['options']['wf']
    for nm, o in res['options'].items():
        o['ratio_plain'] = (o['e2'] + o['e1o']) / (wf['e2'] + wf['e1o'])
        o['ratio_gamma'] = (o['e2g'] + o['e1og']) / (wf['e2g'] + wf['e1og'])
        o['ratio_effQ'] = (o['e2'] + o['e1e']) / (wf['e2'] + wf['e1e'])
        o['ratio_gamma_effQ'] = (o['e2g'] + o['e1eg']) / (wf['e2g'] + wf['e1eg'])
        o['ratio_app_a_gamma'] = (o['e2g_a'] + o['e1eg_a']) / (wf['e2g_a'] + wf['e1eg_a'])
        o['ratio_app_b_gamma'] = (o['e2g_b'] + o['e1eg_b']) / (wf['e2g_b'] + wf['e1eg_b'])
    res['seconds'] = time.time() - t0; res['max_rss_gb'] = rss()
    json.dump(res, open(OUT / f'v4_{a}_{b}.json', 'w'), indent=1)
    for nm, o in res['options'].items():
        print(nm, {x: round(o[x], 3) for x in o if x.startswith('ratio')})
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
