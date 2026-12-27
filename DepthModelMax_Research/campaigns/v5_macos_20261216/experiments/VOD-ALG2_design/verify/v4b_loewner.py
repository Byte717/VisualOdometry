"""Verifier V4b: is the 'best' composed option better than wf for ANY downstream quadratic sensitivity? Builds the
per-application output-error covariance (fc2 part R Sigma_ho R^T + fc1 K-FAC part W_eff H W_eff^T, cross terms
ignored, held-out ho48) for wf and best, then reports (i) the fraction of output channels whose error is larger under
best, (ii) lambda_max of Sigma_wf^-1/2 Sigma_best Sigma_wf^-1/2 (<= 1 iff best <= wf for every PSD sensitivity G),
(iii) the worst rank-1 sensitivity ratio. Train statistics only; CPU float64; read-only inputs."""
import json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_weighted as V  # noqa: E402

F = torch.float64


def main(argc, *argv):
    import signal, numpy as np
    from scipy.optimize import linear_sum_assignment
    signal.alarm(880)
    torch.set_num_threads(2)
    a, b = int(argv[1]), int(argv[2])
    key = f'{a}-{b}'
    t0 = time.time()
    fr = json.load(open(V.HYB / 'hyb_frontier.json'))[key]
    order = json.load(open(V.HYB / f'pairq_{a}_{b}.json'))['order']
    opts = {'wf': (4096, fr['wf']['r1'], fr['wf']['r2']), 'best': (int(fr['best']['k']), fr['best']['r1'], fr['best']['r2'])}
    sd = torch.load(str(V.WEIGHTS), map_location='cpu', weights_only=True, mmap=True)
    g = lambda k, n: sd[f'blocks.{k}.{n}'].to(F).clone()
    W1 = {u: g(k, 'mlp.fc1.weight') for u, k in (('a', a), ('b', b))}
    b1 = {u: g(k, 'mlp.fc1.bias') for u, k in (('a', a), ('b', b))}
    W2 = {u: g(k, 'mlp.fc2.weight') for u, k in (('a', a), ('b', b))}
    S = W1['a'] @ W1['b'].T + W2['a'].T @ W2['b']
    rows, cols = linear_sum_assignment(S.numpy(), maximize=True)
    mp = torch.as_tensor(cols[np.argsort(rows)])
    W1['b'], b1['b'], W2['b'] = W1['b'][mp], b1['b'][mp], W2['b'][:, mp]
    del S, sd
    sin = torch.load(str(V.SIN), map_location='cpu', weights_only=True, mmap=True)
    sho = torch.load(str(V.SHO), map_location='cpu', weights_only=True, mmap=True)
    Sin, Sho, C1in, C1ho, mu1 = {}, {}, {}, {}, {}
    for u, k in (('a', a), ('b', b)):
        pm = mp if u == 'b' else torch.arange(4096)
        C = sin['stats'][k]['fc2'].to(F)[pm][:, pm]; mu = sin['means'][k]['fc2'].to(F)[pm]
        Sin[u] = C - torch.outer(mu, mu)
        C = sho['stats'][k]['fc2'].to(F)[pm][:, pm]; muh = sho['means'][k]['fc2'].to(F)[pm]
        o = muh - mu
        Sho[u] = (C - torch.outer(muh, muh) + torch.outer(o, o)).to(torch.float32)
        del C
        C1in[u] = sin['stats'][k]['fc1'].to(F); mu1[u] = sin['means'][k]['fc1'].to(F); C1ho[u] = sho['stats'][k]['fc1'].to(F)
    del sin, sho
    gm = {}
    for u in ('a', 'b'):
        Sx = C1in[u] - torch.outer(mu1[u], mu1[u])
        m = W1[u] @ mu1[u] + b1[u]
        s = ((W1[u] @ Sx) * W1[u]).sum(1).clamp_min(1e-12).sqrt()
        gm[u] = V.gelu_mom(m, s)
    cov = {}
    for nm, (k, r1, r2) in opts.items():
        keep = torch.ones(4096, dtype=torch.bool)
        keep[torch.as_tensor(order[:4096 - k], dtype=torch.long)] = False
        K = torch.nonzero(keep).flatten(); P = torch.nonzero(~keep).flatten()
        T = {}
        for u in ('a', 'b'):
            if len(P):
                SKK = Sin[u][K][:, K]; lam = 0.1 * float(SKK.diagonal().mean()); SKK.diagonal().add_(lam)
                Lr = torch.linalg.cholesky(SKK); del SKK
                T[u] = W2[u][:, K] + torch.cholesky_solve(Sin[u][K][:, P] @ W2[u][:, P].T, Lr).T
                del Lr
            else:
                T[u] = W2[u][:, K].clone()
        if r2 == 'untie':
            Weff = dict(T)
        else:
            Ca = V.ridge(Sin['a'][K][:, K], 1e-4); Cb = V.ridge(Sin['b'][K][:, K], 1e-4)
            x, y = V.ps_tie(T['a'], T['b'], Ca, Cb, int(r2)); Weff = {'a': x, 'b': y}
            del Ca, Cb
        if r1 != 'untie':
            Ca = V.ridge(C1in['a'], 1e-4); Cb = V.ridge(C1in['b'], 1e-4)
            x, y = V.ps_tie(W1['a'][K], W1['b'][K], Ca, Cb, int(r1)); E1 = {'a': W1['a'][K] - x, 'b': W1['b'][K] - y}
        for u in ('a', 'b'):
            R = W2[u].clone(); R[:, K] -= Weff[u]
            Rs = R.to(torch.float32)
            Cv = (Rs @ Sho[u] @ Rs.T).to(F)
            del R, Rs
            if r1 != 'untie':
                H = E1[u] @ C1ho[u] @ E1[u].T
                g1, g2 = gm[u][0][K], gm[u][1][K]
                dg = H.diagonal() * g2; H.mul_(g1[:, None]).mul_(g1[None, :]); H.diagonal().copy_(dg)
                Cv += Weff[u] @ H @ Weff[u].T
                del H
            cov[(nm, u)] = (Cv + Cv.T) / 2
        print(f'[{time.time()-t0:.0f}s rss {V.rss():.2f}] {nm} done', flush=True)
    res = dict(pair=key, opts={k: list(map(str, v)) for k, v in opts.items()})
    for u in ('a', 'b'):
        Cw, Cb_ = cov[('wf', u)], cov[('best', u)]
        dw, db = Cw.diagonal(), Cb_.diagonal()
        lw, Uw = torch.linalg.eigh(Cw)
        lw = lw.clamp_min(1e-12 * float(lw.max()))
        Wm = Uw / lw.sqrt()
        Mx = Wm.T @ Cb_ @ Wm
        ev = torch.linalg.eigvalsh((Mx + Mx.T) / 2)
        res[u] = dict(trace_wf=float(dw.sum()), trace_best=float(db.sum()), trace_ratio=float(db.sum() / dw.sum()),
                      frac_channels_best_worse=float((db > dw).float().mean()),
                      max_channel_ratio=float((db / dw.clamp_min(1e-15)).max()),
                      lambda_max_generalized=float(ev.max()), lambda_min_generalized=float(ev.min()),
                      n_directions_best_worse=int((ev > 1).sum()),
                      top_eig_wf=float(lw.max()), top_eig_best=float(torch.linalg.eigvalsh(Cb_).max()))
    res['seconds'] = time.time() - t0; res['max_rss_gb'] = V.rss()
    print(json.dumps(res, indent=1))
    json.dump(res, open(V.OUT / f'v4b_{a}_{b}.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
