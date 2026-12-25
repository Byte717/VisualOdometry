"""verify_E0_r1: independent re-derivation of the E0b / E0c numbers with different code paths.

E0b: full and shard optima from sklearn LogisticRegression (lbfgs, intercept as a penalised column,
     C = 1/lam_eff, which minimises sum logloss + lam_eff/2 |w|^2), own Hessian, own merges.
E0c: shard gradients via torch.func.grad on functional_call; Hessian-vector products via
     torch.func.jvp of the gradient, to test the SECOND-order prediction
     dL2 = -eta g_k.g_j + eta^2/2 g_j^T H_k g_j against the builder's measured change ('meas').
     If the builder's measurement is right, |meas - dL2| / |meas - dL1| must fall like eta.
Reads the builder's results/e0_theory.jsonl (read-only). Never reads the test split.
"""
import copy
import os

import numpy as np
import torch
from scipy.special import expit
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

import common as C

K = 4
LAM = 1e-3


def logi_H(X, w, lam_eff):
    p = expit(X @ w)
    return (X * (p * (1 - p))[:, None]).T @ X + lam_eff * np.eye(X.shape[1])


def logi_obj(X, y, w, lam_eff):
    z = X @ w
    return float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * lam_eff * w @ w)


def logi_grad(X, y, w, lam_eff):
    return X.T @ (expit(X @ w) - y) + lam_eff * w


def fit_lr(X, y, lam_eff):
    m = LogisticRegression(C=1.0 / lam_eff, fit_intercept=False, tol=1e-12, max_iter=100000,
                           solver='lbfgs')
    m.fit(X, y)
    return m.coef_.ravel().astype(np.float64)


def parts_of(kind, X, s):
    n = len(X)
    if kind == 'random':
        return [np.sort(p) for p in np.array_split(np.random.default_rng(90_000 + s).permutation(n), K)]
    if kind == 'sorted-x1':
        return [np.sort(p) for p in np.array_split(np.argsort(X[:, 0], kind='stable'), K)]
    lab = KMeans(K, n_init=10, random_state=s).fit_predict(X)
    return [np.flatnonzero(lab == j) for j in range(K)]


def check_e0b(rec, builder):
    for s in range(5):
        D = C.task_planted(s)
        Xtr = D['Xtr'].numpy().astype(np.float64)
        ytr = D['ytr'].numpy().astype(np.float64)
        Xa = np.hstack([Xtr, np.ones((len(Xtr), 1))])
        Xva = np.hstack([D['Xva'].numpy().astype(np.float64), np.ones((len(D['Xva']), 1))])
        yva = D['yva'].numpy()
        acc = lambda w: float(((Xva @ w > 0).astype(np.int64) == yva).mean())
        wf = fit_lr(Xa, ytr, LAM)
        # polish with exact Newton so lbfgs tolerance does not matter, and report the gradient norm before
        gn_lbfgs = float(np.linalg.norm(logi_grad(Xa, ytr, wf, LAM)))
        for _ in range(3):
            wf = wf - np.linalg.solve(logi_H(Xa, wf, LAM), logi_grad(Xa, ytr, wf, LAM))
        b_full = [r for r in builder if r['exp'] == 'E0b' and r['seed'] == s and r['merge'] == 'full'][0]
        rec.write(exp='E0b-full', seed=s, my_val_acc=acc(wf), b_val_acc=b_full['val_acc'],
                  my_w_norm=float(np.linalg.norm(wf)), b_w_norm=b_full['w_norm'], lbfgs_grad_norm=gn_lbfgs)
        for kind in ('random', 'kmeans-x', 'sorted-x1'):
            P = parts_of(kind, Xtr, s)
            Ws, Hs = [], []
            for p in P:
                wj = fit_lr(Xa[p], ytr[p], LAM / K)
                for _ in range(3):
                    wj = wj - np.linalg.solve(logi_H(Xa[p], wj, LAM / K), logi_grad(Xa[p], ytr[p], wj, LAM / K))
                Ws.append(wj)
                Hs.append(logi_H(Xa[p], wj, LAM / K))
            merges = {'avg': np.mean(Ws, 0), 'hess': np.linalg.solve(sum(Hs), sum(H @ w for H, w in zip(Hs, Ws)))}
            for mname, w in merges.items():
                w1 = w - np.linalg.solve(logi_H(Xa, w, LAM), logi_grad(Xa, ytr, w, LAM))
                br = [r for r in builder if r['exp'] == 'E0b' and r['seed'] == s and r['partition'] == kind
                      and r['merge'] == mname][0]
                rel = lambda v: float(np.linalg.norm(v - wf) / np.linalg.norm(wf))
                rec.write(exp='E0b-merge', seed=s, partition=kind, merge=mname,
                          my_rel=rel(w), b_rel=br['rel'], my_rel1=rel(w1), b_rel1=br['rel_1newton'],
                          my_acc=acc(w), b_acc=br['val_acc'], my_acc1=acc(w1), b_acc1=br['val_acc_1newton'],
                          shard_w_norms=[float(np.linalg.norm(x)) for x in Ws])
        print('E0b seed', s, 'checked', flush=True)


def bce(out, y):
    return torch.nn.functional.binary_cross_entropy_with_logits(out, y.to(out.dtype))


def check_e0c(rec, builder):
    from torch.func import functional_call, grad, jvp
    ETAS = [1e-1, 1e-2, 1e-3, 1e-4]
    for s in range(5):
        D = C.task_planted(s)
        base = C.MLP(D['d_in'], [32, 32], D['n_out'], seed=s)
        steps, vacc = C.train_to_target(base, D, 0.80, lr=0.05, seed=s)
        b_base = [r for r in builder if r['exp'] == 'E0c' and r['kind'] == 'base' and r['seed'] == s][0]
        m = copy.deepcopy(base).to(torch.float64)
        names = [nm for nm, _ in m.named_parameters()]
        shapes = [p.shape for _, p in m.named_parameters()]
        sizes = [p.numel() for _, p in m.named_parameters()]
        theta0 = torch.cat([p.detach().reshape(-1) for p in m.parameters()]).clone()

        def unflat(v):
            out, i = {}, 0
            for nm, sh, sz in zip(names, shapes, sizes):
                out[nm] = v[i:i + sz].reshape(sh)
                i += sz
            return out

        X = D['Xtr'].to(torch.float64)
        y = D['ytr']

        def L(v, idx):
            return bce(functional_call(m, unflat(v), (X[idx],)), y[idx])

        with torch.no_grad():
            Hh = base.hidden(D['Xtr'])[-1].numpy()
        lab = KMeans(K, n_init=10, random_state=s).fit_predict(Hh)
        P = {'kmeans-h': [np.flatnonzero(lab == j) for j in range(K)],
             'random': parts_of('random', D['Xtr'].numpy(), s),
             'kmeans-x': parts_of('kmeans-x', D['Xtr'].numpy(), s)}
        for pname, parts in P.items():
            idx = [torch.as_tensor(p) for p in parts]
            gs = [grad(L)(theta0, i) for i in idx]
            Gm = torch.stack(gs) @ torch.stack(gs).T
            off = float(Gm.sum() - torch.diagonal(Gm).sum())
            c_lit = off / float(torch.diagonal(Gm).sum())
            b_al = [r for r in builder if r['exp'] == 'E0c' and r['kind'] == 'align' and r['seed'] == s
                    and r['partition'] == pname and r['dtype'] == 'torch.float64'][0]
            rec.write(exp='E0c-align', seed=s, partition=pname, my_c_lit=c_lit, b_c_lit=b_al['c_spec_literal'],
                      my_grad_sq=[float(g @ g) for g in gs], b_grad_sq=b_al['grad_sq'],
                      steps=steps, b_steps=b_base['steps_to_80'], vacc=vacc, b_vacc=b_base['base_val_acc'])
            # curvature terms g_j^T H_k g_j via jvp of the gradient (forward-over-reverse)
            for j in range(K):
                for k in range(K):
                    _, Hg = jvp(lambda v: grad(L)(v, idx[k]), (theta0,), (gs[j],))
                    q = float(gs[j] @ Hg)
                    with torch.no_grad():
                        L0 = float(L(theta0, idx[k]))
                    for eta in ETAS:
                        with torch.no_grad():
                            my_meas = float(L(theta0 - eta * gs[j], idx[k])) - L0
                        d1 = -eta * float(gs[k] @ gs[j])
                        d2 = d1 + 0.5 * eta ** 2 * q
                        br = [r for r in builder if r['exp'] == 'E0c' and r['kind'] == 'pair' and r['seed'] == s
                              and r['partition'] == pname and r['dtype'] == 'torch.float64' and r['eta'] == eta
                              and r['j'] == j and r['k'] == k][0]
                        rec.write(exp='E0c-pair', seed=s, partition=pname, eta=eta, j=j, k=k,
                                  my_meas=my_meas, b_meas=br['meas'], b_pred=br['pred'], my_pred1=d1,
                                  my_pred2=d2, gHg=q, err1=abs(br['meas'] - d1), err2=abs(br['meas'] - d2))
        print('E0c seed', s, 'checked', flush=True)


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    torch.manual_seed(0)
    rec = C.Recorder('verify_E0_r1_indep', [os.path.abspath(__file__), C.__file__])
    builder = C.read_jsonl('e0_theory')
    rec.write(exp='run_start')
    check_e0b(rec, builder)
    check_e0c(rec, builder)
    rec.write(exp='run_end', status='ok')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
