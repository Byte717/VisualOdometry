"""E6e (SPEC_E6.md): E6b with restarts of collapsed nets. Derived from e6_lead.py.\nE6 (SPEC_E6.md): (a) compress the gradient-written update instead of the weights; (b) equal-parameter
routed experts. Usage: e6_lead.py a|b
"""
import itertools
import time

import numpy as np
import torch

import common as C

TUNE, FINAL = [100, 101, 102], list(range(10))
RHOS = [0.05, 0.1, 0.2, 0.3]


# ----------------------------------------------------------------------------- E6a

def train_net(D, widths, lr, steps, seed):
    m = C.MLP(D['d_in'], widths, D['n_out'], seed=seed)
    W0 = [L.weight.detach().clone() for L in m.layers]
    genergy = [0.0] * len(m.layers)

    def hook(_, mm):
        for i, L in enumerate(mm.layers):
            genergy[i] += float(L.weight.grad.pow(2).sum())

    C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], C.Batches(len(D['Xtr']), 64, seed), steps, lr, hook=hook)
    return m, W0, genergy


def svd_trunc(M, r):
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    return (U[:, :r] * S[:r]) @ Vh[:r]


def prune_keep(M, k):
    if k >= M.numel():
        return M.clone()
    thr = M.abs().flatten().kthvalue(M.numel() - k).values
    return torch.where(M.abs() > thr, M, torch.zeros_like(M))


def energy_rank(M, frac=0.9):
    S2 = torch.linalg.svdvals(M).pow(2)
    c = torch.cumsum(S2, 0) / S2.sum()
    return int((c < frac).sum()) + 1


@torch.no_grad()
def compressed_acc(m, W0, rho, arm, D):
    saved = [L.weight.detach().clone() for L in m.layers]
    stored = full = 0
    for L, w0 in zip(m.layers, W0):
        W = L.weight.detach()
        mm, nn_ = W.shape
        r = max(1, round(rho * min(mm, nn_)))
        k = min(r * (mm + nn_), mm * nn_)
        stored += k
        full += mm * nn_
        if arm == 'lr-W':
            L.weight.copy_(svd_trunc(W, r))
        elif arm == 'seed+lr-dW':
            L.weight.copy_(w0 + svd_trunc(W - w0, r))
        elif arm == 'prune-W':
            L.weight.copy_(prune_keep(W, k))
        elif arm == 'seed+prune-dW':
            L.weight.copy_(w0 + prune_keep(W - w0, k))
    va = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0]
    te = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0]
    for L, w in zip(m.layers, saved):
        L.weight.copy_(w)
    return va, te, stored / full


def run_a(rec):
    widths = [64] * 5
    for task in ['digits10', 'planted', 'global']:
        best, best_val = None, -1
        for lr, steps in itertools.product([0.01, 0.03, 0.1], [2000, 4000]):
            vals = []
            for s in TUNE:
                D = C.TASKS[task](s)
                m, _, _ = train_net(D, widths, lr, steps, s)
                vals.append(C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0])
            rec.write(part='a', kind='tune', task=task, lr=lr, steps=steps, val=float(np.mean(vals)))
            if np.mean(vals) > best_val:
                best, best_val = (lr, steps), float(np.mean(vals))
        lr, steps = best
        print(task, 'picked', best, round(best_val, 4), flush=True)
        for s in FINAL:
            D = C.TASKS[task](s)
            t0 = time.time()
            m, W0, gE = train_net(D, widths, lr, steps, s)
            va, te = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0], C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0]
            ranks = [{'layer': i, 'erank_W': energy_rank(L.weight.detach()), 'erank_dW': energy_rank(L.weight.detach() - w0),
                      'shape': list(L.weight.shape), 'grad_energy': gE[i]} for i, (L, w0) in enumerate(zip(m.layers, W0))]
            rec.write(part='a', kind='full', task=task, seed=s, lr=lr, steps=steps, val=va, test=te, layers=ranks,
                      train_s=round(time.time() - t0, 2))
            for rho in RHOS:
                for arm in ['lr-W', 'seed+lr-dW', 'prune-W', 'seed+prune-dW']:
                    cva, cte, frac = compressed_acc(m, W0, rho, arm, D)
                    rec.write(part='a', kind='compressed', task=task, seed=s, rho=rho, arm=arm, val=cva, test=cte,
                              stored_frac=frac)
            print(task, s, 'full', round(te, 4), flush=True)


# ----------------------------------------------------------------------------- E6b

def regions(D, seed):
    from sklearn.cluster import KMeans
    from sklearn.tree import DecisionTreeClassifier
    km = KMeans(4, n_init=10, random_state=seed).fit(D['Xtr'].numpy())
    tree = DecisionTreeClassifier(max_depth=6, random_state=seed).fit(D['Xtr'].numpy(), km.labels_)
    r = {'tr': km.labels_, 'va': tree.predict(D['Xva'].numpy()), 'te': tree.predict(D['Xte'].numpy())}
    agree_va = float((tree.predict(D['Xva'].numpy()) == km.predict(D['Xva'].numpy())).mean())
    return r, agree_va


RESTARTS = []


def train_on(D, idx, width, lr, seed, steps=4000):
    """E6e: retrain from a new seed if accuracy on the net's own training shard is below 0.6."""
    sel = torch.arange(len(D['Xtr'])) if idx is None else torch.as_tensor(idx)
    for attempt in range(4):
        s = seed + 1000 * attempt
        m = C.MLP(D['d_in'], [width], D['n_out'], seed=s)
        C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], C.Batches(len(D['Xtr']), 64, s, idx=idx), steps, lr)
        if C.evaluate(m, D['Xtr'][sel], D['ytr'][sel], D['n_out'])[0] >= 0.6:
            break
    RESTARTS.append(attempt)
    return m


@torch.no_grad()
def routed_acc(models, reg, X, y, n_out):
    correct = 0
    for j, m in enumerate(models):
        sel = torch.as_tensor(reg == j)
        if sel.sum() == 0:
            continue
        out = m(X[sel])
        pred = (out > 0).long() if n_out == 1 else out.argmax(-1)
        correct += int((pred == y[sel]).sum())
    return correct / len(y)


def arm_b(arm, D, lr, seed, reg):
    if arm == 'single16':
        m = train_on(D, None, 16, lr, seed)
        return (C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0], C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0],
                C.n_params(m))
    width = 4 if arm == 'experts4x4' else 16
    models = [train_on(D, np.where(reg['tr'] == j)[0], width, lr, seed * 10 + j) for j in range(4)]
    return (routed_acc(models, reg['va'], D['Xva'], D['yva'], D['n_out']),
            routed_acc(models, reg['te'], D['Xte'], D['yte'], D['n_out']), sum(C.n_params(m) for m in models))


def run_b(rec):
    for task in ['planted', 'global', 'digits2']:
        for arm in ['single16', 'experts4x4', 'experts4x16']:
            best, best_val = None, -1
            for lr in [0.01, 0.03, 0.1]:
                vals = []
                for s in TUNE:
                    D = C.TASKS[task](s)
                    reg, _ = regions(D, s)
                    vals.append(arm_b(arm, D, lr, s, reg)[0])
                rec.write(part='b', kind='tune', task=task, arm=arm, lr=lr, val=float(np.mean(vals)))
                if np.mean(vals) > best_val:
                    best, best_val = lr, float(np.mean(vals))
            for s in FINAL:
                D = C.TASKS[task](s)
                reg, agree = regions(D, s)
                RESTARTS.clear()
                va, te, npar = arm_b(arm, D, best, s, reg)
                rec.write(part='b', kind='final', restarts=list(RESTARTS), task=task, arm=arm, seed=s, lr=best, val=va, test=te, params=npar,
                          router_val_agreement=agree, shard_sizes=np.bincount(reg['tr'], minlength=4).tolist())
            print(task, arm, 'lr', best, flush=True)


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    rec = C.Recorder('e6e_restart_' + argv[1], [__file__, C.__file__])
    {'a': run_a, 'b': run_b}[argv[1]](rec)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
