"""E0: exact checks of the theory behind partition-and-merge (SPEC section E0).

E0a  Ridge regression split over K shards: plain average vs Gram-weighted ("RegMean") merge.
E0b  L2 logistic regression on the planted train split, split over K shards: plain average vs
     Hessian-weighted merge, then one and two full-data Newton steps from each merge.
E0c  First-order interference in the weak base MLP: one plain gradient step on shard j changes the
     mean loss of shard k by about -eta * gbar_k . gbar_j. Also the cross-shard alignment c.

No test split is read anywhere in this script (E0 needs none). The planted task's true
sub-population id g is used only for a diagnostic (adjusted Rand index, and a diagnostic-only
"oracle-g" alignment row); it never builds a shard that is used for anything else.

Operational marks, fixed BEFORE the first run (the SPEC states the claims but gives no numbers):
- E0a WORKS if, for every seed / target / partition, the RegMean merge satisfies
  max|w_merge - w_full| <= 1e-9 * max(1, max|w_full|)  (float64), AND on the extreme
  `sorted-x1` partition the plain average error is >= 1000 x the RegMean error for every seed.
  "Gap grows with heterogeneity" is reported as the number of seeds where the plain-average error
  is ordered random < kmeans-x < sorted-x1.
- E0b has no SPEC mark: descriptive only.
- E0c WORKS if, in float64 on k-means-h shards, the median relative error over all ordered pairs
  falls with eta at a log-log slope in [0.7, 1.3] (decades 1e-1 -> 1e-3) and is < 0.05 at
  eta = 1e-3. FAILS otherwise.

Usage (from code/):  python e0_theory.py run [a|b|c|all]     then     python e0_theory.py summary
"""
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.special import expit
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

import common as C

NAME = 'e0_theory'
K = 4
SEEDS = list(range(5))          # the task asks for 5 seeds (0-4); no tuning happens in E0
ETAS = [1e-1, 1e-2, 1e-3, 1e-4]


# ----------------------------------------------------------------------------- partitions

def partition(kind, X, n_shards, seed):
    """Index arrays of the shards. `X` is the matrix the partition is built from."""
    n = len(X)
    if kind == 'random':
        perm = np.random.default_rng(90_000 + seed).permutation(n)
        return [np.sort(p) for p in np.array_split(perm, n_shards)]
    if kind == 'sorted-x1':     # deliberately extreme: sort by the first coordinate, cut in K blocks
        order = np.argsort(X[:, 0], kind='stable')
        return [np.sort(p) for p in np.array_split(order, n_shards)]
    if kind in ('kmeans-x', 'kmeans-h'):
        lab = KMeans(n_shards, n_init=10, random_state=seed).fit_predict(X)
        return [np.flatnonzero(lab == j) for j in range(n_shards)]
    raise ValueError(kind)


def labels_of(parts, n):
    lab = np.empty(n, dtype=np.int64)
    for j, p in enumerate(parts):
        lab[p] = j
    return lab


# ----------------------------------------------------------------------------- E0a

def ridge(X, y, lam):
    d = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)


def e0a(rec, run_id, seeds):
    d, n, noise, lam = 20, 4000, 0.1, 1e-3
    I = np.eye(d)
    for s in seeds:
        rng = np.random.default_rng(50_000 + s)
        X = rng.normal(size=(n, d))
        w_star = rng.normal(size=d)
        eps = rng.normal(size=n)
        targets = {
            'linear': X @ w_star + noise * eps,                          # as specified
            'misspec': X @ w_star + (X[:, 0] ** 2 - 1.0) + noise * eps,  # extra: curved truth
        }
        for tname, y in targets.items():
            w_full = ridge(X, y, lam)
            scale = max(1.0, float(np.abs(w_full).max()))
            for kind, Kp in (('random', K), ('kmeans-x', K), ('sorted-x1', K), ('random-400', 400)):
                parts = partition('random' if kind == 'random-400' else kind, X, Kp, s)
                Ws, Gs, ns, conds = [], [], [], []
                for idx in parts:
                    Xj, yj = X[idx], y[idx]
                    G = Xj.T @ Xj
                    A = G + (lam / Kp) * I
                    Ws.append(np.linalg.solve(A, Xj.T @ yj))   # shard ridge with lam/K
                    Gs.append(G)
                    ns.append(len(idx))
                    conds.append(float(np.linalg.cond(A)))
                Ws = np.array(Ws)
                merges = {
                    'avg': Ws.mean(0),
                    'size-avg': (np.array(ns)[:, None] * Ws).sum(0) / n,
                    'regmean': np.linalg.solve(sum(Gs) + lam * I,
                                               sum((G + (lam / Kp) * I) @ w for G, w in zip(Gs, Ws))),
                }
                spread = float(np.mean([np.linalg.norm(w - w_full) for w in Ws]) / np.linalg.norm(w_full))
                for mname, w in merges.items():
                    err = w - w_full
                    rec.write(run=run_id, exp='E0a', seed=s, target=tname, partition=kind, K=Kp,
                              merge=mname, max_abs=float(np.abs(err).max()),
                              rel=float(np.linalg.norm(err) / np.linalg.norm(w_full)),
                              scale=scale, shard_spread_rel=spread, shard_sizes=ns,
                              max_cond=max(conds), lam=lam, noise=noise, n=n, d=d)
        print('E0a seed', s, 'done', flush=True)


# ----------------------------------------------------------------------------- E0b

def logi(X, y, w, lam_eff):
    """Sum-form L2 logistic loss f, gradient g, Hessian H. y in {0,1}; intercept is a column of X."""
    z = X @ w
    p = expit(z)
    f = float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * lam_eff * w @ w)
    g = X.T @ (p - y) + lam_eff * w
    H = (X * (p * (1 - p))[:, None]).T @ X + lam_eff * np.eye(X.shape[1])
    return f, g, H


def newton(X, y, lam_eff, w0=None, max_iter=300):
    """Damped Newton (Armijo backtracking) to convergence: Newton decrement^2 / 2 < 1e-14."""
    w = np.zeros(X.shape[1]) if w0 is None else w0.copy()
    for it in range(max_iter):
        f, g, H = logi(X, y, w, lam_eff)
        step = np.linalg.solve(H, g)
        dec = float(g @ step)
        if dec / 2 < 1e-14:
            return w, it, True, float(np.linalg.norm(g))
        t = 1.0
        while True:
            f_new = logi(X, y, w - t * step, lam_eff)[0]
            if f_new <= f - 0.25 * t * dec or t < 1e-12:
                break
            t *= 0.5
        w = w - t * step
    f, g, _ = logi(X, y, w, lam_eff)
    return w, max_iter, False, float(np.linalg.norm(g))


def pure_newton_step(X, y, lam, w):
    _, g, H = logi(X, y, w, lam)
    return w - np.linalg.solve(H, g)


def e0b(rec, run_id, seeds):
    lam = 1e-3
    for s in seeds:
        D = C.task_planted(s)
        Xtr = D['Xtr'].numpy().astype(np.float64)
        ytr = D['ytr'].numpy().astype(np.float64)
        Xva = D['Xva'].numpy().astype(np.float64)
        yva = D['yva'].numpy()
        n = len(Xtr)
        Xa = np.hstack([Xtr, np.ones((n, 1))])
        Xva_a = np.hstack([Xva, np.ones((len(Xva), 1))])

        def acc(w):
            return float(((Xva_a @ w > 0).astype(np.int64) == yva).mean())

        def objgap(w):
            return (logi(Xa, ytr, w, lam)[0] - f_full) / n

        w_full, it_full, ok_full, gn_full = newton(Xa, ytr, lam)
        f_full = logi(Xa, ytr, w_full, lam)[0]
        nw_full = float(np.linalg.norm(w_full))
        rec.write(run=run_id, exp='E0b', seed=s, partition='-', merge='full', rel=0.0, val_acc=acc(w_full),
                  objgap_per_ex=0.0, newton_iters=it_full, converged=ok_full, grad_norm=gn_full,
                  w_norm=nw_full, lam=lam)
        # reference: the zero vector (= the usual Newton start), and one / two Newton steps from it
        refs = {'zero': np.zeros_like(w_full)}
        for kind in ('random', 'kmeans-x', 'sorted-x1'):
            parts = partition(kind, Xtr, K, s)
            ari = float(adjusted_rand_score(D['gtr'].numpy(), labels_of(parts, n)))  # diagnostic only
            Ws, Hs, info = [], [], []
            for idx in parts:
                wj, itj, okj, gnj = newton(Xa[idx], ytr[idx], lam / K)
                _, _, Hj = logi(Xa[idx], ytr[idx], wj, lam / K)
                Ws.append(wj)
                Hs.append(Hj)
                info.append({'n': len(idx), 'iters': itj, 'converged': okj, 'grad_norm': gnj,
                             'val_acc': acc(wj), 'w_norm': float(np.linalg.norm(wj))})
            merges = {'avg': np.mean(Ws, 0),
                      'hess': np.linalg.solve(sum(Hs), sum(H @ w for H, w in zip(Hs, Ws)))}
            if kind == 'random':
                merges.update(refs)
            for mname, w in merges.items():
                w1 = pure_newton_step(Xa, ytr, lam, w)
                w2 = pure_newton_step(Xa, ytr, lam, w1)
                rel = lambda v: float(np.linalg.norm(v - w_full) / nw_full)
                rec.write(run=run_id, exp='E0b', seed=s, partition=kind if mname != 'zero' else '-',
                          merge=mname, rel=rel(w), val_acc=acc(w), objgap_per_ex=objgap(w),
                          rel_1newton=rel(w1), val_acc_1newton=acc(w1), objgap_1newton=objgap(w1),
                          rel_2newton=rel(w2), val_acc_2newton=acc(w2), objgap_2newton=objgap(w2),
                          shards=info, ari_with_g=ari, w_norm=float(np.linalg.norm(w)), lam=lam)
        print('E0b seed', s, 'done', flush=True)


# ----------------------------------------------------------------------------- E0c

def bce(out, y):
    """Same as common.loss_fn for n_out = 1, but the target takes the output's dtype.

    common.loss_fn casts the target with y.float(); with a float64 model that returns a float32
    loss (checked: dtype torch.float32), which would put a float32 rounding floor under the
    float64 check. Not a bug for common.py's own float32 use.
    """
    return torch.nn.functional.binary_cross_entropy_with_logits(out, y.to(out.dtype))


def flat_grad(model, X, y):
    model.zero_grad(set_to_none=True)
    loss = bce(model(X), y)
    loss.backward()
    return torch.cat([p.grad.reshape(-1) for p in model.parameters()]).detach().clone()


@torch.no_grad()
def mean_loss(model, X, y):
    return bce(model(X), y).item()


def alignment(gs):
    G = torch.stack(gs)
    M = G @ G.T
    diag = float(torch.diagonal(M).sum())
    off = float(M.sum()) - diag
    return off / diag, off / diag / (len(gs) - 1)


def e0c(rec, run_id, seeds):
    for s in seeds:
        D = C.task_planted(s)
        base = C.MLP(D['d_in'], [32, 32], D['n_out'], seed=s)
        steps, vacc = C.train_to_target(base, D, 0.80, lr=0.05, seed=s)
        with torch.no_grad():
            Hh = base.hidden(D['Xtr'])[-1].numpy()
        Xtr_np = D['Xtr'].numpy()
        n = len(Xtr_np)
        parts_all = {'kmeans-h': partition('kmeans-h', Hh, K, s),
                     'random': partition('random', Xtr_np, K, s),
                     'kmeans-x': partition('kmeans-x', Xtr_np, K, s)}  # extra
        gtr = D['gtr'].numpy()
        aris = {k: float(adjusted_rand_score(gtr, labels_of(p, n))) for k, p in parts_all.items()}
        # diagnostic-only shards from the TRUE sub-population id (never used to train or route)
        parts_diag = {'oracle-g(diag)': [np.flatnonzero(gtr == j) for j in range(K)]}
        rec.write(run=run_id, exp='E0c', kind='base', seed=s, steps_to_80=steps, base_val_acc=vacc,
                  params=C.n_params(base), ari_with_g=aris,
                  shard_sizes={k: [len(i) for i in p] for k, p in parts_all.items()})
        for dtype in (torch.float64, torch.float32):
            m = copy.deepcopy(base).to(dtype)
            X = D['Xtr'].to(dtype)
            y = D['ytr']
            theta0 = torch.nn.utils.parameters_to_vector(m.parameters()).detach().clone()
            for pname, parts in {**parts_all, **parts_diag}.items():
                idx = [torch.as_tensor(p) for p in parts]
                gs = [flat_grad(m, X[i], y[i]) for i in idx]
                c_sum, c_norm = alignment(gs)
                rec.write(run=run_id, exp='E0c', kind='align', seed=s, dtype=str(dtype), partition=pname,
                          c_spec_literal=c_sum, c_normalised=c_norm,
                          grad_sq=[float(g @ g) for g in gs])
                if pname == 'oracle-g(diag)':
                    continue
                L0 = [mean_loss(m, X[i], y[i]) for i in idx]
                for eta in ETAS:
                    for j in range(K):
                        torch.nn.utils.vector_to_parameters(theta0 - eta * gs[j], m.parameters())
                        for k in range(K):
                            meas = mean_loss(m, X[idx[k]], y[idx[k]]) - L0[k]
                            pred = -eta * float(gs[k] @ gs[j])
                            scale = eta * float(gs[k].norm() * gs[j].norm())
                            rec.write(run=run_id, exp='E0c', kind='pair', seed=s, dtype=str(dtype),
                                      partition=pname, eta=eta, j=j, k=k, meas=meas, pred=pred,
                                      rel_err=abs(meas - pred) / abs(pred) if pred != 0 else None,
                                      norm_err=abs(meas - pred) / scale)
                    # extra: additivity of merged updates (the "sum" merge = task arithmetic, lambda = 1)
                    torch.nn.utils.vector_to_parameters(theta0 - eta * sum(gs), m.parameters())
                    for k in range(K):
                        meas_sum = mean_loss(m, X[idx[k]], y[idx[k]]) - L0[k]
                        rec.write(run=run_id, exp='E0c', kind='additive', seed=s, dtype=str(dtype),
                                  partition=pname, eta=eta, k=k, meas_sum=meas_sum,
                                  pred_sum=-eta * float(gs[k] @ sum(gs)))
                    torch.nn.utils.vector_to_parameters(theta0, m.parameters())
        print('E0c seed', s, 'done', flush=True)


# ----------------------------------------------------------------------------- summary

def fmt(x, p=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 'n/a'
    if x == 0:
        return '0'
    if abs(x) < 1e-3 or abs(x) >= 1e4:
        return f'{x:.{p - 1}e}'
    return f'{x:.{p}f}'


def summary():
    rows = C.read_jsonl(NAME)
    runs = [r['run'] for r in rows if r.get('exp') == 'run_end' and r.get('status') == 'ok']
    out = []
    for exp in ('E0a', 'E0b', 'E0c'):
        rr = [r for r in rows if r.get('exp') == exp and r['run'] in runs]
        if not rr:
            continue
        last = rr[-1]['run']
        rr = [r for r in rr if r['run'] == last]
        out.append(f'\n## {exp} (run {last}, code {rr[0]["code"]})\n')
        if exp == 'E0a':
            out.append('| target | partition | K | merge | max abs err (mean over seeds) | max over seeds | '
                       'rel err (mean) | shard spread (mean) | max cond(G_j+lam/K I) |')
            out.append('|---|---|---|---|---|---|---|---|---|')
            keys = []
            for r in rr:
                k = (r['target'], r['partition'], r['K'], r['merge'])
                if k not in keys:
                    keys.append(k)
            for k in keys:
                g = [r for r in rr if (r['target'], r['partition'], r['K'], r['merge']) == k]
                out.append(f'| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {fmt(np.mean([r["max_abs"] for r in g]))} | '
                           f'{fmt(max(r["max_abs"] for r in g))} | {fmt(np.mean([r["rel"] for r in g]))} | '
                           f'{fmt(np.mean([r["shard_spread_rel"] for r in g]))} | '
                           f'{fmt(max(r["max_cond"] for r in g))} |')
            # marks
            ok_reg = all(r['max_abs'] <= 1e-9 * r['scale'] for r in rr if r['merge'] == 'regmean')
            seeds = sorted({r['seed'] for r in rr})
            ratio_ok, order = [], {}
            for t in ('linear', 'misspec'):
                cnt = 0
                for s in seeds:
                    e = {r['partition']: r['max_abs'] for r in rr
                         if r['seed'] == s and r['target'] == t and r['merge'] == 'avg' and r['K'] == K}
                    reg = [r['max_abs'] for r in rr if r['seed'] == s and r['target'] == t
                           and r['merge'] == 'regmean' and r['partition'] == 'sorted-x1'][0]
                    ratio_ok.append(e['sorted-x1'] >= 1000 * max(reg, 1e-300))
                    cnt += e['random'] < e['kmeans-x'] < e['sorted-x1']
                order[t] = f'{cnt}/{len(seeds)}'
            worst = max(r['max_abs'] / r['scale'] for r in rr if r['merge'] == 'regmean')
            out.append(f'\nRegMean within 1e-9*scale for every row: {ok_reg} (worst max_abs/scale = {fmt(worst)}); '
                       f'avg >= 1000 x RegMean on sorted-x1 for every seed and target: {all(ratio_ok)}; '
                       f'seeds with avg error ordered random < kmeans-x < sorted-x1: {order}')
            out.append(f'E0a verdict by the pre-set mark: {"WORKS" if ok_reg and all(ratio_ok) else "FAILS"}')
        if exp == 'E0b':
            full = [r for r in rr if r['merge'] == 'full']
            out.append(f'full-data optimum: val acc mean {fmt(np.mean([r["val_acc"] for r in full]))} '
                       f'(seeds {[round(r["val_acc"], 4) for r in full]}); Newton iterations '
                       f'{[r["newton_iters"] for r in full]}; all converged {all(r["converged"] for r in full)}; '
                       f'|w_full| mean {fmt(np.mean([r["w_norm"] for r in full]))}\n')
            out.append('| partition | merge | ARI(shards, g) | rel dist | val acc | obj gap/ex | '
                       'rel dist after 1 Newton | val acc after 1 | obj gap/ex after 1 | rel dist after 2 | '
                       'mean shard val acc |')
            out.append('|---|---|---|---|---|---|---|---|---|---|---|')
            keys = []
            for r in rr:
                if r['merge'] == 'full':
                    continue
                k = (r['partition'], r['merge'])
                if k not in keys:
                    keys.append(k)
            for k in keys:
                g = [r for r in rr if (r['partition'], r['merge']) == k]
                m = lambda f: np.mean([r[f] for r in g])
                shard_acc = (np.mean([np.mean([sh['val_acc'] for sh in r['shards']]) for r in g])
                             if 'shards' in g[0] and k[1] != 'zero' else float('nan'))
                ari = m('ari_with_g') if k[1] != 'zero' else float('nan')
                out.append(f'| {k[0]} | {k[1]} | {fmt(ari)} | {fmt(m("rel"))} | {fmt(m("val_acc"))} | '
                           f'{fmt(m("objgap_per_ex"))} | {fmt(m("rel_1newton"))} | {fmt(m("val_acc_1newton"))} | '
                           f'{fmt(m("objgap_1newton"))} | {fmt(m("rel_2newton"))} | {fmt(shard_acc)} |')
            nonconv = [(r['seed'], r['partition'], sh) for r in rr if r['merge'] == 'avg'
                       for sh in r['shards'] if not sh['converged']]
            out.append(f'\nshard Newton runs that did not converge: {len(nonconv)}')
            # paired differences on val acc (merge minus full optimum), per partition
            out.append('\nPaired val-acc differences vs the full-data optimum (points; mean [95% CI] over seeds):')
            fa = {r['seed']: r['val_acc'] for r in full}
            for k in keys:
                if k[1] == 'zero':
                    continue
                g = sorted([r for r in rr if (r['partition'], r['merge']) == k], key=lambda r: r['seed'])
                ci = C.paired_ci([100 * (r['val_acc'] - fa[r['seed']]) for r in g])
                ci1 = C.paired_ci([100 * (r['val_acc_1newton'] - fa[r['seed']]) for r in g])
                out.append(f'- {k[0]} / {k[1]}: merge {ci["mean"]:+.2f} [{ci["lo"]:+.2f}, {ci["hi"]:+.2f}]; '
                           f'after 1 Newton {ci1["mean"]:+.2f} [{ci1["lo"]:+.2f}, {ci1["hi"]:+.2f}]')
        if exp == 'E0c':
            base = [r for r in rr if r['kind'] == 'base']
            out.append(f'base: steps to 80% val {[r["steps_to_80"] for r in base]}, val acc '
                       f'{[round(r["base_val_acc"], 4) for r in base]}, params {base[0]["params"]}')
            out.append(f'ARI with g (diagnostic): ' + '; '.join(
                f'{p}: ' + ', '.join(f'{r["ari_with_g"][p]:.3f}' for r in base) for p in base[0]['ari_with_g']))
            out.append(f'shard sizes kmeans-h: {[r["shard_sizes"]["kmeans-h"] for r in base]}\n')
            for dt in ('torch.float64', 'torch.float32'):
                out.append(f'\n### {dt}: median relative error |meas - pred| / |pred| over ordered pairs x seeds\n')
                out.append('| partition | pairs | ' + ' | '.join(f'eta={e:g}' for e in ETAS) + ' | slope 1e-1..1e-3 |')
                out.append('|---|---|' + '---|' * (len(ETAS) + 1))
                for pname in ('kmeans-h', 'random', 'kmeans-x'):
                    for sel, lab in ((lambda r: True, 'all 16'), (lambda r: r['j'] == r['k'], 'j=k'),
                                     (lambda r: r['j'] != r['k'], 'j!=k')):
                        meds = []
                        for e in ETAS:
                            v = [r['rel_err'] for r in rr if r['kind'] == 'pair' and r['dtype'] == dt
                                 and r['partition'] == pname and r['eta'] == e and sel(r)
                                 and r['rel_err'] is not None]
                            meds.append(float(np.median(v)))
                        slope = (math.log10(meds[0]) - math.log10(meds[2])) / 2
                        out.append(f'| {pname} | {lab} | ' + ' | '.join(fmt(x) for x in meds) + f' | {slope:.2f} |')
                out.append('\nmedian normalised error |meas - pred| / (eta |g_j| |g_k|), all ordered pairs:\n')
                out.append('| partition | ' + ' | '.join(f'eta={e:g}' for e in ETAS) + ' |')
                out.append('|---|' + '---|' * len(ETAS))
                for pname in ('kmeans-h', 'random', 'kmeans-x'):
                    meds = [float(np.median([r['norm_err'] for r in rr if r['kind'] == 'pair' and r['dtype'] == dt
                                             and r['partition'] == pname and r['eta'] == e])) for e in ETAS]
                    out.append(f'| {pname} | ' + ' | '.join(fmt(x) for x in meds) + ' |')
                out.append('\nadditivity of the summed step theta0 - eta * sum_j gbar_j: median |meas_sum - pred_sum| / '
                           '|pred_sum| over shards k x seeds:\n')
                out.append('| partition | ' + ' | '.join(f'eta={e:g}' for e in ETAS) + ' |')
                out.append('|---|' + '---|' * len(ETAS))
                for pname in ('kmeans-h', 'random', 'kmeans-x'):
                    meds = [float(np.median([abs(r['meas_sum'] - r['pred_sum']) / abs(r['pred_sum']) for r in rr
                                             if r['kind'] == 'additive' and r['dtype'] == dt
                                             and r['partition'] == pname and r['eta'] == e])) for e in ETAS]
                    out.append(f'| {pname} | ' + ' | '.join(fmt(x) for x in meds) + ' |')
            out.append('\n### cross-shard alignment (float64)\n')
            out.append('c_lit = sum_{j!=k} gbar_j.gbar_k / sum_j |gbar_j|^2 (SPEC formula, IID limit K-1 = 3); '
                       'c_norm = c_lit / (K-1) (IID limit 1, orthogonal 0)\n')
            out.append('| partition | c_lit per seed | c_norm mean [95% CI] | c_norm per seed |')
            out.append('|---|---|---|---|')
            al = [r for r in rr if r['kind'] == 'align' and r['dtype'] == 'torch.float64']
            for pname in ('random', 'kmeans-h', 'kmeans-x', 'oracle-g(diag)'):
                g = sorted([r for r in al if r['partition'] == pname], key=lambda r: r['seed'])
                ci = C.paired_ci([r['c_normalised'] for r in g])
                lit = ', '.join('%.3f' % r['c_spec_literal'] for r in g)
                nrm = ', '.join('%.3f' % r['c_normalised'] for r in g)
                out.append(f'| {pname} | {lit} | {ci["mean"]:.3f} [{ci["lo"]:.3f}, {ci["hi"]:.3f}] | {nrm} |')
            ra = {r['seed']: r['c_normalised'] for r in al if r['partition'] == 'random'}
            kh = {r['seed']: r['c_normalised'] for r in al if r['partition'] == 'kmeans-h'}
            ci = C.paired_ci([kh[s] - ra[s] for s in sorted(ra)])
            out.append(f'\npaired c_norm(kmeans-h) - c_norm(random): {ci["mean"]:+.3f} [{ci["lo"]:+.3f}, {ci["hi"]:+.3f}]')
            # mark
            meds = []
            for e in ETAS:
                v = [r['rel_err'] for r in rr if r['kind'] == 'pair' and r['dtype'] == 'torch.float64'
                     and r['partition'] == 'kmeans-h' and r['eta'] == e and r['rel_err'] is not None]
                meds.append(float(np.median(v)))
            slope = (math.log10(meds[0]) - math.log10(meds[2])) / 2
            ok = 0.7 <= slope <= 1.3 and meds[2] < 0.05
            out.append(f'\nE0c mark (float64, kmeans-h, all pairs): slope {slope:.3f}, median rel err at eta=1e-3 '
                       f'{fmt(meds[2])} -> {"WORKS" if ok else "FAILS"}')
    text = '\n'.join(out)
    print(text)
    with open(os.path.join(C.ROOT, 'results', f'{NAME}_summary.md'), 'w') as f:
        f.write(text + '\n')


# ----------------------------------------------------------------------------- main

def main(argc: int, *argv: str) -> int:
    mode = argv[1] if argc > 1 else 'run'
    if mode == 'summary':
        summary()
        return 0
    which = argv[2] if argc > 2 else 'all'
    C.setup(1)
    torch.manual_seed(0)
    rec = C.Recorder(NAME, [os.path.abspath(__file__), C.__file__])
    run_id = time.strftime('%Y%m%d-%H%M%S') + f'-{os.getpid()}'
    t0 = time.time()
    rec.write(run=run_id, exp='run_start', which=which, seeds=SEEDS, argv=list(argv))
    status = 'ok'
    try:
        for part, fn in (('a', e0a), ('b', e0b), ('c', e0c)):
            if which in ('all', part):
                t1 = time.time()
                fn(rec, run_id, SEEDS)
                rec.write(run=run_id, exp='part_time', part=part, seconds=round(time.time() - t1, 2))
                print(f'part {part}: {time.time() - t1:.1f} s', flush=True)
    except Exception as e:  # keep partial results and record the failure
        status = f'error: {type(e).__name__}: {e}'
        rec.write(run=run_id, exp='run_end', status=status, seconds=round(time.time() - t0, 2))
        raise
    rec.write(run=run_id, exp='run_end', status=status, seconds=round(time.time() - t0, 2))
    print('total', round(time.time() - t0, 1), 's', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
