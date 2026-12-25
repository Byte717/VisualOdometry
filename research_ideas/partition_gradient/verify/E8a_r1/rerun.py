"""Reviewer E8a r1: rerun a stratified sample of E8a from scratch with my own implementation, and compare with the
builder's JSONL records.

Own code (nothing imported from e6c_kfac, e6d_alloc, e7a_sweep, e7b_lib or e8a_run):
- training loop; SGD written out from the SPEC's update rule (d = g + lam W; m = mu m + d (m = d at step 0);
  W -= eta m), AdamW = torch.optim.AdamW (the SPEC names it);
- K-FAC moments captured without hooks: inputs h of each Linear and retain_grad() on each pre-activation z,
  per-example gradient = z.grad x batch size; recorded on steps s >= int(0.7 T) (E6c's window);
- damped square roots (eigh), whitened SVD, both greedy rules (E6d values rule; E7b byte rule), balanced int8
  factors, per-vector symmetric quantisation, the four arms, c_l, relative 90%-energy ranks;
- a_T: 2 x 2 linear map in float64 (SGD); fl32(1 - eta lam)^T (AdamW, the builder's deviation 1).
Shared test bed only: common.TASKS (data), common.MLP (seeded init), common.Batches, common.loss_fn, common.evaluate.
Extra diagnostic (not in the RESULT): c_l against a placebo start W_0' (the init of seed + 1000) and the plain-metric
projection <W, W_0> / |W_0|^2.

Usage: rerun.py <part> <job list: opt:task:decay_id:seed[,...]>
Writes verify/E8a_r1/rerun_<part>.jsonl (one row per net, with all arms and the comparison against the builder).
"""
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402  (frozen test bed)

MU = 0.9
RECIPE = {'digits10': (0.03, 4000), 'planted': (0.03, 4000), 'global': (0.1, 2000)}
# lambdas: verified independently in at_check.py (60-digit bisection, rounded to 3 significant digits)
SGD_LAM = {
    'digits10': {'wd0': 0.0, 'aT0.9': 8.8e-05, 'aT0.7': 2.98e-4, 'aT0.5': 5.78e-4, 'wd0.001': 1e-3, 'aT0.1': 1.91e-3,
                 'aT0.03': 2.9e-3, 'wd0.01': 1e-2, 'wd0.03': 3e-2},
    'global': {'wd0': 0.0, 'aT0.9': 5.29e-05, 'aT0.7': 1.79e-4, 'aT0.5': 3.47e-4, 'wd0.001': 1e-3, 'aT0.1': 1.14e-3,
               'aT0.03': 1.73e-3, 'wd0.01': 1e-2, 'wd0.03': 3e-2}}
SGD_LAM['planted'] = SGD_LAM['digits10']
ADAM_LR = {'digits10': 3e-3, 'planted': 3e-4, 'global': 3e-3}  # recomputed from adamtune val in recompute.py
ADAM_LAM = {'digits10': {'aT1': 0.0, 'aT0.7': 0.0297, 'aT0.3': 0.1, 'aT0.03': 0.292},
            'planted': {'aT1': 0.0, 'aT0.7': 0.297, 'aT0.3': 1.0, 'aT0.03': 2.92},
            'global': {'aT1': 0.0, 'aT0.7': 0.0594, 'aT0.3': 0.201, 'aT0.03': 0.584}}
TUNE = [100, 101, 102]


def aT_sgd(eta, lam, T):
    M = np.array([[1 - eta * lam, -eta * MU], [lam, MU]])
    v = np.array([1.0, 0.0])
    for _ in range(T):
        v = M @ v
    return float(v[0])


# ------------------------------------------------------------------------------------------- training

def train(D, opt_name, lr, lam, T, seed):
    m = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed)
    Ls = list(m.layers)
    W0 = [L.weight.detach().clone() for L in Ls]
    Sh = [torch.zeros(L.in_features, L.in_features, dtype=torch.float64) for L in Ls]
    Sg = [torch.zeros(L.out_features, L.out_features, dtype=torch.float64) for L in Ls]
    cnt = 0
    start = int((1 - 0.3) * T)
    params = list(m.parameters())
    if opt_name == 'adamw':
        opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=lam)
    bufs = [None] * len(params)
    batches = C.Batches(len(D['Xtr']), 64, seed)
    X, y, n_out = D['Xtr'], D['ytr'], D['n_out']
    m.train()
    for s in range(T):
        rec = s >= start
        b = next(batches)
        for p in params:
            p.grad = None
        x = X[b]
        zs = []
        for i, L in enumerate(Ls):
            if rec:
                h = x.detach().double()
                Sh[i] += h.T @ h
            z = F.linear(x, L.weight, L.bias)
            if rec:
                z.retain_grad()
                zs.append(z)
            x = F.relu(z) if i < len(Ls) - 1 else z
        out = x.squeeze(-1) if x.shape[-1] == 1 else x
        C.loss_fn(out, y[b], n_out).backward()
        if rec:
            for i, z in enumerate(zs):
                d = z.grad.detach().double() * z.shape[0]
                Sg[i] += d.T @ d
            cnt += zs[0].shape[0]
        if opt_name == 'adamw':
            opt.step()
        else:
            with torch.no_grad():
                for j, p in enumerate(params):
                    d = p.grad.add(p, alpha=lam) if lam != 0 else p.grad
                    if bufs[j] is None:
                        bufs[j] = d.detach().clone()
                    else:
                        bufs[j].mul_(MU).add_(d)
                    p.add_(bufs[j], alpha=-lr)
    Sh = [s / cnt for s in Sh]
    Sg = [s / cnt for s in Sg]
    return m, W0, Sh, Sg


# ------------------------------------------------------------------------------------------- compression

def msqrt(S):
    S = S + 0.01 * torch.diagonal(S).mean() * torch.eye(len(S), dtype=S.dtype)
    e, V = torch.linalg.eigh(S)
    e = e.clamp_min(1e-12)
    return (V * e.sqrt()) @ V.T, (V * e.rsqrt()) @ V.T


def erank90(S):
    e = (S ** 2).double()
    c = torch.cumsum(e, 0) / e.sum()
    return int(torch.searchsorted(c, torch.tensor([0.9], dtype=c.dtype)).item()) + 1


def greedy_values(spectra, costs, caps, budget):
    """E6d's rule: rank 1 per layer, then components by sigma^2 / cost (descending; ties: larger layer, larger k
    first, as a reverse tuple sort); a component is taken if it is the next one of its layer and it fits."""
    r = [1] * len(costs)
    used = sum(costs)
    cand = [(float(s[k]) ** 2 / costs[l], l, k) for l, s in enumerate(spectra) for k in range(1, caps[l])]
    cand.sort(reverse=True)
    for _, l, k in cand:
        if r[l] == k and used + costs[l] <= budget:
            r[l] += 1
            used += costs[l]
    return r


def greedy_bytes(spectra, costs, caps, budget):
    """E7b's rule: rank 1 per layer if all rank-1 components fit, else 0; then by sigma^2 / cost (ties: smaller
    layer, smaller k first)."""
    L = len(costs)
    r = [1] * L if sum(costs) <= budget else [0] * L
    used = sum(c * x for c, x in zip(costs, r))
    cand = sorted((-(float(spectra[l][k]) ** 2) / costs[l], l, k) for l in range(L) for k in range(r[l], caps[l]))
    for _, l, k in cand:
        if r[l] == k and used + costs[l] <= budget:
            r[l] += 1
            used += costs[l]
    return r, used


def q8(v):
    amax = float(v.abs().max())
    if amax == 0.0:
        return v.clone()
    sc = amax / 127
    return torch.clamp(torch.round(v / sc), -127, 127) * sc


@torch.no_grad()
def evaluate_with(m, Wn, D):
    keep = [L.weight.detach().clone() for L in m.layers]
    for L, w in zip(m.layers, Wn):
        L.weight.copy_(w.float())
    va = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0]
    te = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0]
    for L, w in zip(m.layers, keep):
        L.weight.copy_(w)
    return va, te


@torch.no_grad()
def measure(m, W0, Sh, Sg, D, a_T, seed):
    Ws = [L.weight.detach().double() for L in m.layers]
    W0d = [w.double() for w in W0]
    shapes = [tuple(w.shape) for w in Ws]
    met = [(msqrt(a), msqrt(b)) for a, b in zip(Sh, Sg)]  # ((A, Ai), (B, Bi))
    out = {}
    va, te = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0], C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0]
    out['dense'] = dict(val=va, test=te,
                        Q=sum(float((w - w0).norm()) ** 2 for w, w0 in zip(Ws, W0d)) / sum(float(w0.norm()) ** 2 for w0 in W0d))
    # placebo init
    mp_ = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed + 1000)
    W0p = [L.weight.detach().double() for L in mp_.layers]
    cs, cpl, cplain = [], [], []
    layers = []
    for l, (W, W0_) in enumerate(zip(Ws, W0d)):
        (A, _), (B, _) = met[l]
        K0, KW, Kp = B @ W0_ @ A, B @ W @ A, B @ W0p[l] @ A
        den = float((K0 * K0).sum())
        cs.append(float(np.float32(float((KW * K0).sum()) / den)) if den > 0 else 0.0)
        cpl.append(float((KW * Kp).sum()) / float((Kp * Kp).sum()))
        cplain.append(float((W * W0_).sum()) / float((W0_ * W0_).sum()))
        R = W - a_T * W0_
        dW = W - W0_
        mm, nn_ = shapes[l]
        k = min(mm, nn_)
        st = {}
        for name, M in (('W', W), ('dW', dW), ('R', R)):
            st['rerank_' + name] = erank90(torch.linalg.svdvals(M)) / k
            st['rerank_k' + name] = erank90(torch.linalg.svdvals(B @ M @ A)) / k
        nW = float(W.norm())
        st['rel_R'] = float(R.norm()) / nW if nW > 0 else None
        layers.append(st)
    out['c'], out['c_placebo'], out['c_plain'], out['layers'] = cs, cpl, cplain, layers
    bases = {'kfac-W': [torch.zeros_like(w) for w in Ws], 'seed': W0d, 'seedA': [a_T * w for w in W0d],
             'seedC': [c * w for c, w in zip(cs, W0d)]}
    svd = {arm: [torch.linalg.svd(B @ (W - b) @ A, full_matrices=False) for W, b, ((A, _), (B, _)) in zip(Ws, bs, met)]
           for arm, bs in bases.items()}
    costs = [a + b for a, b in shapes]
    caps = [min(a, b) for a, b in shapes]
    for rho in (0.05, 0.1, 0.2):
        budget = sum(max(1, round(rho * c)) * cost for c, cost in zip(caps, costs))
        for arm in bases:
            ranks = greedy_values([s[1] for s in svd[arm]], costs, caps, budget)
            Wn = []
            for l, r in enumerate(ranks):
                P, S, Qh = svd[arm][l]
                (A, Ai), (B, Bi) = met[l]
                Wn.append(bases[arm][l] + Bi @ ((P[:, :r] * S[:r]) @ Qh[:r]) @ Ai)
            va, te = evaluate_with(m, Wn, D)
            stored = sum(r * c for r, c in zip(ranks, costs))
            assert stored <= budget
            out[f'values|{arm}|{rho}'] = dict(ranks=ranks, val=va, test=te, stored=stored, budget=budget)
    # int8 bytes protocol, beta 0.05
    budget = int(math.floor(0.05 * 4 * sum(a * b for a, b in shapes) + 1e-9))
    bcost = [a + b + 8 for a, b in shapes]
    sbytes = {'kfac-W': 0, 'seed': 8, 'seedA': 8, 'seedC': 8 + 4 * len(shapes)}
    for arm in bases:
        ranks, used = greedy_bytes([s[1] for s in svd[arm]], bcost, caps, budget - sbytes[arm])
        Wn = []
        for l, r in enumerate(ranks):
            P, S, Qh = svd[arm][l]
            (A, Ai), (B, Bi) = met[l]
            if r == 0:
                Wn.append(bases[arm][l].clone())
                continue
            sq = S[:r].sqrt()
            U = Bi @ (P[:, :r] * sq)
            V = (sq[:, None] * Qh[:r]) @ Ai
            nu, nv = U.norm(dim=0), V.norm(dim=1)
            c = torch.where((nu > 0) & (nv > 0), (nv / nu.clamp_min(1e-300)).sqrt(), torch.ones_like(nu))
            U, V = U * c, V / c[:, None]
            Uq = torch.stack([q8(U[:, j]) for j in range(r)], 1)
            Vq = torch.stack([q8(V[j]) for j in range(r)], 0)
            Wn.append(bases[arm][l] + Uq @ Vq)
        va, te = evaluate_with(m, Wn, D)
        nb = used + sbytes[arm]
        assert nb <= budget
        out[f'bytes_int8|{arm}|0.05'] = dict(ranks=ranks, val=va, test=te, bytes=nb, budget=budget)
    return out


# ------------------------------------------------------------------------------------------- builder rows

def builder_rows():
    nets, comp = {}, {}
    for f in ('e8a_sgd_a.jsonl', 'e8a_sgd_b.jsonl', 'e8a_adam_a.jsonl', 'e8a_adamtune.jsonl'):
        tune = f == 'e8a_adamtune.jsonl'
        with open(os.path.join(ROOT, 'results', f)) as fh:
            for line in fh:
                r = json.loads(line)
                key = (r['opt'], r['task'], r['decay_id'], r['seed'], r['lr'], 'tune' if tune else 'grid')
                if r['kind'] == 'net':
                    nets[key] = r
                else:
                    k2 = f"{r['protocol']}|{r['arm']}|{r['rho'] if r['protocol'] == 'values' else r['beta']}"
                    comp[key + (k2,)] = r
    return nets, comp


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    part = argv[1]
    jobs = [j.split(':') for j in argv[2].split(',')]
    nets, comp = builder_rows()
    path = os.path.join(HERE, f'rerun_{part}.jsonl')
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {(r['opt'], r['task'], r['decay_id'], r['seed'], r['lr'], r['stage']) for r in map(json.loads, f)}
    fo = open(path, 'a', buffering=1)
    data = {}
    n_err = 0
    for spec in jobs:
        opt, task, did, s = spec[0], spec[1], spec[2], int(spec[3])
        stage = spec[4] if len(spec) > 4 else 'grid'
        eta, T = RECIPE[task]
        if opt == 'sgd':
            lr, lam = eta, SGD_LAM[task][did]
            a_T = aT_sgd(lr, lam, T)
        else:
            lr = float(spec[5]) if stage == 'tune' else ADAM_LR[task]
            lam = ADAM_LAM[task][did]
            a_T = float(np.float32(1.0 - lr * lam)) ** T
        key = (opt, task, did, s, lr, stage)
        if key in done:
            continue
        if (task, s) not in data:
            data[(task, s)] = C.TASKS[task](s)
        D = data[(task, s)]
        t0 = time.time()
        try:
            m, W0, Sh, Sg = train(D, opt, lr, lam, T, s)
            res = measure(m, W0, Sh, Sg, D, a_T, s)
        except Exception as e:  # recorded
            n_err += 1
            fo.write(json.dumps(dict(opt=opt, task=task, decay_id=did, seed=s, lr=lr, stage=stage, error=repr(e),
                                     tb=traceback.format_exc())) + '\n')
            continue
        # compare with the builder
        bn = nets[key]
        tune = s in TUNE
        fld = 'val' if tune else 'test'
        cmp = {'a_T_equal': bn['a_T'] == a_T, 'a_T_rel': abs(bn['a_T'] - a_T) / a_T if a_T > 0 else 0.0,
               'lam_equal': bn['lam'] == lam,
               'dense_val_equal': bn['val'] == res['dense']['val'],
               'dense_test_equal': (bn.get('test') == res['dense']['test']) if not tune else None,
               'Q_rel': abs(bn['R'] - res['dense']['Q']) / bn['R'] if bn['R'] else None,
               'c_equal': bn['c'] == res['c'],
               'c_maxabs': max(abs(a - b) for a, b in zip(bn['c'], res['c']))}
        lay = []
        for bl, ml in zip(bn['layers'], res['layers']):
            lay.append(all(bl[k] == ml[k] for k in ml if k != 'rel_R') and
                       (bl['rel_R'] is None or ml['rel_R'] is None or abs(bl['rel_R'] - ml['rel_R']) < 1e-12))
        cmp['layer_stats_equal'] = all(lay)
        arms = {}
        for k2, mine in res.items():
            if '|' not in k2:
                continue
            br = comp[key + (k2,)]
            same_rank = br['ranks'] == mine['ranks']
            same_val = br['val'] == mine['val']
            same_test = (br['test'] == mine['test']) if not tune else None
            leak = any(k.startswith('test') and k != 'test_removed' for k in br)
            arms[k2] = dict(ranks=same_rank, val=same_val, test=same_test, test_leak=leak,
                            d_val=mine['val'] - br['val'], d_test=(mine['test'] - br['test']) if not tune else None)
        cmp['arms_all_equal'] = all(a['ranks'] and a['val'] and (a['test'] in (True, None)) for a in arms.values())
        row = dict(opt=opt, task=task, decay_id=did, seed=s, lr=lr, lam=lam, stage=stage, a_T=a_T,
                   secs=round(time.time() - t0, 2), mine=res, cmp=cmp, arms=arms)
        fo.write(json.dumps(row) + '\n')
        print(part, key, 'dense', round(res['dense'][fld], 4), 'all equal', cmp['arms_all_equal'], 'dense eq',
              cmp['dense_val_equal'], cmp['dense_test_equal'], 'c eq', cmp['c_equal'], 'layers eq', cmp['layer_stats_equal'],
              't', row['secs'], flush=True)
    print('errors', n_err, flush=True)
    return 0 if n_err == 0 else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
