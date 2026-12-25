"""E7a (SPEC_E7.md): when does keeping the seed pay? Regime sweep over steps, lr, weight decay and width.

Per net (final seeds 0-9 of every configuration): train with SGD(momentum 0.9, coupled L2 weight decay wd),
record K-FAC moments over the last 30% of steps exactly as e6c_kfac.train_record, then measure
|Delta W| / |W_0| per layer, the pooled energy ratio R, the 90%-energy rank and stable rank of W and Delta W,
and compress with six arms at equal stored values:
  svd-W, seed+svd-dW, kfac-W, seed+kfac-dW (uniform rank fraction rho) and
  kfac-W, seed+kfac-dW (greedy allocation, E6d's rule, same total stored values as the uniform arm).
rho in {0.05, 0.1, 0.2}; exploratory extra rho {0.3, 0.4} for the two greedy arms only (rows marked explore).

Usage: e7a_sweep.py <part> <tasks> <configs> [seeds]
  part    : output file results/e7a_runs_<part>.jsonl
  tasks   : comma list of digits10,planted,global
  configs : comma list of config ids (recipe, steps0.25, steps4, steps8, lr0.01, ..., wd0.001, ..., w32, ...)
            or 'all'
  seeds   : comma list, default 0-9
Nets whose 'net' row already exists in the output file are skipped (resume).
"""
import json
import os
import time
import traceback

import numpy as np
import torch

import common as C
from e6c_kfac import picked_recipes, sqrt_pair
from e6d_alloc import greedy

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = list(range(10))
RHOS = [0.05, 0.1, 0.2]
RHOS_EXPLORE = [0.3, 0.4]
STEP_MULTS = [0.25, 1, 4, 8]
LRS = [0.01, 0.03, 0.1, 0.3]
WDS = [0.0, 1e-3, 1e-2, 3e-2]
WIDTHS = [32, 64, 128, 256]
DEPTH = 5


def configs(task):
    """Config id -> settings. The recipe configuration belongs to all four sweeps (trained once)."""
    lr0, st0, _ = picked_recipes()[task]
    base = dict(lr=lr0, steps=st0, wd=0.0, width=64, steps_mult=1.0)
    out = {'recipe': dict(base, sweeps=['steps', 'lr', 'wd', 'width'])}
    for k in STEP_MULTS:
        if k != 1:
            out[f'steps{k:g}'] = dict(base, steps=int(round(st0 * k)), steps_mult=float(k), sweeps=['steps'])
    for lr in LRS:
        if abs(lr - lr0) > 1e-12:
            out[f'lr{lr:g}'] = dict(base, lr=lr, sweeps=['lr'])
    for wd in WDS:
        if wd != 0.0:
            out[f'wd{wd:g}'] = dict(base, wd=wd, sweeps=['wd'])
    for w in WIDTHS:
        if w != 64:
            out[f'w{w}'] = dict(base, width=w, sweeps=['width'])
    return out


def train_record_wd(D, widths, lr, steps, seed, wd, rec_frac=0.3):
    """e6c_kfac.train_record with SGD weight decay (coupled L2 on all parameters). wd = 0 is identical to E6c."""
    m = C.MLP(D['d_in'], widths, D['n_out'], seed=seed)
    W0 = [L.weight.detach().clone() for L in m.layers]
    nL = len(m.layers)
    Sh = [torch.zeros(L.in_features, L.in_features, dtype=torch.float64) for L in m.layers]
    Sg = [torch.zeros(L.out_features, L.out_features, dtype=torch.float64) for L in m.layers]
    cnt = [0] * nL
    on = {'v': False}
    hs = []
    for i, L in enumerate(m.layers):
        def fwd(mod, inp, out, i=i):
            if on['v']:
                h = inp[0].detach().double()
                Sh[i] += h.T @ h

        def bwd(mod, gin, gout, i=i):
            if on['v']:
                d = gout[0].detach().double()
                d = d.reshape(d.shape[0], -1) * d.shape[0]  # per-example gradient of the mean loss
                Sg[i] += d.T @ d
                cnt[i] += d.shape[0]
        hs.append(L.register_forward_hook(fwd))
        hs.append(L.register_full_backward_hook(bwd))
    start = int((1 - rec_frac) * steps)

    def hook(s, mm):
        on['v'] = (s + 1) >= start

    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], C.Batches(len(D['Xtr']), 64, seed), steps, lr, opt=opt,
                hook=hook)
    for h in hs:
        h.remove()
    Sh = [s / c for s, c in zip(Sh, cnt)]
    Sg = [s / c for s, c in zip(Sg, cnt)]
    return m, W0, Sh, Sg


def energy_rank(S, frac=0.9):
    S2 = S.pow(2)
    c = torch.cumsum(S2, 0) / S2.sum()
    return int((c < frac).sum()) + 1


def stable_rank(S):
    return float(S.pow(2).sum() / S[0].pow(2))


def tr(svd, r):
    U, S, Vh = svd
    return (U[:, :r] * S[:r]) @ Vh[:r]


@torch.no_grad()
def eval_with(m, Wn, D):
    saved = [L.weight.detach().clone() for L in m.layers]
    for L, w in zip(m.layers, Wn):
        L.weight.copy_(w.float())
    va = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0]
    te = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0]
    for L, w in zip(m.layers, saved):
        L.weight.copy_(w)
    return va, te


def finite(xs):
    return all(bool(torch.isfinite(x).all()) for x in xs)


def clean(x):
    return x if (x is None or np.isfinite(x)) else None


def process_net(task, cid, cfg, s, D):
    """Train one net, return the list of rows to write ('net' row first)."""
    t0 = time.time()
    widths = [cfg['width']] * DEPTH
    m, W0, Sh, Sg = train_record_wd(D, widths, cfg['lr'], cfg['steps'], s, cfg['wd'])
    train_s = time.time() - t0
    with torch.no_grad():
        return _measure(task, cid, cfg, s, D, m, W0, Sh, Sg, t0, train_s)


def _measure(task, cid, cfg, s, D, m, W0, Sh, Sg, t0, train_s):
    base = dict(task=task, cfg=cid, sweeps=cfg['sweeps'], lr=cfg['lr'], steps=cfg['steps'], wd=cfg['wd'],
                width=cfg['width'], steps_mult=cfg['steps_mult'], seed=s)
    va, vl = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])
    te, tl = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])
    tra, trl = C.evaluate(m, D['Xtr'], D['ytr'], D['n_out'])
    Ws = [L.weight.detach().double() for L in m.layers]
    W0d = [w.double() for w in W0]
    shapes = [tuple(w.shape) for w in Ws]
    n_weights = int(sum(a * b for a, b in shapes))
    n_bias = int(sum(L.bias.numel() for L in m.layers))
    diverged = not (finite([L.weight for L in m.layers] + [L.bias for L in m.layers]) and finite(Sh) and finite(Sg))
    net = dict(base, kind='net', val=va, test=te, val_loss=clean(vl), test_loss=clean(tl), train_acc=tra,
               train_loss=clean(trl), diverged=diverged, n_weights=n_weights, n_bias=n_bias,
               train_s=round(train_s, 2))
    if diverged:
        net['note'] = 'diverged: non-finite weights or moments; left out of the compression arms'
        return [net]
    dWs = [w - w0 for w, w0 in zip(Ws, W0d)]
    svdW = [torch.linalg.svd(w, full_matrices=False) for w in Ws]
    svddW = [torch.linalg.svd(d, full_matrices=False) for d in dWs]
    metric = [(sqrt_pair(sh), sqrt_pair(sg)) for sh, sg in zip(Sh, Sg)]
    svdkW = [torch.linalg.svd(B @ w @ A, full_matrices=False) for w, ((A, _), (B, _)) in zip(Ws, metric)]
    svdkdW = [torch.linalg.svd(B @ d @ A, full_matrices=False) for d, ((A, _), (B, _)) in zip(dWs, metric)]
    layers = []
    for i in range(len(Ws)):
        n0, nW, nd = float(W0d[i].norm()), float(Ws[i].norm()), float(dWs[i].norm())
        layers.append(dict(layer=i, shape=list(shapes[i]), norm_W0=n0, norm_W=nW, norm_dW=nd, rel_dW=nd / n0,
                           erank_W=energy_rank(svdW[i][1]), erank_dW=energy_rank(svddW[i][1]),
                           srank_W=stable_rank(svdW[i][1]), srank_dW=stable_rank(svddW[i][1]),
                           erank_kW=energy_rank(svdkW[i][1]), erank_kdW=energy_rank(svdkdW[i][1])))
    R = sum(l['norm_dW'] ** 2 for l in layers) / sum(l['norm_W0'] ** 2 for l in layers)
    net.update(R=R, layers=layers)
    costs = [a + b for a, b in shapes]
    caps = [min(a, b) for a, b in shapes]
    rows = [net]
    for rho in RHOS + RHOS_EXPLORE:
        explore = rho in RHOS_EXPLORE
        uni = [max(1, round(rho * c)) for c in caps]
        budget = sum(r * c for r, c in zip(uni, costs))
        arms = [] if explore else ['svd-W', 'seed+svd-dW', 'kfac-W', 'seed+kfac-dW']
        plan = [(a, 'uniform') for a in arms] + [('kfac-W', 'greedy'), ('seed+kfac-dW', 'greedy')]
        for arm, alloc in plan:
            if alloc == 'uniform':
                ranks = uni
            else:
                spectra = [sv[1] for sv in (svdkW if arm == 'kfac-W' else svdkdW)]
                ranks = greedy(spectra, costs, caps, budget)
            Wn = []
            for i, r in enumerate(ranks):
                (A, Ai), (B, Bi) = metric[i]
                if arm == 'svd-W':
                    Wn.append(tr(svdW[i], r))
                elif arm == 'seed+svd-dW':
                    Wn.append(W0d[i] + tr(svddW[i], r))
                elif arm == 'kfac-W':
                    Wn.append(Bi @ tr(svdkW[i], r) @ Ai)
                else:
                    Wn.append(W0d[i] + Bi @ tr(svdkdW[i], r) @ Ai)
            cva, cte = eval_with(m, Wn, D)
            stored = int(sum(r * c for r, c in zip(ranks, costs)))
            assert stored <= budget, (stored, budget)
            rows.append(dict(base, kind='comp', rho=rho, arm=arm, alloc=alloc, explore=explore, ranks=list(ranks),
                             stored=stored, budget=int(budget), leftover=int(budget - stored), bytes=4 * stored,
                             dense_values=n_weights, val=cva, test=cte))
    net['total_s'] = round(time.time() - t0, 2)
    return rows


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    part, tasks, cfg_arg = argv[1], argv[2].split(','), argv[3]
    seeds = [int(x) for x in argv[4].split(',')] if argc > 4 else FINAL
    rec = C.Recorder('e7a_runs_' + part, [__file__, C.__file__, os.path.join(HERE, 'e6c_kfac.py'),
                                          os.path.join(HERE, 'e6d_alloc.py')])
    done = set()
    with open(rec.path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get('kind') == 'net':
                    done.add((r['task'], r['cfg'], r['seed']))
    print('code', rec.code, 'part', part, 'already done', len(done), flush=True)
    n_err = 0
    for task in tasks:
        cfgs = configs(task)
        ids = list(cfgs) if cfg_arg == 'all' else cfg_arg.split(',')
        data = {}
        for cid in ids:
            cfg = cfgs[cid]
            for s in seeds:
                if (task, cid, s) in done:
                    continue
                if s not in data:
                    data[s] = C.TASKS[task](s)
                try:
                    rows = process_net(task, cid, cfg, s, data[s])
                except Exception as e:  # recorded, not hidden
                    n_err += 1
                    rec.write(kind='net', task=task, cfg=cid, seed=s, error=repr(e), tb=traceback.format_exc(),
                              **{k: cfg[k] for k in ('lr', 'steps', 'wd', 'width', 'steps_mult', 'sweeps')})
                    print('ERROR', task, cid, s, repr(e), flush=True)
                    continue
                for r in rows:
                    rec.write(**r)
                net = rows[0]
                adv = None
                if not net['diverged']:
                    g = {(r['arm']): r['test'] for r in rows[1:] if r['rho'] == 0.1 and r['alloc'] == 'greedy'}
                    adv = round(100 * (g['seed+kfac-dW'] - g['kfac-W']), 2)
                print(task, cid, s, 'test', round(net['test'], 4), 'R', round(net.get('R', float('nan')), 3),
                      'adv0.1', adv, 'div', net['diverged'], 't', net.get('total_s', net['train_s']), flush=True)
    print('errors', n_err, flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
