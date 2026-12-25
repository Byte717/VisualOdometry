"""E8c exploratory (NOT pre-registered; added after reading the primary results): many null references.

Why: in the primary run one null reference W_0' per net gave single-layer projections with a very wide spread on
planted (median |c(W_0')| 6.9 at decay 3e-2, against 0.19 on digits10). Because c(-V) = -c(V) and the He-uniform
init is symmetric, the null distribution of c(W_0') is exactly symmetric about 0 for any metric; its spread, not its
centre, decides how sharp the control is. This run measures that spread and how often the pre-registered marks of
HE12-HE14 would come out the same with another null draw.

Per net (the same 120 nets, retrained with e7a_sweep.train_record_wd; dense test checked against E8a's records) and
hidden layer l = 1..4: the projections on W_0 and on K = 40 null references W_0'(k) = layer l of
common.MLP(d_in, [64]*5, n_out, seed=50000 + 1000 k + s), k = 0..39 (k = 0 is the pre-registered null), for
  plain; kfac at delta in {0, 1e-3, 1e-2, 1e-1} in windows traj30 and final; ef; tf (the same 8 draws as the
  primary run, generator seed 120000 + s); tf_exact.
Definitions and code paths: e8c_run.py (imported, unchanged).

Usage (from code/): e8c_nulls.py <part> <tasks> [decay ids|all] [seeds]  -> results/e8c_nulls_<part>.jsonl
"""
import json
import os
import time
import traceback

import numpy as np
import torch

import common as C
import e8c_run as E
from e6c_kfac import picked_recipes
from e7a_sweep import train_record_wd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_PATHS = E.CODE_PATHS + [os.path.join(HERE, 'e8c_nulls.py')]
K = 40
HIDDEN = (1, 2, 3, 4)


def null_seed(k, s):
    return E.NULL_OFFSET + 1000 * k + s


def bil_many(Dl, Hl, Vs):
    """(R, N): d_i^T V_r h_i for every reference r (chunked to bound memory)."""
    out = []
    for i in range(0, len(Vs), 8):
        V = torch.stack(Vs[i:i + 8])
        out.append((torch.matmul(Dl, V) * Hl).sum(-1))
    return torch.cat(out, 0)


def one_net(task, did, lam, eta, T, a_T, s, D, e8a):
    t0 = time.time()
    m, W0, Sh, Sg = train_record_wd(D, E.WIDTHS, eta, T, s, lam)
    train_s = time.time() - t0
    te, _ = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])
    tra, _ = C.evaluate(m, D['Xtr'], D['ytr'], D['n_out'])
    collapsed = bool(tra < E.CHANCE[task] + E.COLLAPSE_MARGIN)
    base = dict(task=task, opt='sgd', decay_id=did, lam=lam, lr=eta, steps=T, a_T=a_T, seed=s, exploratory=True,
                n_null=K, collapsed=collapsed)
    net = dict(base, kind='net', test=te, train_acc=tra, eq_test_e8a=(e8a is not None and e8a['test'] == te),
               null_seeds=[null_seed(k, s) for k in range(K)])
    with torch.no_grad():
        Ws = [L.weight.detach().double() for L in m.layers]
        W0d = [w.double() for w in W0]
        nulls = []
        for k in range(K):
            mm = C.MLP(D['d_in'], E.WIDTHS, D['n_out'], seed=null_seed(k, s))
            nulls.append([L.weight.detach().double() for L in mm.layers])
    refs = {l: [W0d[l]] + [nulls[k][l] for k in range(K)] for l in HIDDEN}  # index 0 = own W_0
    # per-example quantities (as e8c_run.net_rows)
    out, zs, hs = E.per_example_forward(m, D['Xtr'])
    n_out = D['n_out']
    d_true = E.vjp_all(out, zs, E.output_grads(out, n_out, D['ytr']))
    hs = [h.detach() for h in hs]
    N = len(D['Xtr'])
    Sh_f = [h.T @ h / N for h in hs]
    Sg_f = [d.T @ d / N for d in d_true]
    R = K + 1
    acc = {(l, met): [np.zeros(R), np.zeros(R)] for l in HIDDEN for met in ('ef', 'tf', 'tf_exact')}

    def accumulate(met, dd, wk=None):
        with torch.no_grad():
            for l in HIDDEN:
                bw = E.bilinear(dd[l], hs[l], Ws[l])
                bv = bil_many(dd[l], hs[l], refs[l])
                if wk is None:
                    acc[(l, met)][0] += (bw[None] * bv).sum(1).numpy()
                    acc[(l, met)][1] += (bv * bv).sum(1).numpy()
                else:
                    acc[(l, met)][0] += (wk[None] * bw[None] * bv).sum(1).numpy()
                    acc[(l, met)][1] += (wk[None] * bv * bv).sum(1).numpy()

    accumulate('ef', d_true)
    g = torch.Generator().manual_seed(E.TF_OFFSET + s)
    with torch.no_grad():
        prob = torch.sigmoid(out.squeeze(-1)) if n_out == 1 else torch.softmax(out, -1)
    for r in range(E.TF_DRAWS):  # the same draws, in the same order, as e8c_run.net_rows
        if n_out == 1:
            ys = torch.bernoulli(prob.float(), generator=g).long()
        else:
            ys = torch.multinomial(prob.float(), 1, replacement=True, generator=g).squeeze(-1)
        accumulate('tf', E.vjp_all(out, zs, E.output_grads(out, n_out, ys)))
    for k in ([0, 1] if n_out == 1 else list(range(n_out))):
        yk = torch.full((N,), k, dtype=torch.long)
        wk = (prob.detach() if k == 1 else 1 - prob.detach()) if n_out == 1 else prob.detach()[:, k]
        accumulate('tf_exact', E.vjp_all(out, zs, E.output_grads(out, n_out, yk)), wk)
    rows = []

    def add(l, metric, delta, window, nums, dens):
        vals = [E.ratio(float(a), float(b))[0] for a, b in zip(nums, dens)]
        rows.append(dict(base, kind='cnull', layer=l, metric=metric, delta=delta, window=window,
                         value_W0=vals[0], den_W0=float(dens[0]), null_values=vals[1:],
                         null_dens=[float(x) for x in dens[1:]], n_undefined=sum(v is None for v in vals)))

    with torch.no_grad():
        for l in HIDDEN:
            W = Ws[l]
            add(l, 'plain', None, None, [float((W * V).sum()) for V in refs[l]],
                [float((V * V).sum()) for V in refs[l]])
            for window, (Shl, Sgl) in (('traj30', (Sh[l], Sg[l])), ('final', (Sh_f[l], Sg_f[l]))):
                for delta in E.DELTAS:
                    nd = [E.kfac_trace(W, V, Shl, Sgl, delta) for V in refs[l]]
                    add(l, 'kfac', delta, window, [x[0] for x in nd], [x[1] for x in nd])
            for met in ('ef', 'tf', 'tf_exact'):
                add(l, met, None, 'final', acc[(l, met)][0], acc[(l, met)][1])
    net.update(train_s=round(train_s, 2), total_s=round(time.time() - t0, 2), n_rows=len(rows))
    return [net] + rows


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    part, tasks = argv[1], argv[2].split(',')
    ids = E.DECAY_IDS if (argc <= 3 or argv[3] == 'all') else argv[3].split(',')
    seeds = E.FINAL if argc <= 4 else [int(x) for x in argv[4].split(',')]
    rec = C.Recorder('e8c_nulls_' + part, CODE_PATHS)
    print('code', rec.code, flush=True)
    old = E.e8a_nets()
    done = E.done_nets(rec.path)
    n_err = 0
    for task in tasks:
        eta, T, _ = picked_recipes()[task]
        gr = E.grid(task)
        for did in ids:
            lam, a_T = gr[did]
            for s in seeds:
                if (task, did, s) in done:
                    continue
                try:
                    D = C.TASKS[task](s)
                    rows = one_net(task, did, lam, eta, T, a_T, s, D, old.get((task, did, s)))
                except Exception as e:  # recorded, not hidden
                    n_err += 1
                    rec.write(kind='net', task=task, decay_id=did, seed=s, error=repr(e), tb=traceback.format_exc(),
                              exploratory=True)
                    print('ERROR', task, did, s, repr(e), flush=True)
                    continue
                for r in rows:
                    rec.write(**r)
                net = rows[0]
                k = [r for r in rows[1:] if r['metric'] == 'kfac' and r['delta'] == 0.01 and r['window'] == 'traj30']
                nv = np.array([[v if v is not None else np.nan for v in r['null_values']] for r in k])
                print(task, did, s, 'eq', net['eq_test_e8a'], 'coll', net['collapsed'],
                      'cK(W0)', round(float(np.mean([r['value_W0'] or np.nan for r in k])), 3),
                      'null mean/sd of layer-mean', round(float(np.nanmean(nv.mean(0))), 3),
                      round(float(np.nanstd(nv.mean(0))), 3), 't', net['total_s'], flush=True)
    print('errors', n_err, flush=True)
    rc = 1 if n_err else 0
    print('EXIT', rc, flush=True)
    return rc


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
