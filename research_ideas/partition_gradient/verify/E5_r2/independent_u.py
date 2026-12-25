"""Reviewer round 2 (E5): independent re-implementation of the per-layer usefulness U_l.

Question: are the builder's recorded first-window usefulness values (chord and path versions) and the
resulting first decisions (first freeze set at step 200, first move at step 300) correct?

Independent pieces (not the builder's line_usefulness / grads_at):
  - gradients at interpolated parameters via torch.func.functional_call on a common.MLP
  - chord U per 10-step block: composite Gauss-Legendre, 4 sub-intervals x 16 nodes (64 nodes)
  - path U per SGD step: 8-node Gauss-Legendre per step (each SGD step is a straight segment)
  - the data split is rebuilt here from common.task_* and the documented guide permutation, and asserted
    equal to e5_training.make_data
Trajectory: plain SGD(momentum 0.9) at LR 0.03, batch 32, on train-minus-guide; freeze and realloc arms follow
it exactly until their first decision (200 / 300 steps). Guide split only: no val, no test.

Compares with results/e5_training.jsonl final rows (code f68c8411cf2bff3e):
  freeze / freeze_path       usefulness_hist[0], [1]   (100-step windows, all 5 layers)
  realloc / realloc_path     usefulness_hist[0]        (300-step window, 4 hidden layers)

Usage: independent_u.py <task> <seeds comma separated>
"""
import os
import sys

import numpy as np
import torch
from torch.func import functional_call

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'code')
sys.path.insert(0, CODE)
import common as C  # noqa: E402
import e5_training as E  # noqa: E402  (only make_data, for the equality assertion)

BUILDER = 'f68c8411cf2bff3e'


def data(task, seed):
    if task == 'digits10':
        D = C.task_digits10(seed, n_train=300)
    else:
        D = C.task_planted(seed)
        D['Xtr'], D['ytr'] = D['Xtr'][:500], D['ytr'][:500]
    n = len(D['Xtr'])
    perm = np.random.default_rng(50_000 + seed).permutation(n)
    ng = int(round(0.2 * n))
    return D, np.sort(perm[:ng]), np.sort(perm[ng:])


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    task = argv[1]
    seeds = [int(s) for s in argv[2].split(',')]
    rows = [r for r in C.read_jsonl('e5_training') if r.get('kind') == 'final' and r.get('code') == BUILDER
            and r['task'] == task]
    B = {}
    for r in rows:
        B.setdefault(r['arm'], {})[r['seed']] = r
    rec = C.Recorder('verify_E5_r2_indepU', [os.path.abspath(__file__), C.__file__])
    gx16, gw16 = np.polynomial.legendre.leggauss(16)
    gx16, gw16 = 0.5 * (gx16 + 1), 0.5 * gw16
    gx8, gw8 = np.polynomial.legendre.leggauss(8)
    gx8, gw8 = 0.5 * (gx8 + 1), 0.5 * gw8
    agree = {'freeze_chord': 0, 'freeze_path': 0, 'move_chord': 0, 'move_path': 0, 'freeze_cp': 0, 'move_cp': 0}
    maxerr = {'freeze': 0.0, 'freeze_path': 0.0, 'realloc': 0.0, 'realloc_path': 0.0}
    for seed in seeds:
        D, gidx, tmg = data(task, seed)
        Eref = E.make_data(task, seed)
        assert torch.equal(torch.as_tensor(gidx), Eref['guide']) and np.array_equal(tmg, Eref['tmg'])
        n_out = D['n_out']
        X, y = D['Xtr'], D['ytr']
        Xg, yg = X[torch.as_tensor(gidx)], y[torch.as_tensor(gidx)]
        model = C.MLP(D['d_in'], [48] * 4, n_out, seed=seed)
        names = [n for n, _ in model.named_parameters()]
        layer_of = {n: int(n.split('.')[1]) for n in names}
        opt = torch.optim.SGD(model.parameters(), lr=0.03, momentum=0.9)
        batches = C.Batches(len(X), 32, seed, idx=tmg)

        def grad_at(params):
            ps = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
            loss = C.loss_fn(functional_call(model, ps, (Xg,)), yg, n_out)
            gs = torch.autograd.grad(loss, list(ps.values()))
            return dict(zip(ps.keys(), gs))

        def gloss(params):
            with torch.no_grad():
                return float(C.loss_fn(functional_call(model, params, (Xg,)), yg, n_out))

        def seg_u(p0, p1, xs, ws, m=1):
            d = {k: p1[k] - p0[k] for k in p0}
            u = np.zeros(5)
            for j in range(m):
                for x, w in zip(xs, ws):
                    s = (j + float(x)) / m
                    g = grad_at({k: p0[k] + s * d[k] for k in p0})
                    for k in p0:
                        u[layer_of[k]] += -(float(w) / m) * float((g[k] * d[k]).sum())
            return u

        snap = lambda: {k: v.detach().clone() for k, v in model.named_parameters()}
        chord_blocks, path_blocks, true_blocks = [], [], []
        p_block, path_acc = snap(), np.zeros(5)
        for t in range(1, 301):
            b = next(batches)
            opt.zero_grad(set_to_none=True)
            C.loss_fn(model(X[b]), y[b], n_out).backward()
            p_before = snap()
            opt.step()
            p_after = snap()
            path_acc += seg_u(p_before, p_after, gx8, gw8)
            if t % 10 == 0:
                chord_blocks.append(seg_u(p_block, p_after, gx16, gw16, m=4))
                path_blocks.append(path_acc.copy())
                true_blocks.append(gloss(p_block) - gloss(p_after))
                p_block, path_acc = p_after, np.zeros(5)
        ch, pa, tr = np.array(chord_blocks), np.array(path_blocks), np.array(true_blocks)
        res_c, res_p = np.abs(ch.sum(1) - tr).max(), np.abs(pa.sum(1) - tr).max()
        w100c = [ch[0:10].sum(0), ch[10:20].sum(0)]
        w100p = [pa[0:10].sum(0), pa[10:20].sum(0)]
        w300c, w300p = ch.sum(0)[:4], pa.sum(0)[:4]

        def fz(w):
            pk = np.maximum(w[0], w[1])
            return tuple(int(v) for v in np.where(w[1] < 0.1 * pk)[0])

        def mv(w):
            return (int(np.argmin(w)), int(np.argmax(w)))
        bf, bfp = B['freeze'][seed], B['freeze_path'][seed]
        br, brp = B['realloc'][seed], B['realloc_path'][seed]
        b_fz = tuple(l for l, f in enumerate(bf['frozen_at']) if f == 200)
        b_fzp = tuple(l for l, f in enumerate(bfp['frozen_at']) if f == 200)
        b_mv = (br['moves'][0]['src'], br['moves'][0]['dst'])
        b_mvp = (brp['moves'][0]['src'], brp['moves'][0]['dst'])
        e_f = max(np.abs(np.array(bf['usefulness_hist'][i]) - w100c[i]).max() for i in range(2))
        e_fp = max(np.abs(np.array(bfp['usefulness_hist'][i]) - w100p[i]).max() for i in range(2))
        e_r = np.abs(np.array(br['usefulness_hist'][0]) - w300c).max()
        e_rp = np.abs(np.array(brp['usefulness_hist'][0]) - w300p).max()
        for k, v in (('freeze', e_f), ('freeze_path', e_fp), ('realloc', e_r), ('realloc_path', e_rp)):
            maxerr[k] = max(maxerr[k], float(v))
        agree['freeze_chord'] += fz(w100c) == b_fz
        agree['freeze_path'] += fz(w100p) == b_fzp
        agree['move_chord'] += mv(w300c) == b_mv
        agree['move_path'] += mv(w300p) == b_mvp
        agree['freeze_cp'] += fz(w100c) == fz(w100p)
        agree['move_cp'] += mv(w300c) == mv(w300p)
        print(f'{task} seed {seed}: completeness max resid chord {res_c:.1e} path {res_p:.1e}; '
              f'|mine - builder| max: freeze {e_f:.1e} freeze_path {e_fp:.1e} realloc {e_r:.1e} realloc_path {e_rp:.1e}', flush=True)
        print(f'   first freeze  mine chord {fz(w100c)} path {fz(w100p)} | builder freeze {b_fz} freeze_path {b_fzp}')
        print(f'   first move    mine chord {mv(w300c)} path {mv(w300p)} | builder realloc {b_mv} realloc_path {b_mvp}')
        print(f'   300-step U hidden: chord {np.round(w300c, 3).tolist()} path {np.round(w300p, 3).tolist()}')
        rec.write(kind='indepU', task=task, seed=seed, resid_chord=float(res_c), resid_path=float(res_p),
                  err_freeze=float(e_f), err_freeze_path=float(e_fp), err_realloc=float(e_r), err_realloc_path=float(e_rp),
                  fz_chord=list(fz(w100c)), fz_path=list(fz(w100p)), mv_chord=list(mv(w300c)), mv_path=list(mv(w300p)),
                  w300_chord=w300c.round(6).tolist(), w300_path=w300p.round(6).tolist())
    print(f'\n{task} seeds {seeds}: agreement with builder decisions {agree}; max |mine - builder| per window {maxerr}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
