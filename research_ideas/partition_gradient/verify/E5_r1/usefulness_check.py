"""Reviewer check: is the E5 usefulness U_l (trapezoid over 10-step blocks) a faithful estimate of the
guide-loss change caused by each layer's movement?

Replicates the freeze arm's trajectory (identical to plain_tmg until the first freeze) for 300 steps and
logs, per 10-step block [t, t+10]:
  trap   = - sum_l 0.5 (g_l(t) + g_l(t+10)) . (theta_l(t+10) - theta_l(t))      (builder's U, summed)
  true   = L_guide(t) - L_guide(t+10)
  fine   = the same trapezoid with gradients every step (path-integrated at step resolution)
  line   = exact straight-line integral (64-point Gauss-Legendre) between theta_t and theta_{t+10}
Also compares the per-window sums with the builder's recorded usefulness_hist (trajectory identity).

Usage: usefulness_check.py <task> <seed> [lr]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'code'))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common as C  # noqa: E402
import e5_training as E  # noqa: E402


def set_flat(model, flats):
    with torch.no_grad():
        for L, f in zip(model.layers, flats):
            nw = L.weight.numel()
            L.weight.copy_(f[:nw].reshape(L.weight.shape))
            L.bias.copy_(f[nw:])


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    task, seed = argv[1], int(argv[2])
    lr = float(argv[3]) if argc > 3 else 0.03
    D = E.make_data(task, seed)
    n_out = D['n_out']
    X, y = D['Xtr'], D['ytr']
    Xg, yg = X[D['guide']], y[D['guide']]
    torch.manual_seed(seed)
    m = C.MLP(D['d_in'], E.WIDTHS, n_out, seed=seed)
    probe = C.MLP(D['d_in'], E.WIDTHS, n_out, seed=seed)
    opt = E.make_opt(m, lr)
    b = C.Batches(len(X), E.BS, seed, idx=D['tmg'])

    def gl(model):
        with torch.no_grad():
            return float(C.loss_fn(model(Xg), yg, n_out))

    gq, wq = np.polynomial.legendre.leggauss(64)
    gq, wq = 0.5 * (gq + 1), 0.5 * wq
    rows = []
    th0 = E.flat_layers(m)
    g0 = E.layer_grads(m, Xg, yg, n_out)
    L0 = gl(m)
    fine = 0.0
    g_step, th_step = g0, th0
    for t in range(1, 301):
        bb = next(b)
        opt.zero_grad(set_to_none=True)
        C.loss_fn(m(X[bb]), y[bb], n_out).backward()
        opt.step()
        g_new, th_new = E.layer_grads(m, Xg, yg, n_out), E.flat_layers(m)
        fine += -sum(float(0.5 * (a + c) @ (d - e)) for a, c, d, e in zip(g_step, g_new, th_new, th_step))
        g_step, th_step = g_new, th_new
        if t % 10 == 0:
            g1, th1, L1 = g_new, th_new, gl(m)
            trap_l = [-float(0.5 * (a + c) @ (d - e)) for a, c, d, e in zip(g0, g1, th1, th0)]
            # exact straight-line integral
            line = 0.0
            for s, w in zip(gq, wq):
                set_flat(probe, [a + s * (c - a) for a, c in zip(th0, th1)])
                gs = E.layer_grads(probe, Xg, yg, n_out)
                line += -w * sum(float(a @ (c - d)) for a, c, d in zip(gs, th1, th0))
            dist = float(torch.sqrt(sum(((c - a) ** 2).sum() for a, c in zip(th0, th1))))
            rows.append(dict(t=t, trap=sum(trap_l), trap_l=trap_l, true=L0 - L1, fine=fine, line=line, L=L1, step=dist))
            fine = 0.0
            th0, g0, L0 = th1, g1, L1
    ref = {(r['arm'], r['seed'], r['task']): r for r in C.read_jsonl('e5_training')
           if r.get('kind') == 'final' and r.get('code') == 'a21eaa02d927729d'}
    uh = ref.get(('freeze', seed, task), {}).get('usefulness_hist')
    print(f'{task} seed {seed} lr {lr}: guide loss at step 0 = {rows[0]["L"] + rows[0]["true"]:.4f}')
    print(' block-end |  trap(sum U) |  true dL  |  fine(1-step) | exact line | |dtheta| | guide L')
    for r in rows[:12] + rows[18:20]:
        print(f'  {r["t"]:5d}   | {r["trap"]:+10.4f}  | {r["true"]:+8.4f} | {r["fine"]:+10.4f}   | {r["line"]:+9.4f} | '
              f'{r["step"]:7.3f} | {r["L"]:.4f}')
    for w in range(3):
        blk = rows[10 * w:10 * (w + 1)]
        trap_l = np.sum([r['trap_l'] for r in blk], 0)
        print(f'window {w + 1}: sum trap {sum(r["trap"] for r in blk):+.4f}  sum true {sum(r["true"] for r in blk):+.4f}  '
              f'sum fine {sum(r["fine"] for r in blk):+.4f}  sum line {sum(r["line"] for r in blk):+.4f}')
        print(f'    per-layer trap {np.round(trap_l, 4).tolist()}')
        if uh is not None and w < len(uh):
            print(f'    builder usefulness_hist[{w}] {uh[w]} (sum {sum(uh[w]):+.4f})')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
