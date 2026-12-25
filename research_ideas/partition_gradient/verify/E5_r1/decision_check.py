"""Reviewer check: would the E5b / E5c decisions change if usefulness U_l were computed accurately?

Along the plain train-minus-guide trajectory at LR 0.03 (identical to the freeze and realloc arms'
trajectories until their first freeze / move; both arms chose LR 0.03 on both tasks), compute per
10-step block and per layer:
  trap_l  = builder's U_l (2-point trapezoid of the guide gradient)
  exact_l = - integral_0^1 g_guide,l(theta_t + s dtheta) . dtheta_l ds   (16-point Gauss-Legendre)
sum_l exact_l equals the true guide-loss decrease (checked). Then compare:
  E5c  the first freeze check (t = 200): set of layers frozen under trap vs exact
  E5b  the first move (t = 300): (lowest, highest) hidden layer under trap vs exact
  later 300-step windows (diagnostic, plain trajectory): total trap vs exact, and argmin/argmax agreement

Usage: decision_check.py <task> <seed list, comma separated> [steps]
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


def run(task, seed, steps, gq, wq):
    D = E.make_data(task, seed)
    n_out = D['n_out']
    X, y = D['Xtr'], D['ytr']
    Xg, yg = X[D['guide']], y[D['guide']]
    torch.manual_seed(seed)
    m = C.MLP(D['d_in'], E.WIDTHS, n_out, seed=seed)
    probe = C.MLP(D['d_in'], E.WIDTHS, n_out, seed=seed)
    opt = E.make_opt(m, 0.03)
    b = C.Batches(len(X), E.BS, seed, idx=D['tmg'])
    th0, g0 = E.flat_layers(m), E.layer_grads(m, Xg, yg, n_out)
    with torch.no_grad():
        L0 = float(C.loss_fn(m(Xg), yg, n_out))
    blocks = []
    for t in range(1, steps + 1):
        bb = next(b)
        opt.zero_grad(set_to_none=True)
        C.loss_fn(m(X[bb]), y[bb], n_out).backward()
        opt.step()
        if t % E.EVERY == 0:
            th1, g1 = E.flat_layers(m), E.layer_grads(m, Xg, yg, n_out)
            with torch.no_grad():
                L1 = float(C.loss_fn(m(Xg), yg, n_out))
            trap = [-float(0.5 * (a + c) @ (d - e)) for a, c, d, e in zip(g0, g1, th1, th0)]
            ex = np.zeros(len(trap))
            for s, w in zip(gq, wq):
                set_flat(probe, [a + s * (c - a) for a, c in zip(th0, th1)])
                gs = E.layer_grads(probe, Xg, yg, n_out)
                ex += [-w * float(a @ (c - d)) for a, c, d in zip(gs, th1, th0)]
            blocks.append((t, np.array(trap), ex, L0 - L1))
            th0, g0, L0 = th1, g1, L1
    return blocks


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    task = argv[1]
    seeds = [int(s) for s in argv[2].split(',')]
    steps = int(argv[3]) if argc > 3 else 300
    gq, wq = np.polynomial.legendre.leggauss(16)
    gq, wq = 0.5 * (gq + 1), 0.5 * wq
    ref = {(r['arm'], r['seed']): r for r in C.read_jsonl('e5_training')
           if r.get('kind') == 'final' and r.get('code') == 'a21eaa02d927729d' and r['task'] == task}
    n_fz_diff = n_mv_diff = 0
    for seed in seeds:
        blocks = run(task, seed, steps, gq, wq)
        tr = np.array([b[1] for b in blocks])
        ex = np.array([b[2] for b in blocks])
        true = np.array([b[3] for b in blocks])
        w1t, w2t = tr[:10].sum(0), tr[10:20].sum(0)
        w1e, w2e = ex[:10].sum(0), ex[10:20].sum(0)
        fz_t = [l for l in range(5) if w2t[l] < 0.1 * max(w1t[l], w2t[l])]
        fz_e = [l for l in range(5) if w2e[l] < 0.1 * max(w1e[l], w2e[l])]
        uh = ref[('freeze', seed)]['usefulness_hist']
        same_traj = np.allclose(np.round(w1t, 6), uh[0], atol=2e-6) and np.allclose(np.round(w2t, 6), uh[1], atol=2e-6)
        builder_fz200 = [l for l, f in enumerate(ref[('freeze', seed)]['frozen_at']) if f == 200]
        u300t, u300e = tr[:30].sum(0)[:4], ex[:30].sum(0)[:4]
        mv_t = (int(np.argmin(u300t)), int(np.argmax(u300t)))
        mv_e = (int(np.argmin(u300e)), int(np.argmax(u300e)))
        m0 = ref[('realloc', seed)]['moves'][0]
        n_fz_diff += fz_t != fz_e
        n_mv_diff += mv_t != mv_e
        print(f'{task} seed {seed}: traj==builder {same_traj}; true dL w1 {true[:10].sum():+.3f} w2 {true[10:20].sum():+.3f}; '
              f'sum trap w1 {w1t.sum():+.3f} w2 {w2t.sum():+.3f}; sum exact w1 {w1e.sum():+.3f} w2 {w2e.sum():+.3f}', flush=True)
        print(f'   freeze@200: builder {builder_fz200}  trap {fz_t}  exact {fz_e}  {"SAME" if fz_t == fz_e else "DIFFERENT"}')
        print(f'      w1 trap {np.round(w1t, 3).tolist()} exact {np.round(w1e, 3).tolist()}')
        print(f'      w2 trap {np.round(w2t, 3).tolist()} exact {np.round(w2e, 3).tolist()}')
        print(f'   move@300 (src=lowest, dst=highest): builder ({m0["src"]}, {m0["dst"]})  trap {mv_t}  exact {mv_e}  '
              f'{"SAME" if mv_t == mv_e else "DIFFERENT"}; U300 trap {np.round(u300t, 3).tolist()} exact {np.round(u300e, 3).tolist()}',
              flush=True)
        if steps > 300:
            for w in range(steps // 300):
                a, e_ = tr[30 * w:30 * (w + 1)].sum(0)[:4], ex[30 * w:30 * (w + 1)].sum(0)[:4]
                print(f'   window {300 * w}-{300 * (w + 1)}: total trap {tr[30 * w:30 * (w + 1)].sum():+.4f} '
                      f'exact {ex[30 * w:30 * (w + 1)].sum():+.4f} true {true[30 * w:30 * (w + 1)].sum():+.4f}; '
                      f'(argmin, argmax) trap {(int(np.argmin(a)), int(np.argmax(a)))} exact {(int(np.argmin(e_)), int(np.argmax(e_)))}',
                      flush=True)
    print(f'SUMMARY {task}: first freeze decision differs in {n_fz_diff}/{len(seeds)} seeds; '
          f'first move differs in {n_mv_diff}/{len(seeds)} seeds')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
