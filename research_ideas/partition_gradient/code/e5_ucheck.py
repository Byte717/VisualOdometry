"""E5 v2 diagnostic: how accurate, and how path-dependent, is the per-layer usefulness U_l?

Guide split only (no val, no test). Along the plain train-minus-guide trajectory at LR 0.03 (the freeze and
realloc arms follow it exactly until their first freeze / move), per 10-step block [t, t+10] and layer l:
  gl8      U_l by an 8-node Gauss-Legendre straight-line integral (one sub-interval)
  gl8xm    the same with m = 2, 4 composite sub-intervals
  ref      the same with m = 8 (64 nodes): reference for the straight-line (chord) attribution
  path     the integral along the ACTUAL SGD path: every SGD step is a straight segment, integrated with a
           4-node Gauss-Legendre rule per step (40 nodes per block). This is the literal "how much layer l's
           own movement lowered the guide loss" (loss-change allocation along the real path).
  trap     the superseded v1 rule: 0.5 (g(theta_t) + g(theta_{t+10})) . dtheta_l
  true     L_guide(theta_t) - L_guide(theta_{t+10}) (every method's sum over layers should match it)
Then, per window, the decisions E5 makes with each method:
  E5c  freeze check at every 100-step window from the 2nd on: U_l(window) < 0.1 * running peak (plain path)
  E5b  (argmin, argmax) over hidden layers of U over each 300-step window
Writes one JSONL row per (task, seed) through common.Recorder (name e5_ucheck).

Usage: e5_ucheck.py <task> <seeds comma separated> [steps]
"""
import os

import numpy as np
import torch

import common as C
import e5_training as E

NAME = 'e5_ucheck'
CODE_PATHS = [os.path.abspath(__file__), os.path.abspath(E.__file__), C.__file__]


def gl(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1), 0.5 * w


def line_u(th0, th1, shapes, Xg, yg, n_out, nodes, m):
    """Per-layer straight-line integral with m composite sub-intervals of an n-node GL rule."""
    x, w = gl(nodes)
    d = [b - a for a, b in zip(th0, th1)]
    u = np.zeros(len(th0))
    for k in range(m):
        for xi, wi in zip(x, w):
            s = (k + float(xi)) / m
            gs = E.grads_at([a + s * dd for a, dd in zip(th0, d)], shapes, [True] * len(th0), Xg, yg, n_out)
            u += [-(float(wi) / m) * float(g @ dl) for g, dl in zip(gs, d)]
    return u


def run(task, seed, steps):
    D = E.make_data(task, seed)
    n_out = D['n_out']
    X, y = D['Xtr'], D['ytr']
    Xg, yg = X[D['guide']], y[D['guide']]
    torch.manual_seed(seed)
    m = C.MLP(D['d_in'], E.WIDTHS, n_out, seed=seed)
    opt = E.make_opt(m, 0.03)
    b = C.Batches(len(X), E.BS, seed, idx=D['tmg'])
    shapes = [(L.out_features, L.in_features) for L in m.layers]

    def gloss():
        with torch.no_grad():
            return float(C.loss_fn(m(Xg), yg, n_out))

    th0, L0 = E.flat_layers(m), gloss()
    g0 = E.layer_grads(m, Xg, yg, n_out)
    blocks = []
    path = np.zeros(5)
    th_s = th0
    for t in range(1, steps + 1):
        bb = next(b)
        opt.zero_grad(set_to_none=True)
        C.loss_fn(m(X[bb]), y[bb], n_out).backward()
        opt.step()
        th_new = E.flat_layers(m)
        path += line_u(th_s, th_new, shapes, Xg, yg, n_out, 4, 1)
        th_s = th_new
        if t % E.EVERY == 0:
            th1, L1 = th_new, gloss()
            g1 = E.layer_grads(m, Xg, yg, n_out)
            rec = dict(t=t, true=L0 - L1, path=path.copy(),
                       trap=np.array([-float(0.5 * (a + c) @ (e - d)) for a, c, d, e in zip(g0, g1, th0, th1)]))
            for mm in (1, 2, 4, 8):
                rec[f'gl8x{mm}'] = line_u(th0, th1, shapes, Xg, yg, n_out, 8, mm)
            blocks.append(rec)
            th0, L0, g0, path = th1, L1, g1, np.zeros(5)
    return blocks


def adaptive(rec, tol_abs, tol_rel):
    """Emulate e5_training.line_usefulness: first m in (1, 2, 4, 8) whose completeness residual passes."""
    for mm in (1, 2, 4, 8):
        u = rec[f'gl8x{mm}']
        if abs(u.sum() - rec['true']) <= tol_abs + tol_rel * abs(rec['true']) or mm == 8:
            return u, 8 * mm


def decisions(U, win_blocks=10):
    """Freeze decisions per 100-step window (from the 2nd window, running peak) and 300-step argmin/argmax."""
    nb = len(U)
    W = np.array([U[i:i + win_blocks].sum(0) for i in range(0, nb, win_blocks)])  # 100-step windows x 5
    peak = W[0].copy()
    fz = []
    for w in range(1, len(W)):
        peak = np.maximum(peak, W[w])
        fz.append(tuple(int(v) for v in np.where(W[w] < 0.1 * peak)[0]))
    W3 = np.array([U[i:i + 30].sum(0) for i in range(0, nb, 30)])[:, :4]
    mv = [(int(np.argmin(r)), int(np.argmax(r))) for r in W3]
    return fz, mv, W, W3


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argc < 3:
        print(__doc__)
        return 1
    task = argv[1]
    seeds = [int(s) for s in argv[2].split(',')]
    steps = int(argv[3]) if argc > 3 else 3000
    rec = C.Recorder(NAME, CODE_PATHS)
    for seed in seeds:
        blocks = run(task, seed, steps)
        true = np.array([r['true'] for r in blocks])
        meth = {k: np.array([r[k] for r in blocks]) for k in ('trap', 'path', 'gl8x1', 'gl8x2', 'gl8x4', 'gl8x8')}
        for tol in ((1e-4, 0.01), (1e-4, 0.002), (1e-3, 0.01)):
            us, ns = zip(*[adaptive(r, *tol) for r in blocks])
            meth[f'adapt{tol[0]:g}_{tol[1]:g}'] = np.array(us)
            meth[f'adapt{tol[0]:g}_{tol[1]:g}_nodes'] = np.array(ns, dtype=float)
        ref = meth['gl8x8']
        out = dict(kind='ucheck', task=task, seed=seed, steps=steps, n_blocks=len(blocks))
        dref = decisions(ref)
        print(f'\n{task} seed {seed}: {len(blocks)} blocks; total true dL {true.sum():+.4f}', flush=True)
        for k, U in meth.items():
            if k.endswith('_nodes'):
                continue
            resid = np.abs(U.sum(1) - true)
            err = np.abs(U - ref)
            fz, mv, W, W3 = decisions(U)
            # window-level per-layer error relative to the reference
            werr = np.abs(W - dref[2]).max()
            fz_same = sum(a == b for a, b in zip(fz, dref[0]))
            mv_same = sum(a == b for a, b in zip(mv, dref[1]))
            nodes = meth.get(k + '_nodes')
            out[k] = dict(resid_max=float(resid.max()), resid_mean=float(resid.mean()),
                          block_err_max=float(err.max()), win100_err_max=float(werr),
                          freeze_same=int(fz_same), n_freeze=len(fz), move_same=int(mv_same), n_move=len(mv),
                          first_freeze=list(fz[0]), first_move=list(mv[0]),
                          nodes_mean=float(nodes.mean()) if nodes is not None else None,
                          win100_first2=np.round(W[:2], 4).tolist(), win300=np.round(W3, 4).tolist())
            print(f'  {k:18s} completeness resid max {resid.max():.1e} mean {resid.mean():.1e}; '
                  f'|U - ref| block max {err.max():.1e}, 100-step window max {werr:.1e}; freeze decisions same as ref '
                  f'{fz_same}/{len(fz)} (first {fz[0]} vs ref {dref[0][0]}); moves same {mv_same}/{len(mv)} '
                  f'(first {mv[0]} vs ref {dref[1][0]})' + (f'; nodes/block {nodes.mean():.1f}' if nodes is not None else ''),
                  flush=True)
        # path vs chord: the attribution's dependence on the path
        P, Rf = meth['path'], ref
        print(f'  path vs chord(ref): per 300-step window per hidden layer U (path | chord):')
        for w, (a, c) in enumerate(zip(decisions(P)[3], decisions(Rf)[3])):
            print(f'     window {w}: path {np.round(a, 3).tolist()} chord {np.round(c, 3).tolist()}')
        rec.write(**out)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
