"""Reviewer E8a r1: independent check of a_T, the bisected decay grid, and a pure-decay run (built-in check 1).

1. a_T for SGD from the 2 x 2 linear map in 60-digit arithmetic (mpmath), not from the builder's loop:
   [a_{t+1}; b_t] = [[1 - eta lam, -eta mu], [lam, mu]] [a_t; b_{t-1}],  start [1; 0].
   AdamW: (1 - eta lam)^T in 60 digits, and fl32(1 - eta lam)^T.
2. Every grid row of results/e8a_grid.jsonl and every 'net' row's a_T is compared with (1).
3. The bisection: for each target, my own root (mpmath findroot on log lambda) and its 3-significant-digit rounding
   must equal the builder's lambda.
4. Pure decay, my own loop: a random tensor AND the seeded MLP weights, zero gradients, torch SGD / AdamW, float32 and
   float64, two decays each plus every grid decay; relative error vs a_T. Also a manual float32 emulation of AdamW's
   per-step multiply, to test the builder's explanation of the float32 miss.
Writes verify/E8a_r1/at_check.jsonl.
"""
import json
import math
import os
import sys

import mpmath as mp
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, '..', '..', 'code')
sys.path.insert(0, CODE)
import common as C  # noqa: E402  (frozen test bed: data and MLP init only)

mp.mp.dps = 60
RES = os.path.join(HERE, '..', '..', 'results')
OUT = os.path.join(HERE, 'at_check.jsonl')
RECIPES = {'digits10': (0.03, 4000), 'planted': (0.03, 4000), 'global': (0.1, 2000)}
MU = mp.mpf('0.9')


def aT_sgd_mp(eta, lam, T):
    eta = mp.mpf(repr(eta))
    lam = lam if isinstance(lam, mp.mpf) else mp.mpf(repr(lam))
    M = mp.matrix([[1 - eta * lam, -eta * MU], [lam, MU]])
    v = (M ** T) * mp.matrix([1, 0])
    return v[0]


def aT_adam_mp(eta, lam, T):
    return (1 - mp.mpf(repr(eta)) * mp.mpf(repr(lam))) ** T


def read(name):
    with open(os.path.join(RES, name)) as f:
        return [json.loads(l) for l in f if l.strip()]


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    out = open(OUT, 'w')

    def w(**r):
        out.write(json.dumps(r, default=str) + '\n')
        out.flush()

    bad = 0
    # ------------------------------------------------------------- 2. grid rows and net rows vs 60-digit a_T
    grid = read('e8a_grid.jsonl')
    worst = 0.0
    for g in grid:
        T = g['steps']
        if g['opt'] == 'sgd':
            ref = aT_sgd_mp(g['lr'], g['lam'], T)
            rel = float(abs(mp.mpf(g['a_T']) - ref) / ref)
        else:
            ref = aT_adam_mp(g['lr'], g['lam'], T)
            rel = float(abs(mp.mpf(g['a_T_spec']) - ref) / ref)
            f32 = float(np.float32(1.0 - g['lr'] * g['lam'])) ** T
            rel32 = abs(g['a_T'] - f32) / f32
            assert rel32 < 1e-12, (g, f32)
        worst = max(worst, rel)
        w(kind='grid_aT', opt=g['opt'], task=g['task'], lr=g['lr'], decay_id=g['decay_id'], lam=g['lam'],
          builder=g['a_T'], ref60=float(ref), rel=rel)
    print(f'grid rows {len(grid)}: max relative error of builder a_T (SGD a_T, AdamW a_T_spec) vs 60-digit: {worst:.2e}')
    bad += worst > 1e-9
    # every net row
    n = 0
    worst = 0.0
    for f in ('e8a_sgd_a.jsonl', 'e8a_sgd_b.jsonl', 'e8a_adam_a.jsonl', 'e8a_adamtune.jsonl'):
        for r in read(f):
            if r['kind'] != 'net':
                continue
            n += 1
            if r['opt'] == 'sgd':
                ref = float(aT_sgd_mp(r['lr'], r['lam'], r['steps']))
            else:
                ref = float(np.float32(1.0 - r['lr'] * r['lam'])) ** r['steps']
            rel = abs(r['a_T'] - ref) / ref
            worst = max(worst, rel)
            # every layer row carries the same a_T
            assert all(l['a_T'] == r['a_T'] for l in r['layers']), r['decay_id']
    print(f'net rows {n}: max rel err of row a_T vs reference: {worst:.2e}')
    bad += worst > 1e-9
    # SPEC worked examples
    for task, lam, want in (('digits10', 1e-3, 0.301), ('digits10', 1e-2, 4.4e-6), ('digits10', 3e-2, 6.0e-18),
                            ('global', 1e-3, 0.134)):
        eta, T = RECIPES[task]
        got = float(aT_sgd_mp(eta, lam, T))
        print(f'worked example {task} lam {lam}: {got:.4g} (SPEC {want})')
        w(kind='worked', task=task, lam=lam, got=got, want=want)
    # long-run approximation in the SPEC
    for task, lam in (('digits10', 1e-3), ('global', 1e-3)):
        eta, T = RECIPES[task]
        print(f'  approx (1 - eta lam / (1 - mu))^T = {(1 - eta * lam / 0.1) ** T:.4g}')

    # ------------------------------------------------------------- 3. bisection, my own root finder
    sgd_targets = [0.9, 0.7, 0.5, 0.1, 0.03]
    for task, (eta, T) in RECIPES.items():
        b = {g['decay_id']: g for g in grid if g['opt'] == 'sgd' and g['task'] == task}
        for tg in sgd_targets:
            lo, hi = mp.log(mp.mpf('1e-7')), mp.log(mp.mpf('1e-2'))  # my own bisection on log lambda, 60 digits
            for _ in range(120):
                mid = (lo + hi) / 2
                if aT_sgd_mp(eta, mp.e ** mid, T) > tg:
                    lo = mid
                else:
                    hi = mid
            lam = float(mp.e ** ((lo + hi) / 2))
            lam3 = float(f'{lam:.3g}')
            bl = b[f'aT{tg:g}']['lam']
            ok = lam3 == bl
            exact = float(aT_sgd_mp(eta, lam3, T))
            bad += not ok
            w(kind='bisect', opt='sgd', task=task, target=tg, root=lam, root3=lam3, builder=bl, ok=ok, aT_at_root3=exact)
            print(f'sgd {task} target {tg}: my root {lam:.6g} -> {lam3:g}; builder {bl:g} {"OK" if ok else "MISMATCH"};'
                  f' a_T at rounded lam {exact:.6f} (<= target: {exact <= tg})')
    # AdamW lambda: closed form
    picks = {'digits10': 3e-3, 'planted': 3e-4, 'global': 3e-3}
    for g in grid:
        if g['opt'] != 'adamw' or g['target'] in (None, 1.0):
            continue
        T = g['steps']
        lam = (1 - g['target'] ** (1 / T)) / g['lr']
        lam3 = float(f'{lam:.3g}')
        ok = lam3 == g['lam']
        bad += not ok
        if g['lr'] == picks[g['task']]:
            print(f"adamw {g['task']} lr {g['lr']} target {g['target']}: lam {lam:.5g} -> {lam3:g}; builder {g['lam']:g}"
                  f" {'OK' if ok else 'MISMATCH'}; a_T exact {float(aT_adam_mp(g['lr'], lam3, T)):.6f}")

    # ------------------------------------------------------------- 4. pure decay, my own loop
    def run(opt_name, lr, lam, T, dtype, X0):
        p = torch.nn.Parameter(X0.clone().to(dtype))
        q = torch.nn.Parameter(torch.zeros(7, dtype=dtype))  # a bias-like zero parameter
        if opt_name == 'sgd':
            opt = torch.optim.SGD([p, q], lr=lr, momentum=0.9, weight_decay=lam)
        else:
            opt = torch.optim.AdamW([p, q], lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=lam)
        for _ in range(T):
            p.grad = torch.zeros_like(p)
            q.grad = torch.zeros_like(q)
            opt.step()
        return p.detach().double(), float(q.detach().abs().max())

    torch.manual_seed(12345)
    Xr = torch.randn(64, 64, dtype=torch.float64) * 0.3
    D = C.TASKS['digits10'](3)
    m = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=3)
    Xm = m.layers[2].weight.detach().double()
    cases = []
    for task, (eta, T) in RECIPES.items():
        for g in grid:
            if g['task'] == task and g['opt'] == 'sgd' and g['lam'] > 0:
                cases.append(('sgd', task, eta, g['lam'], T, g['decay_id']))
        for g in grid:
            if g['task'] == task and g['opt'] == 'adamw' and g['lam'] > 0 and g['lr'] == picks[task]:
                cases.append(('adamw', task, g['lr'], g['lam'], T, g['decay_id']))
    summ = {}
    for opt_name, task, lr, lam, T, did in cases:
        for dtype in (torch.float32, torch.float64):
            for name, X0 in (('randn', Xr), ('mlp_seed3_layer2', Xm)):
                W, bmax = run(opt_name, lr, lam, T, dtype, X0)
                X0d = X0.to(dtype).double()
                if opt_name == 'sgd':
                    a = float(aT_sgd_mp(lr, lam, T))
                    errs = {'recurrence': float((W - a * X0d).norm() / (a * X0d).norm())}
                else:
                    a = float(aT_adam_mp(lr, lam, T))
                    a32 = float(np.float32(1.0 - lr * lam)) ** T
                    errs = {'spec': float((W - a * X0d).norm() / (a * X0d).norm()),
                            'fl32': float((W - a32 * X0d).norm() / (a32 * X0d).norm())}
                    if dtype == torch.float32:  # emulate: multiply by the float32 factor in float32, T times
                        f = torch.tensor(np.float32(1.0 - lr * lam))
                        E = X0.to(torch.float32).clone()
                        for _ in range(T):
                            E = E * f
                        errs['emulated_vs_torch_maxabs'] = float((E.double() - W).abs().max())
                for k, v in errs.items():
                    summ.setdefault((opt_name, str(dtype)[6:], k), []).append(v)
                w(kind='pure_decay', opt=opt_name, task=task, lr=lr, lam=lam, steps=T, decay_id=did,
                  dtype=str(dtype), init=name, errs=errs, bias_absmax=bmax)
    for k, v in sorted(summ.items()):
        print(f'pure decay {k}: runs {len(v)}, max {max(v):.3e}, < 1e-5: {sum(x < 1e-5 for x in v)}/{len(v)}')
    # which float32 SGD runs miss?
    print('float32 SGD misses (> 1e-5):')
    with open(OUT) as f:
        for r in map(json.loads, f):
            if r['kind'] == 'pure_decay' and r['opt'] == 'sgd' and r['dtype'] == 'torch.float32' and \
                    r['errs']['recurrence'] >= 1e-5:
                print('  ', r['task'], r['decay_id'], r['init'], f"{r['errs']['recurrence']:.3e}")
    print('BAD', bad)
    return 0 if bad == 0 else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
