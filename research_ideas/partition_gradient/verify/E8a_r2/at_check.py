"""Review E8a round 2: a_T, decay grids and the pure-decay check, redone with my own code.

1. a_T from the SPEC recurrence in 50-digit arithmetic (mpmath), against every a_T recorded in the grid, net and
   repair records (SGD and AdamW, including the edge lr 1e-2 grid).
2. My own bisection for the SGD targets (50 digits), rounded to 3 significant digits, against the recorded lambdas;
   the AdamW lambdas from the closed form.
3. Pure decay with torch.optim.SGD / torch.optim.AdamW exactly as the SPEC words them (zero data gradient, recipe
   lr and steps), on a seeded MLP (seed 3, not the builder's seed 0), float64 and float32. Error = max over layers of
   |W_T - a_T W_0|_F / |a_T W_0|_F. Also a float64 hand-written SGD with momentum buffer m_{-1} = 0 (the SPEC's
   recurrence form, m_0 = d_0), to confirm torch's buffer convention.
Usage: at_check.py   (from this folder)
"""
import json
import os
import sys

import mpmath as mp
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402

mp.mp.dps = 50
RECIPE = {'digits10': (0.03, 4000), 'planted': (0.03, 4000), 'global': (0.1, 2000)}
MU = mp.mpf('0.9')


def aT_exact(eta, lam, T):
    """State (a_t, b_{t-1}) -> (a_{t+1}, b_t): b_t = mu b_{t-1} + lam a_t, a_{t+1} = a_t - eta b_t.
    a_T = first entry of M^T (1, 0) with M = [[1 - eta lam, -eta mu], [lam, mu]] (50 digits)."""
    eta, lam = mp.mpf(repr(eta)) if not isinstance(eta, mp.mpf) else eta, mp.mpf(repr(lam)) if not isinstance(lam, mp.mpf) else lam
    M = mp.matrix([[1 - eta * lam, -eta * MU], [lam, MU]])
    P = M ** T
    return P[0, 0]


def bisect(eta, T, target):
    lo, hi = mp.mpf('1e-8'), mp.mpf('1e-2')
    for _ in range(200):
        mid = mp.sqrt(lo * hi)
        if aT_exact(eta, mid, T) > target:
            lo = mid
        else:
            hi = mid
    return float(mp.sqrt(lo * hi))


def jl(name):
    return [json.loads(l) for l in open(os.path.join(ROOT, 'results', name + '.jsonl')) if l.strip()]


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    out = open(os.path.join(HERE, 'at_check.jsonl'), 'w')
    # 1. recorded a_T vs exact
    worst = {}
    seen = {}
    for name in ('e8a_grid', 'e8a_sgd_a', 'e8a_sgd_b', 'e8a_adam_a', 'e8a_adamtune', 'e8a_r1_adamedge', 'e8a_r1_proj'):
        for r in jl(name):
            if r.get('kind') not in ('grid', 'net', 'proj') or 'error' in r:
                continue
            k = (r['opt'], r['task'], r['lr'], r['lam'])
            if k not in seen:
                eta, T = r['lr'], r['steps']
                if r['opt'] == 'sgd':
                    seen[k] = (aT_exact(eta, r['lam'], T), None)
                else:
                    f32 = mp.mpf(float(np.float32(1 - eta * r['lam'])))
                    seen[k] = (f32 ** T, (1 - mp.mpf(repr(eta)) * mp.mpf(repr(r['lam']))) ** T)
            ex, spec = seen[k]
            rel = float(abs(mp.mpf(r['a_T']) - ex) / ex) if ex != 0 else float(abs(r['a_T']))
            worst[(name, r['opt'])] = max(worst.get((name, r['opt']), 0.0), rel)
            if spec is not None and 'a_T_spec' in r:
                rel2 = float(abs(mp.mpf(r['a_T_spec']) - spec) / spec)
                worst[(name, 'adamw spec')] = max(worst.get((name, 'adamw spec'), 0.0), rel2)
    for k, v in worst.items():
        print(f'recorded a_T vs exact, {k}: max relative error {v:.2e}')
        out.write(json.dumps(dict(check='aT_records', what=list(k), max_rel=v)) + '\n')
    # 2. grids
    grid = jl('e8a_grid')
    ok = n = 0
    for task, (eta, T) in RECIPE.items():
        for tg in (0.9, 0.7, 0.5, 0.1, 0.03):
            lam = float(f'{bisect(eta, T, tg):.3g}')
            rec = [r for r in grid if r['opt'] == 'sgd' and r['task'] == task and r['target'] == tg][0]
            n += 1
            ok += lam == rec['lam']
            print(f'SGD {task} target {tg}: my lambda {lam:g}, recorded {rec["lam"]:g}, exact a_T at it '
                  f'{float(aT_exact(eta, lam, T)):.6g}')
            out.write(json.dumps(dict(check='sgd_lambda', task=task, target=tg, mine=lam, rec=rec['lam'])) + '\n')
    print(f'SGD lambdas equal: {ok}/{n}')
    ok = n = 0
    for r in grid:
        if r['opt'] != 'adamw' or r['target'] == 1.0:
            continue
        lam = float(f"{(1 - r['target'] ** (1 / r['steps'])) / r['lr']:.3g}")
        n += 1
        ok += lam == r['lam']
    edge = [r for r in jl('e8a_r1_adamedge') if r['kind'] == 'net' and r.get('stage') == 'edge_grid' and r['lam'] > 0]
    for r in edge:
        lam = float(f"{(1 - r['a_T_target'] ** (1 / r['steps'])) / r['lr']:.3g}")
        n += 1
        ok += lam == r['lam']
    print(f'AdamW lambdas (SPEC grid and edge lr) equal to the closed form: {ok}/{n}')
    out.write(json.dumps(dict(check='adam_lambda', equal=ok, n=n)) + '\n')
    # 3. pure decay
    D = C.TASKS['digits10'](3)
    print('\npure decay (seed 3 MLP, recipe lr and steps); error = max_l |W_T - a W_0| / |a W_0|')
    cases = [('sgd', 'digits10', 1e-3), ('sgd', 'digits10', 2.98e-4), ('sgd', 'global', 1.14e-3), ('sgd', 'global', 1e-2),
             ('adamw', 'digits10', (3e-3, 0.0297)), ('adamw', 'global', (3e-3, 0.584)), ('adamw', 'digits10', (0.01, 0.0876)),
             ('adamw', 'planted', (3e-4, 2.92))]
    for opt, task, par in cases:
        Dt = C.TASKS[task](3)
        eta, T = RECIPE[task]
        if opt == 'adamw':
            eta, lam = par
        else:
            lam = par
        for dtype in (torch.float64, torch.float32):
            m = C.MLP(Dt['d_in'], [64] * 5, Dt['n_out'], seed=3).to(dtype)
            W0 = [L.weight.detach().double().clone() for L in m.layers]
            ps = list(m.parameters())
            if opt == 'sgd':
                o = torch.optim.SGD(ps, lr=eta, momentum=0.9, weight_decay=lam)
            else:
                o = torch.optim.AdamW(ps, lr=eta, betas=(0.9, 0.999), eps=1e-8, weight_decay=lam)
            for _ in range(T):
                for p in ps:
                    p.grad = torch.zeros_like(p)
                o.step()
            if opt == 'sgd':
                a_list = [('recurrence', float(aT_exact(eta, lam, T)))]
            else:
                a_list = [('SPEC (1-eta lam)^T', float((1 - mp.mpf(repr(eta)) * mp.mpf(repr(lam))) ** T)),
                          ('fl32(1-eta lam)^T', float(mp.mpf(float(np.float32(1 - eta * lam))) ** T))]
            for an, a in a_list:
                err = max(float((L.weight.detach().double() - a * w0).norm() / (a * w0).norm())
                          for L, w0 in zip(m.layers, W0))
                bmax = max(float(L.bias.detach().abs().max()) for L in m.layers)
                print(f'  {opt} {task} lr {eta:g} lam {lam:g} {str(dtype)[6:]} a_T[{an}] {a:.6g}: error {err:.2e} '
                      f'{"< 1e-5" if err < 1e-5 else ">= 1e-5"}; max |bias| {bmax}')
                out.write(json.dumps(dict(check='pure_decay', opt=opt, task=task, lr=eta, lam=lam, dtype=str(dtype),
                                          a_rule=an, a_T=a, err=err, bias_max=bmax)) + '\n')
    # hand-written SGD (SPEC form m_{-1} = 0) vs torch SGD, float64, random matrix
    g = torch.Generator().manual_seed(7)
    W0 = torch.randn(30, 20, generator=g, dtype=torch.float64)
    p = torch.nn.Parameter(W0.clone())
    o = torch.optim.SGD([p], lr=0.03, momentum=0.9, weight_decay=1e-3)
    W, mbuf = W0.clone(), torch.zeros_like(W0)
    for _ in range(4000):
        p.grad = torch.zeros_like(p)
        o.step()
        d = 1e-3 * W
        mbuf = 0.9 * mbuf + d
        W = W - 0.03 * mbuf
    rel = float((p.detach() - W).norm() / W.norm())
    print(f'\nhand-written SPEC-form SGD (m_-1 = 0) vs torch SGD, float64: relative difference {rel:.1e}')
    out.write(json.dumps(dict(check='sgd_buffer_convention', rel=rel)) + '\n')
    print('EXIT 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
