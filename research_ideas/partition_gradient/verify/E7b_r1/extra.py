"""Reviewer E7b round 1: extra checks (exploratory, reviewer-only).

1. HB6 decomposition: how much of the +ft advantage is the post-hoc arm itself (before tuning)?
2. Grid-edge counts for small-dense picks (steps at the grid maximum), to compare with lora-scratch.
3. Step-0 weights of the builder's FactorNet equal the post-hoc weights (max abs difference), and the
   int8 / int4 re-quantisation is idempotent, on real nets (builder's code, digits10 / planted seed 0).
4. Number of distinct quantisation levels used by int4 factors (code values -7..7).

Run: cd verify/E7b_r1 && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python extra.py -> extra_out.txt
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402


def rd(n):
    with open(os.path.join(ROOT, 'results', n + '.jsonl')) as f:
        return [json.loads(l) for l in f if l.strip()]


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def main(argc: int, *argv: str) -> int:
    out = []
    fin, small = rd('e7b_posthoc_final'), rd('e7b_small')
    P = {}
    for r in fin:
        if r.get('kind') == 'posthoc':
            P.setdefault((r['task'], r['beta'], r['arm']), {})[r['seed']] = r['test']
        if r.get('kind') == 'ft_final':
            P.setdefault((r['task'], r['beta'], 'ft%d' % r['R']), {})[r['seed']] = r['test']
    for r in small:
        if r.get('kind') == 'final':
            P.setdefault((r['task'], r['beta'], r['arm']), {})[r['seed']] = r['test']
        if r.get('kind') == 'rival':
            P.setdefault((r['task'], r['beta'], 'small-dense+%d' % r['R']), {})[r['seed']] = r['test']
    picks = {(r['task'], r['beta'], r['R']): r for r in fin if r.get('kind') == 'ft_pick'}

    def d(a, b):
        ci = C.paired_ci([100 * (a[s] - b[s]) for s in range(10)])
        return f"{ci['mean']:+.1f} [{ci['lo']:+.1f}, {ci['hi']:+.1f}] {ci['wins']}/{ci['n']} {mark(ci)}"

    out.append('## 1. HB6 decomposition at beta 0.05 (test, points, seeds 0-9)')
    for t in ('digits10', 'planted', 'global'):
        arm = picks[(t, 0.05, 1000)]['arm']
        out.append(f'- {t}: picked arm {arm}')
        out.append(f'  +ft(R=1000) - same arm untuned:            {d(P[(t, 0.05, "ft1000")], P[(t, 0.05, arm)])}')
        out.append(f'  same arm untuned - small-dense+1000 (rival): {d(P[(t, 0.05, arm)], P[(t, 0.05, "small-dense+1000")])}')
        out.append(f'  same arm untuned - small-dense (picked st):  {d(P[(t, 0.05, arm)], P[(t, 0.05, "small-dense")])}')
    for t in ('digits10',):
        for b in (1 / 32, 0.1):
            arm = picks[(t, b, 1000)]['arm']
            out.append(f'- {t} beta {b}: untuned {arm} - small-dense+1000: {d(P[(t, b, arm)], P[(t, b, "small-dense+1000")])}; '
                       f'+ft - untuned: {d(P[(t, b, "ft1000")], P[(t, b, arm)])}')

    out.append('\n## 2. Grid-edge counts of the trained arms\' picks')
    pk = [r for r in small + rd('e7b_lora') if r.get('kind') == 'pick']
    for arm, smax in (('small-dense', 8000), ('small-dense-q8', 8000), ('lora-scratch', 8000)):
        rr = [r for r in pk if r['arm'] == arm]
        out.append(f"- {arm}: steps at grid max {sum(r['steps'] == smax for r in rr)}/{len(rr)} "
                   f"({sorted((r['task'], r['beta_name']) for r in rr if r['steps'] == smax)})")

    out.append('\n## 3. Step-0 weights of the builder\'s FactorNet vs post-hoc weights (builder code)')
    import e7b_posthoc as PH
    import e7b_lib as E
    for task in ('digits10', 'planted'):
        net = PH.Net(task, 0)
        for arm in ('seed+kfac-dW-q8', 'seed+kfac-dW-q4', 'seed+kfac-dW', 'kfac-W'):
            for beta in (1 / 32, 0.05, 0.2):
                Ws, info, parts = PH.lowrank_arm(net, arm, beta)
                bases, Us, Vs, bits = parts
                fn = E.FactorNet(bases, Us, Vs, net.b, bits=bits)
                W0s, b0s = fn.eval_weights()
                dw = max(float((a - b).abs().max()) for a, b in zip(W0s, Ws))
                db = max(float((a - b).abs().max()) for a, b in zip(b0s, net.b))
                # idempotence of the per-vector quantisation on the stored factors
                idem = 0.0
                if bits is not None:
                    for U, V in zip(Us, Vs):
                        if U.shape[1]:
                            Uq, Vq = E.quantise_factors(U, V, bits)
                            idem = max(idem, float((Uq - U).abs().max()), float((Vq - V).abs().max()))
                out.append(f'- {task} {arm} beta {beta}: max |W_step0 - W_posthoc| = {dw:.3g}, bias diff {db:.3g}, '
                           f'requantisation change {idem:.3g}')
        # int4 levels
        Ws, info, parts = PH.lowrank_arm(net, 'seed+kfac-dW-q4', 0.05)
        levels = set()
        for U, V in zip(parts[1], parts[2]):
            for k in range(U.shape[1]):
                for vec in (U[:, k], V[k]):
                    _, q, _ = E.quantise_vec(vec, 4)
                    levels |= set(int(x) for x in q.tolist())
        out.append(f'- {task}: distinct int4 code values used: {len(levels)} ({sorted(levels)})')
    txt = '\n'.join(out)
    with open(os.path.join(HERE, 'extra_out.txt'), 'w') as f:
        f.write(txt + '\n')
    print(txt)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
