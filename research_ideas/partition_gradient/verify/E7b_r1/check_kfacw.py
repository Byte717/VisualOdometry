"""Reviewer E7b round 1: explain the 6 ft_tune rows (digits10, kfac-W / kfac-W-lg, R = 1000) where the
independent rerun differs from the builder's record.

For digits10 seed 102, beta 0.05, kfac-W, lr 0.01: (a) rerun the builder's own code and compare with its record
(determinism); (b) compare the builder's starting factors with the reviewer's (max abs difference); (c) run the
builder's FactorNet from the reviewer's factors (isolates factor rounding from the training loop).

Run: cd verify/E7b_r1 && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python check_kfacw.py
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import e7b_posthoc as PH  # noqa: E402
import rerun as RR  # noqa: E402


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    out = []
    for arm, lr, seed in [('kfac-W', 0.01, 102), ('kfac-W-lg', 0.01, 101)]:
        net = PH.Net('digits10', seed)
        Ws, info, parts = PH.lowrank_arm(net, arm, 0.05)
        res, fin = PH.run_ft(net, parts, lr, 1000, eval_at={0, 250, 1000})
        rec = [json.loads(l) for l in open(os.path.join(ROOT, 'results', 'e7b_posthoc_tune.jsonl'))]
        rec = [r for r in rec if r.get('kind') == 'ft_tune' and r['task'] == 'digits10' and r['seed'] == seed
               and r['beta'] == 0.05 and r['arm'] == arm and r['lr'] == lr][0]
        out.append(f'{arm} seed {seed} lr {lr}: builder code now: 250 {res[250][0]:.6f} 1000 {res[1000][0]:.6f}; '
                   f'builder record: 250 {rec["val_by_R"]["250"]:.6f} 1000 {rec["val_by_R"]["1000"]:.6f}')
        mine = RR.Base('digits10', seed)
        Wm, im, pm = RR.lowrank(mine, arm, 0.05)
        du = max(float((a - b).abs().max()) for a, b in zip(parts[1], pm[1]) if a.shape[1])
        dv = max(float((a - b).abs().max()) for a, b in zip(parts[2], pm[2]) if a.shape[0])
        dw = max(float((a - b).abs().max()) for a, b in zip(Ws, Wm))
        out.append(f'  ranks builder {info["ranks"]} reviewer {im["ranks"]}; max |dU| {du:.3g}, max |dV| {dv:.3g}, '
                   f'max |dW| {dw:.3g}')
        res2, _ = PH.run_ft(net, (parts[0], pm[1], pm[2], parts[3]), lr, 1000, eval_at={0, 250, 1000})
        out.append(f'  builder FactorNet from reviewer factors: 250 {res2[250][0]:.6f} 1000 {res2[1000][0]:.6f}')
        res3, _, _ = RR.ft_run(mine, (parts[0], parts[1], parts[2], 'fp32'), lr, 1000, {0, 250, 1000})
        out.append(f'  reviewer FT from builder factors: 250 {res3[250][0]:.6f} 1000 {res3[1000][0]:.6f}')
    txt = '\n'.join(out)
    print(txt)
    with open(os.path.join(HERE, 'check_kfacw_out.txt'), 'w') as f:
        f.write(txt + '\n')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
