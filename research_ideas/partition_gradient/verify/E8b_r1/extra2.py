"""Review round 1 of E8b, exploratory (reviewer's check; changes no verdict).

Does the K-FAC predicted error E track the actual training-loss increase where qmix-refit and best-fixed-refit
differ most? For every task at beta 1/32 and 0.05 (weights mode), final seeds 0-9, it rebuilds the qmix-refit arm
and the recorded best-fixed-refit pick from the recorded ranks / bits with my reimplementation (rerun.py, which
reproduced every builder row bit for bit) and measures the mean training loss on the first 1024 training examples
(no val or test read). Reports, per cell: how often qmix-refit has the lower predicted E, how often it has the lower
actual training loss, and the recorded test difference for reference.

Run: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python ../verify/E8b_r1/extra2.py
Output: verify/E8b_r1/extra2_out.txt, verify/E8b_r1/extra2_loss.jsonl
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rerun as RR  # noqa: E402
import common as C  # noqa: E402

OUT = []
TASKS = ['digits10', 'planted', 'global']
FINAL = list(range(10))
BETAS = [1 / 32, 0.05]


def say(*a):
    s = ' '.join(str(x) for x in a)
    OUT.append(s)
    print(s, flush=True)


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    fin = C.read_jsonl('e8b_final')
    R = {(r['task'], r['mode'], r['beta'], r['arm'], r['seed']): r for r in fin if r['kind'] == 'arm'}
    picks = {(p['task'], p['mode'], p['beta']): p for p in fin if p['kind'] == 'pick'}
    wpath = os.path.join(HERE, 'extra2_loss.jsonl')
    if os.path.exists(wpath):
        os.remove(wpath)  # deterministic; rewritten whole each run
    w = RR.Writer(wpath)
    res = defaultdict(list)
    for task in TASKS:
        for s in FINAL:
            net = RR.MyNet(task, s)
            X, y, n_out = net.D['Xtr'][:1024], net.D['ytr'][:1024], net.D['n_out']

            def loss_of(Ws):
                with torch.no_grad():
                    for L, W_, bb in zip(net.shell.layers, Ws, net.bias):
                        L.weight.copy_(W_.float())
                        L.bias.copy_(bb)
                    return float(C.loss_fn(net.shell(X), y, n_out))
            for beta in BETAS:
                bfr = picks[(task, 'weights', beta)]['best_fixed_refit']
                out = {}
                for arm in ('qmix-refit', bfr):
                    r0 = R[(task, 'weights', beta, arm, s)]
                    Ws = [net.layer_w(l, rr, bb, True)[0] for l, (rr, bb) in enumerate(zip(r0['ranks'], r0['bits']))]
                    out[arm] = dict(pred_E=r0['pred_E'], loss=loss_of(Ws), test=r0['test'])
                w.write(kind='pair', task=task, seed=s, beta=beta, best_fixed_refit=bfr, arms=out)
                res[(task, beta)].append((bfr, out))
    for task in TASKS:
        for beta in BETAS:
            rows = res[(task, beta)]
            bfr = rows[0][0]
            pe = sum(o['qmix-refit']['pred_E'] < o[bfr]['pred_E'] for _, o in rows)
            lo = sum(o['qmix-refit']['loss'] < o[bfr]['loss'] for _, o in rows)
            dl = np.mean([o['qmix-refit']['loss'] - o[bfr]['loss'] for _, o in rows])
            dt = np.mean([100 * (o['qmix-refit']['test'] - o[bfr]['test']) for _, o in rows])
            say(f'- {task} beta {beta:.4g}: qmix-refit vs {bfr}: lower predicted E in {pe}/10, lower actual training loss '
                f'in {lo}/10 (mean difference {dl:+.4f}); recorded test difference {dt:+.2f} points')
    say('\nEXIT 0')
    with open(os.path.join(HERE, 'extra2_out.txt'), 'w') as f:
        f.write('\n'.join(OUT) + '\n')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
