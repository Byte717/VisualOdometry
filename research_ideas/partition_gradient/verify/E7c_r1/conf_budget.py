"""Reviewer E7c round 1, confound test (exploratory, not pre-registered): does HC1's gain on planted and global
come from where the gradient puts the rank, or from spending more of the budget?

On planted / global at beta 0.1 the uniform rule of lora-u spends 1,173 of 1,674 values; lora-galloc / lora-gboth
spend 1,597-1,641. Two uniform-style arms with random (He-uniform, generator 50,000 + s) V and U = 0 that spend
about as much as the greedy arms:
  lora-ufill   ranks [2, 3, 3, 3, 2, 1] = 1,641 values (= the greedy arms' maximum; within budget)
  lora-ufill3  ranks [1, 3, 3, 3, 3, 1] = 1,685 values (uniform rank 3 on the hidden layers; 11 values OVER budget,
               which favours this arm)
plus lora-u and lora-gboth rebuilt with the builder's code (their pre-registered grid points must reproduce the
builder's tuning rows bit for bit).
Grid: lr {0.001, 0.003, 0.01, 0.03, 0.1} x steps {4000, 8000, 16000} (lr 0.1 only up to 8000), tuning seeds
100-102 (val only), finals 0-9 for (a) the pick on the pre-registered grid lr {0.003..0.1} x {4000, 8000} and
(b) the pick on the extended grid. Records: verify/E7c_r1/conf_budget.jsonl.

Usage: cd verify/E7c_r1 && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python conf_budget.py <shard> <nshards>
"""
import itertools
import json
import math
import os
import sys
import time
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402
import e7c_run as E  # noqa: E402

OUT = os.path.join(HERE, 'conf_budget.jsonl')
LRS = [0.001, 0.003, 0.01, 0.03, 0.1]
STEPS = [4000, 8000, 16000]
PRE_LRS, PRE_STEPS = [0.003, 0.01, 0.03, 0.1], [4000, 8000]
FILL = {'lora-ufill': [2, 3, 3, 3, 2, 1], 'lora-ufill3': [1, 3, 3, 3, 3, 1]}
ARMS = ['lora-u', 'lora-gboth', 'lora-ufill', 'lora-ufill3']
TASKS = ['planted', 'global']
BETA = 0.1


def make(arm, D, seed):
    if arm in FILL:
        shapes = E.layer_shapes(D)
        ranks = FILL[arm]
        W0 = [L.weight.detach().clone() for L in C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed).layers]
        Vs = E.he_V(ranks, shapes, seed)
        Us = [torch.zeros(m, r) for r, (m, _) in zip(ranks, shapes)]
        net = E.LoRANet(W0, Us, Vs, [torch.zeros(m) for m, _ in shapes])
        return net, C.Batches(len(D['Xtr']), 64, seed), dict(ranks=ranks, stored=net.stored_values(),
                                                             budget=E.budget_values(D, BETA))
    net, bat, _, info = E.build(arm, D, seed, BETA, lr=None, steps=None)
    return net, bat, dict(ranks=info['ranks'], stored=info['stored'], budget=info['budget'])


def pick(vals, lrs, sts):
    best, bv = None, -1.0
    for lr, st in itertools.product(lrs, sts):
        if (lr, st) not in vals:
            continue
        v = float(np.mean(vals[(lr, st)]))
        if v > bv:
            best, bv = (lr, st), v
    return best, bv


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    warnings.filterwarnings('ignore', message='Full backward hook is firing')
    shard, nsh = int(argv[1]), int(argv[2])
    fo = open(OUT, 'a', buffering=1)

    def w(**row):
        row['t'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        fo.write(json.dumps(row) + '\n')
        fo.flush()
        os.fsync(fo.fileno())
    jobs = [(t, a) for t in TASKS for a in ARMS]
    for j, (task, arm) in enumerate(jobs):
        if j % nsh != shard:
            continue
        vals = {}
        for lr in LRS:
            last = 8000 if lr == 0.1 else 16000
            cps = [s for s in STEPS if s <= last]
            for s in E.TUNE:
                D = C.TASKS[task](s)
                net, bat, info = make(arm, D, s)
                out = {}

                def hook(i, mm):
                    if (i + 1) in cps:
                        out[i + 1] = C.evaluate(mm, D['Xva'], D['yva'], D['n_out'])
                C.sgd_steps(net, D['Xtr'], D['ytr'], D['n_out'], bat, last, lr, hook=hook)
                for st in cps:
                    va, vl = out[st]
                    vals.setdefault((lr, st), []).append(va)
                    w(kind='tune', task=task, beta=BETA, arm=arm, lr=lr, steps=st, seed=s, val=va, val_loss=vl,
                      diverged=not math.isfinite(vl), **info)
            print(task, arm, 'lr', lr, 'tuned', flush=True)
        pk_pre = pick(vals, PRE_LRS, PRE_STEPS)
        pk_ext = pick(vals, LRS, STEPS)
        w(kind='pick', task=task, arm=arm, pre=pk_pre, ext=pk_ext)
        done = set()
        for which, ((lr, st), tv) in (('pre', pk_pre), ('ext', pk_ext)):
            if (lr, st) in done:
                continue
            done.add((lr, st))
            for s in E.FINAL:
                D = C.TASKS[task](s)
                net, bat, info = make(arm, D, s)
                C.sgd_steps(net, D['Xtr'], D['ytr'], D['n_out'], bat, st, lr)
                va, vl = C.evaluate(net, D['Xva'], D['yva'], D['n_out'])
                te, tl = C.evaluate(net, D['Xte'], D['yte'], D['n_out'])
                w(kind='final', task=task, beta=BETA, arm=arm, pick=which, lr=lr, steps=st, tune_val=tv, seed=s, val=va,
                  test=te, val_loss=vl, diverged=not math.isfinite(vl), **info)
            print(task, arm, which, (lr, st), round(tv, 4), 'finals done', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
