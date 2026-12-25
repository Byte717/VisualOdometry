"""E7c exploratory (not pre-registered): two checks of the small-dense comparator of HC2.

Added after the primary finals: at global beta 0.1 the pre-registered small-dense pick sat at the corner of its
grid (lowest lr 0.01, most steps 8000), and the LoRA arms store 321-330 biases against 61-91 for small-dense.
  small-dense-ext  same net as small-dense (width w_s), extended grid lr {0.003, 0.01, 0.03, 0.1} x
                   steps {2000, 4000, 8000, 16000}.
  small-dense-tot  the largest equal width whose weight values + bias values <= budget + the LoRA arms' bias
                   values (total stored values matched to the LoRA arms' maximum), same extended grid.
Picked on val with tuning seeds 100-102 (shorter grid points read as checkpoints of the 16000-step run, as in
e7c_run.py), finals on seeds 0-9. Records: results/e7c_sdext_s<k>.jsonl.
Usage (from code/): e7c_sdext.py <shard> <nshards>
"""
import itertools
import math
import os
import time

import numpy as np

import common as C
from e7c_run import BETAS, FINAL, TASKS, TUNE, budget_values, dense_dims, layer_shapes, shard_of, small_width, \
    weight_values

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_PATHS = [os.path.join(HERE, f) for f in ('e7c_sdext.py', 'e7c_run.py', 'common.py', 'e6c_kfac.py', 'e6d_alloc.py')]
LRS, STEPS = [0.003, 0.01, 0.03, 0.1], [2000, 4000, 8000, 16000]
ARMS = ['small-dense-ext', 'small-dense-tot']


def lora_bias(D):
    return sum(m for m, _ in layer_shapes(D))


def width(arm, D, beta):
    if arm == 'small-dense-ext':
        return small_width(D, beta)
    cap = budget_values(D, beta) + lora_bias(D)
    w = 1
    while weight_values(dense_dims(D, w + 1)) + 5 * (w + 1) + D['n_out'] <= cap:
        w += 1
    return w


def make(arm, D, beta, seed):
    w = width(arm, D, beta)
    m = C.MLP(D['d_in'], [w] * 5, D['n_out'], seed=seed)
    info = dict(width=w, stored=sum(L.weight.numel() for L in m.layers), n_bias=sum(L.bias.numel() for L in m.layers),
                n_trainable=C.n_params(m), budget=budget_values(D, beta), lora_bias=lora_bias(D))
    return m, info


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    shard, nsh = int(argv[1]), int(argv[2])
    rec = C.Recorder(f'e7c_sdext_s{shard}', CODE_PATHS)
    jobs = [(t, b, a) for b in BETAS for t in TASKS for a in ARMS]
    sh = shard_of(jobs, [1.0] * len(jobs), nsh)
    for j, (task, beta, arm) in enumerate(jobs):
        if sh[j] != shard:
            continue
        vals = {}
        for lr in LRS:
            for s in TUNE:
                D = C.TASKS[task](s)
                t0 = time.time()
                m, info = make(arm, D, beta, s)
                out = {}

                def hook(i, mm):
                    if (i + 1) in STEPS:
                        out[i + 1] = C.evaluate(mm, D['Xva'], D['yva'], D['n_out'])

                C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], C.Batches(len(D['Xtr']), 64, s), max(STEPS), lr, hook=hook)
                for st in STEPS:
                    va, vl = out[st]
                    vals.setdefault((lr, st), []).append(va)
                    rec.write(kind='tune', task=task, beta=beta, arm=arm, lr=lr, steps=st, seed=s, val=va, val_loss=vl,
                              diverged=not math.isfinite(vl), run_steps=max(STEPS), wall_s=round(time.time() - t0, 2),
                              **info)
        best, bv = None, -1.0
        for lr, st in itertools.product(LRS, STEPS):
            if np.mean(vals[(lr, st)]) > bv:
                best, bv = (lr, st), float(np.mean(vals[(lr, st)]))
        lr, st = best
        for s in FINAL:
            D = C.TASKS[task](s)
            t0 = time.time()
            m, info = make(arm, D, beta, s)
            C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], C.Batches(len(D['Xtr']), 64, s), st, lr)
            va, vl = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])
            te, tl = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])
            rec.write(kind='final', task=task, beta=beta, arm=arm, lr=lr, steps=st, tune_val=bv, seed=s, val=va,
                      val_loss=vl, test=te, test_loss=tl, diverged=not math.isfinite(vl),
                      wall_s=round(time.time() - t0, 2), **info)
        print(task, beta, arm, 'picked', best, round(bv, 4), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
