"""E7b (SPEC_E7.md): nets trained at the byte budget from the start (arms 14 and 15) and HB6's rival.

Usage
  e7b_small.py small   small-dense (fp32) and small-dense-q8 (int8 weights, one fp32 scale per row):
                       5 hidden layers of the largest equal width that fits the budget; recipe on val
                       (tuning seeds 100-102) from lr {0.01, 0.03, 0.1} x steps {2000, 4000, 8000};
                       final seeds 0-9; plus the rival small-dense trained (picked steps + R) steps,
                       R in {250, 1000}, at the picked lr -> results/e7b_small.jsonl
  e7b_small.py lora    lora-scratch: frozen seeded W_0 + trainable fp32 U V of one uniform rank fitting the
                       budget (U = 0, V He-uniform); grid lr {0.003, 0.01, 0.03, 0.1} x steps {4000, 8000}
                       -> results/e7b_lora.jsonl

Constant lr and a deterministic batch stream make a run evaluated at step s identical to a separate run of s
steps, so one run per (lr, seed) is evaluated at every step count of the grid (checked once per part:
kind 'nest_check').
"""
import time

import numpy as np
import torch

import common as C
import e7b_lib as E

TUNE, FINAL = [100, 101, 102], list(range(10))
TASKS = ['digits10', 'planted', 'global']
SD_LRS, SD_STEPS = [0.01, 0.03, 0.1], [2000, 4000, 8000]
LO_LRS, LO_STEPS = [0.003, 0.01, 0.03, 0.1], [4000, 8000]
RS = [250, 1000]


def task_info(task):
    D = C.TASKS[task](0)
    return D['d_in'], D['n_out']


def train_eval(model, D, lr, seed, eval_steps, test_steps=(), quant=False):
    """Train with SGD(momentum 0.9), batch 64, stream Batches(n, 64, seed); evaluate at each step in eval_steps.
    Returns {step: dict(val, test, val_fp32)} and whether all parameters stayed finite."""
    out = {}
    last = max(eval_steps)
    shell = None

    def ev(step, mm):
        if quant:
            nonlocal shell
            import copy
            shell = copy.deepcopy(mm) if shell is None else shell
            with torch.no_grad():
                for Ls, Lm in zip(shell.layers, mm.layers):
                    Ls.weight.copy_(E.quantise_rows(Lm.weight.detach(), 8))
                    Ls.bias.copy_(Lm.bias.detach())
            target = shell
        else:
            target = mm
        r = {'val': C.evaluate(target, D['Xva'], D['yva'], D['n_out'])[0]}
        if step in test_steps:
            r['test'] = C.evaluate(target, D['Xte'], D['yte'], D['n_out'])[0]
        if quant:
            r['val_fp32'] = C.evaluate(mm, D['Xva'], D['yva'], D['n_out'])[0]
        mm.train()
        out[step] = r

    def hook(s, mm):
        if (s + 1) in eval_steps:
            ev(s + 1, mm)

    C.sgd_steps(model, D['Xtr'], D['ytr'], D['n_out'], C.Batches(len(D['Xtr']), 64, seed), last, lr, hook=hook)
    finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
    return out, finite


def run_small(rec):
    for task in TASKS:
        d_in, n_out = task_info(task)
        shapes_full = E.mlp_shapes(d_in, [64] * 5, n_out)
        for beta in E.BETAS:
            budget = E.budget_bytes(shapes_full, beta)
            for arm in ['small-dense', 'small-dense-q8']:
                q = arm == 'small-dense-q8'
                w = E.small_dense_q8_width(d_in, n_out, budget) if q else E.small_dense_width(d_in, n_out, budget)
                shapes = E.mlp_shapes(d_in, [w] * 5, n_out)
                nbytes = E.small_dense_q8_bytes(d_in, n_out, w) if q else 4 * E.dense_weight_values(shapes)
                common = dict(task=task, arm=arm, beta=beta, beta_name=E.BETA_NAMES[beta], width=w, budget=budget,
                              bytes=nbytes, leftover=budget - nbytes, bias_bytes=E.bias_bytes(shapes),
                              params=E.dense_weight_values(shapes) + sum(m for m, _ in shapes),
                              budget_ok=nbytes <= budget)
                vals = {}
                for lr in SD_LRS:
                    per = {st: [] for st in SD_STEPS}
                    for s in TUNE:
                        D = C.TASKS[task](s)
                        m = C.MLP(d_in, [w] * 5, n_out, seed=s)
                        out, finite = train_eval(m, D, lr, s, set(SD_STEPS), quant=q)
                        for st in SD_STEPS:
                            per[st].append(out[st]['val'])
                            rec.write(kind='tune_seed', seed=s, lr=lr, steps=st, val=out[st]['val'],
                                      val_fp32=out[st].get('val_fp32'), finite=finite, **common)
                    for st in SD_STEPS:
                        vals[(lr, st)] = float(np.mean(per[st]))
                        rec.write(kind='tune', lr=lr, steps=st, val=vals[(lr, st)], **common)
                lr, st = max(vals, key=lambda k: (vals[k], -SD_LRS.index(k[0]), -SD_STEPS.index(k[1])))
                rec.write(kind='pick', lr=lr, steps=st, val=vals[(lr, st)], **common)
                for s in FINAL:
                    D = C.TASKS[task](s)
                    m = C.MLP(d_in, [w] * 5, n_out, seed=s)
                    t0 = time.time()
                    if q:
                        out, finite = train_eval(m, D, lr, s, {st}, test_steps={st}, quant=True)
                        rec.write(kind='final', seed=s, lr=lr, steps=st, val=out[st]['val'], test=out[st]['test'],
                                  val_fp32=out[st]['val_fp32'], finite=finite, secs=round(time.time() - t0, 2),
                                  **common)
                    else:
                        ev_steps = {st} | {st + R for R in RS}
                        out, finite = train_eval(m, D, lr, s, ev_steps, test_steps=ev_steps)
                        rec.write(kind='final', seed=s, lr=lr, steps=st, val=out[st]['val'], test=out[st]['test'],
                                  finite=finite, secs=round(time.time() - t0, 2), **common)
                        for R in RS:
                            rec.write(kind='rival', seed=s, lr=lr, steps=st + R, R=R, picked_steps=st,
                                      val=out[st + R]['val'], test=out[st + R]['test'], finite=finite, **common)
                print(task, E.BETA_NAMES[beta], arm, 'w', w, 'pick', lr, st, round(vals[(lr, st)], 4), flush=True)
    # nesting check: a separate 2000-step run equals the 2000-step evaluation of an 8000-step run
    D = C.TASKS['planted'](100)
    a, _ = train_eval(C.MLP(20, [12] * 5, 1, seed=100), D, 0.03, 100, {2000, 8000})
    b, _ = train_eval(C.MLP(20, [12] * 5, 1, seed=100), D, 0.03, 100, {2000})
    rec.write(kind='nest_check', task='planted', seed=100, width=12, lr=0.03, val_nested=a[2000]['val'],
              val_separate=b[2000]['val'], match=a[2000]['val'] == b[2000]['val'])


def run_lora(rec):
    for task in TASKS:
        d_in, n_out = task_info(task)
        shapes = E.mlp_shapes(d_in, [64] * 5, n_out)
        for beta in E.BETAS:
            budget = E.budget_bytes(shapes, beta)
            r = E.lora_rank(shapes, budget)
            common = dict(task=task, arm='lora-scratch', beta=beta, beta_name=E.BETA_NAMES[beta], rank=r,
                          budget=budget, bias_bytes=E.bias_bytes(shapes))
            if r == 0:
                rec.write(kind='infeasible', error='rank 1 in every layer does not fit the budget',
                          bytes_rank1=E.lora_bytes(shapes, 1), **common)
                print(task, E.BETA_NAMES[beta], 'lora infeasible', flush=True)
                continue
            nbytes = E.lora_bytes(shapes, r)
            common.update(bytes=nbytes, leftover=budget - nbytes, budget_ok=nbytes <= budget)
            vals = {}
            for lr in LO_LRS:
                per = {st: [] for st in LO_STEPS}
                for s in TUNE:
                    D = C.TASKS[task](s)
                    m = E.LoRAScratch(C, D, r, s)
                    out, finite = train_eval(m, D, lr, s, set(LO_STEPS))
                    for st in LO_STEPS:
                        per[st].append(out[st]['val'])
                        rec.write(kind='tune_seed', seed=s, lr=lr, steps=st, val=out[st]['val'], finite=finite,
                                  **common)
                for st in LO_STEPS:
                    vals[(lr, st)] = float(np.mean(per[st]))
                    rec.write(kind='tune', lr=lr, steps=st, val=vals[(lr, st)], **common)
            lr, st = max(vals, key=lambda k: (vals[k], -LO_LRS.index(k[0]), -LO_STEPS.index(k[1])))
            rec.write(kind='pick', lr=lr, steps=st, val=vals[(lr, st)], **common)
            for s in FINAL:
                D = C.TASKS[task](s)
                m = E.LoRAScratch(C, D, r, s)
                t0 = time.time()
                out, finite = train_eval(m, D, lr, s, {st}, test_steps={st})
                rec.write(kind='final', seed=s, lr=lr, steps=st, val=out[st]['val'], test=out[st]['test'],
                          finite=finite, trainable=sum(p.numel() for p in m.parameters()),
                          secs=round(time.time() - t0, 2), **common)
            print(task, E.BETA_NAMES[beta], 'lora r', r, 'pick', lr, st, round(vals[(lr, st)], 4), flush=True)


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    part = argv[1]
    rec = C.Recorder('e7b_' + part, [__file__, C.__file__, E.__file__])
    print('code', rec.code, flush=True)
    {'small': run_small, 'lora': run_lora}[part](rec)
    print('EXIT 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
