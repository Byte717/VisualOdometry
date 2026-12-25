"""E7c repair after review round 1 (exploratory, NOT pre-registered; added after the review
verify/E7c_r1/REVIEW.md, issue B1). Question: is the HC1 gain (lora-gboth - lora-u) on planted and global due to
the gradient (where the rank goes, which directions V starts in) or to spending more of the budget?

On planted and global at beta 0.1 the uniform rule of lora-u spends 1,173 of 1,674 values, while the greedy ranks
of lora-galloc / lora-gboth spend 1,597-1,641. Two budget-filling control arms (U = 0, biases 0, frozen W0 as in
every LoRA arm of e7c_run.py):

  lora-ufill       ranks = "fill" ranks (below), V He-uniform from generator 50,000 + s (as lora-u). No gradient
                   information at all.
  lora-ginit-fill  ranks = the same fill ranks, V = the gradient directions of lora-ginit (rows q_k^T A^-1 of the
                   whitened start gradient B G A, each rescaled to norm sqrt(2)). Gradient directions, no gradient
                   ranks.

Fill rule (fixed before any run of this script): start from lora-u's uniform ranks (e7c_run.uniform_ranks); then
pass over the layers from the input layer to the output layer and add one rank to a layer if its rank is below
min(m_l, n_l) and its cost m_l + n_l fits in the values left; repeat full passes until a pass adds nothing.
Resulting ranks (input layer first): planted / global beta 0.1 [2, 3, 3, 3, 2, 1] = 1,641 values (budget 1,674);
beta 0.05 [2, 1, 1, 1, 1, 1] = 745 (budget 828); digits10 beta 0.1 [3, 3, 3, 3, 3, 1] = 1,994 (unchanged: nothing
fits in the 16 values left, so lora-ufill = lora-u and lora-ginit-fill = lora-ginit there; used as a built-in
check); digits10 beta 0.05 [2, 2, 1, 1, 1, 1] = 970 (budget 990).

With lora-u, lora-galloc (gradient ranks, random V), lora-ginit and lora-gboth this gives, at about equal spend,
a 2 x 2 of {fill ranks, gradient ranks} x {random V, gradient V}: lora-ufill, lora-ginit-fill, lora-galloc,
lora-gboth.

Modes (from code/; shards balance the work, at most 2 processes):
  e7c_fill.py tune <shard> <nsh>    pre-registered LoRA grid lr {0.003, 0.01, 0.03, 0.1} x steps {4000, 8000},
                                    tuning seeds 100-102 (val only), 3 tasks x betas {0.05, 0.1} x the 2 fill arms
                                    -> results/e7c_fill_tune_s<k>.jsonl
  e7c_fill.py final <shard> <nsh>   picked recipe (best mean val, ties -> first grid point), final seeds 0-9
                                    -> results/e7c_fill_final_s<k>.jsonl
  e7c_fill.py fresh <shard> <nsh>   fresh seeds 10-19 (no part in any pick), beta 0.1, 3 tasks, arms lora-u,
                                    lora-galloc, lora-ginit, lora-gboth (primary picks) and the 2 fill arms (their
                                    picks) -> results/e7c_fill_fresh_s<k>.jsonl
  e7c_fill.py ext <shard> <nsh>     extended grid (robustness of B1's fairness note): lr {0.001, 0.003, 0.01, 0.03,
                                    0.1} x steps {4000, 8000, 16000} (lr 0.1 only up to 8000, as in the review),
                                    planted and global, beta 0.1, arms lora-u, lora-galloc, lora-gboth and the 2 fill
                                    arms; tuning seeds 100-102, then finals 0-9 at the extended-grid pick when it
                                    differs from the pre-registered-grid pick -> results/e7c_fill_ext_s<k>.jsonl
  e7c_fill.py info                  print the fill ranks and values per task and beta (no training)
"""
import itertools
import math
import os
import time
import warnings

import numpy as np
import torch

import common as C
import e7c_run as E
from e6c_kfac import sqrt_pair

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_PATHS = [os.path.join(HERE, f) for f in ('e7c_fill.py', 'e7c_run.py', 'common.py', 'e6c_kfac.py', 'e6d_alloc.py')]

FILL_ARMS = ['lora-ufill', 'lora-ginit-fill']
PRIMARY_LORA = ['lora-u', 'lora-galloc', 'lora-ginit', 'lora-gboth']
FRESH = list(range(10, 20))
FRESH_ARMS = PRIMARY_LORA + FILL_ARMS
EXT_TASKS, EXT_BETA = ['planted', 'global'], 0.1
EXT_ARMS = ['lora-u', 'lora-galloc', 'lora-gboth'] + FILL_ARMS
EXT_LRS, EXT_STEPS = [0.001, 0.003, 0.01, 0.03, 0.1], [4000, 8000, 16000]
EXT_MAX_STEPS = {0.1: 8000}


def fill_ranks(D, budget):
    """lora-u's uniform ranks, then one rank at a time in passes input -> output while the cost fits."""
    shapes = E.layer_shapes(D)
    _, ranks, cost = E.uniform_ranks(D, budget)
    ranks, left = list(ranks), budget - cost
    added = True
    while added:
        added = False
        for i, (m, n) in enumerate(shapes):
            if ranks[i] < min(m, n) and m + n <= left:
                ranks[i] += 1
                left -= m + n
                added = True
    return ranks


def build_fill(arm, D, seed, beta):
    shapes = E.layer_shapes(D)
    budget = E.budget_values(D, beta)
    m0 = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed)
    W0 = [L.weight.detach().clone() for L in m0.layers]
    biases = [torch.zeros(m) for m, _ in shapes]
    ranks = fill_ranks(D, budget)
    if arm == 'lora-ufill':
        Vs = E.he_V(ranks, shapes, seed)
    elif arm == 'lora-ginit-fill':
        _, G, Sh, Sg = E.start_stats(D, seed)
        metric = [(sqrt_pair(sh), sqrt_pair(sg)) for sh, sg in zip(Sh, Sg)]
        Ms = [B @ g @ A for g, ((A, _), (B, _)) in zip(G, metric)]
        Vs = E.grad_V(ranks, Ms, metric)
    else:
        raise ValueError(arm)
    Us = [torch.zeros(m, r) for r, (m, _) in zip(ranks, shapes)]
    net = E.LoRANet(W0, Us, Vs, biases)
    info = dict(budget=budget, ranks=ranks, uniform_ranks=E.uniform_ranks(D, budget)[1], stored=net.stored_values(),
                n_bias=net.n_bias(), n_trainable=C.n_params(net))
    return net, C.Batches(len(D['Xtr']), 64, seed), info


def make(arm, D, seed, beta, lr, steps):
    if arm in FILL_ARMS:
        return build_fill(arm, D, seed, beta)
    net, bat, nsteps, info = E.build(arm, D, seed, beta, lr=lr, steps=steps)
    assert nsteps == steps  # no warm-up arms here
    return net, bat, info


def tune_one(rec, task, beta, arm, lrs, steps_of_lr, grid_name):
    """One run per (lr, seed) to the longest steps; the shorter grid points are its checkpoints (constant lr, same
    stream; verified bit-exact by e7c_run.py check)."""
    for lr in lrs:
        cps = steps_of_lr(lr)
        total = max(cps)
        for s in E.TUNE:
            D = C.TASKS[task](s)
            t0 = time.time()
            base = dict(kind='tune', grid=grid_name, task=task, beta=beta, arm=arm, lr=lr, seed=s)
            try:
                net, bat, info = make(arm, D, s, beta, lr, total)
                E.check_budget(info)
                out = {}

                def hook(i, mm):
                    if (i + 1) in cps:
                        out[i + 1] = C.evaluate(mm, D['Xva'], D['yva'], D['n_out'])
                C.sgd_steps(net, D['Xtr'], D['ytr'], D['n_out'], bat, total, lr, hook=hook)
                for c in cps:
                    va, vl = out[c]
                    rec.write(**base, steps=c, val=va, val_loss=vl, diverged=not math.isfinite(vl), run_steps=total,
                              wall_s=round(time.time() - t0, 2), **info)
            except Exception as e:  # recorded, never dropped
                for c in cps:
                    rec.write(**base, steps=c, val=None, error=f'{type(e).__name__}: {e}')
        print(grid_name, task, beta, arm, 'lr', lr, 'tuned', flush=True)


def final_one(rec, task, beta, arm, lr, steps, tv, seeds, kind, extra=None):
    for s in seeds:
        D = C.TASKS[task](s)
        t0 = time.time()
        base = dict(kind=kind, task=task, beta=beta, arm=arm, lr=lr, steps=steps, tune_val=tv, seed=s, **(extra or {}))
        try:
            net, bat, info = make(arm, D, s, beta, lr, steps)
            E.check_budget(info)
            C.sgd_steps(net, D['Xtr'], D['ytr'], D['n_out'], bat, steps, lr)
            va, vl = C.evaluate(net, D['Xva'], D['yva'], D['n_out'])
            te, tl = C.evaluate(net, D['Xte'], D['yte'], D['n_out'])
            rec.write(**base, val=va, val_loss=vl, test=te, test_loss=tl,
                      diverged=not (math.isfinite(vl) and E.finite(net)), wall_s=round(time.time() - t0, 2), **info)
        except Exception as e:
            rec.write(**base, val=None, test=None, error=f'{type(e).__name__}: {e}')
    print(kind, task, beta, arm, (lr, steps), 'done', flush=True)


def pick(rows, lrs, steps_of_lr):
    """Best mean val over the tuning seeds (None -> 0); ties -> first grid point (lr outer, steps inner)."""
    best, bv = None, -1.0
    for lr in lrs:
        for st in steps_of_lr(lr):
            v = [r['val'] for r in rows if r['lr'] == lr and r['steps'] == st]
            if len(v) != len(E.TUNE):
                raise RuntimeError(f'missing tuning rows lr {lr} steps {st}: {len(v)}')
            mv = float(np.mean([x if x is not None else 0.0 for x in v]))
            if mv > bv:
                best, bv = (lr, st), mv
    return best[0], best[1], bv


def read(prefix):
    rows = []
    for f in sorted(os.listdir(C.RESULTS)):
        if f.startswith(prefix) and f.endswith('.jsonl'):
            rows += C.read_jsonl(f[:-6])
    return rows


def fill_picks():
    rows = [r for r in read('e7c_fill_tune_') if r.get('grid') == 'pre']
    out = {}
    for t, b, a in itertools.product(E.TASKS, E.BETAS, FILL_ARMS):
        rr = [r for r in rows if r['task'] == t and r['beta'] == b and r['arm'] == a]
        out[(t, b, a)] = pick(rr, E.LR_LORA, lambda lr: E.STEPS_LORA)
    return out


def pre_steps(lr):
    return list(E.STEPS_LORA)


def ext_steps(lr):
    return [s for s in EXT_STEPS if s <= EXT_MAX_STEPS.get(lr, max(EXT_STEPS))]


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    warnings.filterwarnings('ignore', message='Full backward hook is firing')
    mode = argv[1]
    if mode == 'info':
        for t in E.TASKS:
            D = C.TASKS[t](0)
            for b in E.BETAS:
                bud = E.budget_values(D, b)
                rk = fill_ranks(D, bud)
                cost = sum(r * (m + n) for r, (m, n) in zip(rk, E.layer_shapes(D)))
                print(t, b, 'budget', bud, 'uniform', E.uniform_ranks(D, bud), 'fill', rk, cost)
        return 0
    shard, nsh = int(argv[2]), int(argv[3])
    if mode == 'tune':
        rec = C.Recorder(f'e7c_fill_tune_s{shard}', CODE_PATHS)
        jobs = [(t, b, a) for b in E.BETAS for t in E.TASKS for a in FILL_ARMS]
        sh = E.shard_of(jobs, [1.0 + 0.3 * (a == 'lora-ginit-fill') for _, _, a in jobs], nsh)
        for j, (t, b, a) in enumerate(jobs):
            if sh[j] == shard:
                tune_one(rec, t, b, a, E.LR_LORA, pre_steps, 'pre')
    elif mode == 'final':
        rec = C.Recorder(f'e7c_fill_final_s{shard}', CODE_PATHS)
        pk = fill_picks()
        jobs = [(t, b, a) for b in E.BETAS for t in E.TASKS for a in FILL_ARMS]
        sh = E.shard_of(jobs, [pk[jb][1] for jb in jobs], nsh)
        for j, (t, b, a) in enumerate(jobs):
            if sh[j] == shard:
                lr, st, tv = pk[(t, b, a)]
                final_one(rec, t, b, a, lr, st, tv, E.FINAL, 'final')
    elif mode == 'fresh':
        rec = C.Recorder(f'e7c_fill_fresh_s{shard}', CODE_PATHS)
        pk = dict(E.picks('primary'))
        pk.update(fill_picks())
        jobs = [(t, 0.1, a) for t in E.TASKS for a in FRESH_ARMS]
        sh = E.shard_of(jobs, [pk[jb][1] for jb in jobs], nsh)
        for j, (t, b, a) in enumerate(jobs):
            if sh[j] == shard:
                lr, st, tv = pk[(t, b, a)]
                final_one(rec, t, b, a, lr, st, tv, FRESH, 'fresh')
    elif mode == 'ext':
        rec = C.Recorder(f'e7c_fill_ext_s{shard}', CODE_PATHS)
        jobs = [(t, EXT_BETA, a) for t in EXT_TASKS for a in EXT_ARMS]
        sh = E.shard_of(jobs, [1.0] * len(jobs), nsh)
        for j, (t, b, a) in enumerate(jobs):
            if sh[j] != shard:
                continue
            tune_one(rec, t, b, a, EXT_LRS, ext_steps, 'ext')
            rows = [r for r in read(f'e7c_fill_ext_s{shard}') if r['kind'] == 'tune' and r['task'] == t
                    and r['beta'] == b and r['arm'] == a]
            p_pre = pick(rows, E.LR_LORA, pre_steps)
            p_ext = pick(rows, EXT_LRS, ext_steps)
            same = p_pre[:2] == p_ext[:2]
            rec.write(kind='pick', task=t, beta=b, arm=a, pre=list(p_pre), ext=list(p_ext), ext_finals_run=not same)
            if not same:
                final_one(rec, t, b, a, p_ext[0], p_ext[1], p_ext[2], E.FINAL, 'final', extra={'grid': 'ext'})
    else:
        raise SystemExit(f'unknown mode {mode}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
