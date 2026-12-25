"""T2 helpers (SPEC.md section T2): looped nets trained from scratch vs plain nets.

Library module (no entry point). Used by t2_run.py and t2_analyze.py.

Symbols
- w: hidden width of the base (64 for mlp64, 32 for mlp32); 5 hidden layers.
- cfg = (variant, i, j, T): thread from hidden layer j back into hidden layer i, T passes.
- p: number of layers on the backward path (0 rep/add, 1 lin, 2 mlp).
- MACs: multiply-accumulates per example of the linear maps (tcommon.Looped.macs, tcommon.plain_macs).
- training MACs = 3 x MACs x batch x steps (SPEC section 0).

Versions: v1 (code 023fa22e) had the float32 tie defect in the pick functions; v2 (b0173401) fixed it;
r1 (review round 1) makes sc-plain-flop MAC-closest for i = 1 (depth_flop_closest). The old files are
kept in code/superseded_t2_r0/. Training and evaluation code is unchanged across all versions.
"""
import math
import os
import time

import numpy as np
import torch

import tcommon as TC
from tcommon import C

HERE = os.path.dirname(os.path.abspath(__file__))
BATCH = 64
TUNE_SEEDS = [100, 101, 102]
FINAL_SEEDS = list(range(10))
FRESH_SEEDS = list(range(10, 20))
TASKS = ['planted', 'global', 'digits2', 'digits10']
LR_GRID = [0.01, 0.03, 0.1]
STEPS_GRID = [2000, 4000]
T_GRID = [2, 3, 4]
VARIANTS = ['rep', 'add', 'lin', 'mlp']
P_PATH = {'rep': 0, 'add': 0, 'lin': 1, 'mlp': 2}
ARCH_W = {'mlp64': 64, 'mlp32': 32}
L = 5


def code_paths(extra=()):
    return [os.path.join(HERE, 't2_lib.py'), TC.__file__, C.__file__] + list(extra)


def pairs(variant):
    lo = 2 if variant in ('rep', 'add') else 1
    return [(i, j) for i in range(lo, L + 1) for j in range(i + 1, L + 1)]


def loop_configs():
    """The 96 configurations of SPEC T2 item 1, in a fixed order."""
    return [(v, i, j, T) for v in VARIANTS for (i, j) in pairs(v) for T in T_GRID]


def cfg_key(cfg):
    v, i, j, T = cfg
    return f'{v}_{i}{j}_T{T}'


def chance(n_out):
    return 0.5 if n_out == 1 else 1.0 / n_out


# ----------------------------------------------------------------------------- models

def make_base(D, w, seed, depth=L):
    return C.MLP(D['d_in'], [w] * depth, D['n_out'], seed=seed)


def make_loop(D, w, cfg, seed):
    """Fresh base (init seed `seed`) wrapped in a loop; add: alpha0 = 1; lin, mlp: zero path."""
    v, i, j, T = cfg
    base = make_base(D, w, seed)
    kw = dict(path_init='zero', seed=seed)
    if v == 'add':
        kw['alpha0'] = 1.0
    return TC.Looped(base, i, j, T, v, **kw)


def path_params(D, w, cfg):
    m = make_loop(D, w, cfg, 0)
    return sum(p.numel() for p in m.path_parameters())


def n_extra_param(D, w, cfg):
    """sc-plain-param: round(path parameters / (w^2 + w)) extra hidden layers of width w."""
    return int(round(path_params(D, w, cfg) / (w * w + w)))


def depth_flop(cfg):
    """The SPEC formula 5 + (T - 1)(j - i + 1 + p) hidden layers (MAC-matched when i >= 2)."""
    v, i, j, T = cfg
    return L + (T - 1) * (j - i + 1 + P_PATH[v])


def depth_flop_closest(D, w, cfg):
    """sc-plain-flop depth as the SPEC defines it: the formula depth for i >= 2 (MAC-matched there);
    for i = 1 "the closest depth": the number of width-w hidden layers whose plain MACs per example are
    closest to the loop's MACs (ties: fewer MACs, the SPEC's cheaper-configuration rule).

    Repair after review round 1 (RESULT_T2.md): v0 used the formula depth for i = 1 too, which is not
    MAC-closest when d_in != w (mlp64 planted mlp_12_T4: 17 layers, MAC ratio 1.338; closest 13, 1.010).
    Plain MACs grow by w^2 per extra layer, so searching depths 1 .. 2 x formula + 10 covers the optimum.
    """
    v, i, j, T = cfg
    if i >= 2:
        return depth_flop(cfg)
    target = make_loop(D, w, cfg, 0).macs()
    best = None
    for k in range(1, 2 * depth_flop(cfg) + 11):
        m = TC.plain_macs(make_base(D, w, 0, depth=k))
        key = (abs(m - target), m)
        if best is None or key < best[0]:
            best = (key, k)
    return best[1]


def control_depth(D, w, cfg, arm):
    if arm == 'plain-same':
        return L
    if arm in ('plain-param', 'plain-train'):
        return L + n_extra_param(D, w, cfg)
    if arm == 'plain-flop':
        return depth_flop_closest(D, w, cfg)
    raise ValueError(arm)


def cost(model):
    """(parameters, MACs per example) of a Looped or plain model."""
    macs = model.macs() if isinstance(model, TC.Looped) else TC.plain_macs(model)
    return C.n_params(model), int(macs)


# ----------------------------------------------------------------------------- training

def train(model, X, y, n_out, seed, steps, lr, evals=(), eval_fn=None, momentum=0.9):
    """SGD(momentum 0.9), batch 64, stream C.Batches(len(X), 64, seed).

    Same arithmetic as common.sgd_steps (one optimizer over all parameters). In addition the loss is
    checked every step: on the first non-finite loss the step is still applied (as sgd_steps would),
    the run is marked diverged and stopped. `evals` = step counts (<= steps) after which eval_fn(model)
    is called; results are returned as {step: (eval result, diverged_by_then)}. Because the lr is
    constant and the batch stream is seeded, the model after s steps of a longer run is the same as
    the model of an s-step run (checked in t2_run.py `check`).
    """
    batches = C.Batches(len(X), BATCH, seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    model.train()
    out, div_step = {}, None
    evals = sorted(set(int(e) for e in evals) | {int(steps)})
    for s in range(steps):
        b = next(batches)
        opt.zero_grad(set_to_none=True)
        loss = C.loss_fn(model(X[b]), y[b], n_out)
        loss.backward()
        opt.step()
        if not math.isfinite(loss.item()):
            div_step = s + 1
            break
        if (s + 1) in evals and eval_fn is not None:
            out[s + 1] = (eval_fn(model), False)
    if div_step is not None and eval_fn is not None:
        res = eval_fn(model)
        for e in evals:
            if e not in out:
                out[e] = (res, True)
    return out, div_step


@torch.no_grad()
def acc(model, X, y, n_out):
    """Accuracy; (accuracy, finite). Non-finite predictions are scored with chance (SPEC section 0)."""
    model.eval()
    o = model(X)
    model.train()
    if not bool(torch.isfinite(o).all()):
        return chance(n_out), False
    pred = (o > 0).long() if n_out == 1 else o.argmax(-1)
    return float((pred == y).float().mean()), True


def eval_fn_for(D, read_test):
    def f(model):
        va, fin_va = acc(model, D['Xva'], D['yva'], D['n_out'])
        tr, fin_tr = acc(model, D['Xtr'], D['ytr'], D['n_out'])
        te = None
        if read_test:
            te, _ = acc(model, D['Xte'], D['yte'], D['n_out'])
        return dict(val=va, train=tr, test=te, finite=bool(fin_va and fin_tr))
    return f


# ----------------------------------------------------------------------------- selection

def _mean(xs):
    return float(np.mean(xs)) if xs else float('nan')


# Two means count as tied when they differ by less than TIE_TOL. Accuracies are counts / n stored as
# float32, so equal counts can differ by ~1e-8 after averaging; the smallest real difference of a mean
# over 3 tuning seeds is 1 / (3 n) >= 8e-5 here (n <= 4000). (v1 used round(., 9), which let float32
# noise break exact ties: superseded, see RESULT_T2.md.)
TIE_TOL = 1e-6


def _best(keys, score, cost):
    m = max(score(k) for k in keys)
    return min([k for k in keys if score(k) >= m - TIE_TOL], key=cost)


def pick_stage1(rows, n_out):
    """rows: stage-1 rows of one (arch, task). Mean val over tuning seeds (a missing or failed seed
    counts as chance); ties (within TIE_TOL) go to fewer MACs, then the fixed config order.
    Returns (cfg_key, table) with table[cfg_key] = dict(mean_val, macs, n)."""
    order = {cfg_key(c): k for k, c in enumerate(loop_configs())}
    by = {}
    for r in rows:
        by.setdefault(r['cfg'], {})[r['seed']] = r
    table = {}
    for k in order:
        rs = by.get(k, {})
        vals = [rs[s]['val'] if (s in rs and rs[s].get('val') is not None) else chance(n_out)
                for s in TUNE_SEEDS]
        macs = next((r['macs'] for r in rs.values() if r.get('macs')), None)
        table[k] = dict(mean_val=_mean(vals), macs=macs, n=sum(1 for s in TUNE_SEEDS if s in rs
                                                               and rs[s].get('val') is not None))
    best = _best(list(table), lambda k: table[k]['mean_val'], lambda k: (table[k]['macs'] or 0, order[k]))
    return best, table


def pick_recipe(rows, n_out, metric='val'):
    """rows: tuning rows of one arm over the (lr, steps) grid. Mean `metric` over tuning seeds;
    ties (within TIE_TOL) go to fewer steps (cheaper), then the lower lr. Returns ((lr, steps), table)."""
    by = {}
    for r in rows:
        by.setdefault((r['lr'], r['steps']), {})[r['seed']] = r
    table = {}
    for key, rs in by.items():
        vals = [rs[s][metric] if (s in rs and rs[s].get(metric) is not None) else chance(n_out)
                for s in TUNE_SEEDS]
        table[key] = _mean(vals)
    best = _best(list(table), lambda k: table[k], lambda k: (k[1], k[0]))
    return best, table


def now():
    return time.time()
