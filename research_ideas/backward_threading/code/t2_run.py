"""T2 runner (SPEC.md section T2): looped nets from scratch vs plain nets; frontier; capacity.

Usage (from code/): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python t2_run.py <phase> [options]
Phases (in order):
  check                          built-in checks (step sharing, matching of parameters / MACs, pairing)
  recipe   --arch A              base recipe pick (plain net, lr x steps grid, tuning seeds, val)
  stage1   --arch A --shard k/n  96 loop configurations x tuning seeds x 4 tasks at the base recipe
  stage2   --arch A --shard k/n  lr x steps grid for the picked loop and the plain controls
  final    --arch A --shard k/n  final seeds 0-9 (test read once per (arm, seed)); `--phase fresh
                                 --seeds 10-19 --tasks .. --arms ..` reruns on fresh seeds
  frontier --shard k/n           plain widths x depths and the picked mlp64 loop on widths 16/32/64
  cap-recipe, cap-stage1, cap-stage2, cap-final  --shard k/n   capacity on random labels (mlp32)
  xstage2, xfinal --arch A --tasks T [--seeds a-b]  r1 exploratory control plain-param+1 (not pre-registered)
Every run appends one JSONL row (results/t2_<phase>_<arch>_s<k>.jsonl) through tcommon.Recorder.
r1 (review round 1): sc-plain-flop is MAC-closest for i = 1 (t2_lib.depth_flop_closest); pick rows are
written once (write_pick); the check records the flop depth used; phases xstage2 / xfinal added.
"""
import argparse
import copy
import glob
import json
import os
import traceback

import numpy as np
import torch

import t2_lib as L2
import tcommon as TC
from tcommon import C

RES = TC.RESULTS
CAP_NS = [2000, 4000]
CAP_STEPS = 10000
CAP_ARCH = 'mlp32'
FRONT_WIDTHS = [16, 24, 32, 48, 64, 96, 128]
FRONT_DEPTHS = [1, 2, 3, 5, 8]
FRONT_LOOP_WIDTHS = [16, 32, 64]
FRONT_SEEDS = list(range(5))

_DATA = {}


def data(task, seed):
    key = (task, seed)
    if key not in _DATA:
        if len(_DATA) > 40:
            _DATA.clear()
        if task.startswith('randlabel'):
            _DATA[key] = TC.task_randlabel(seed, N=int(task.split('_N')[1]))
        else:
            _DATA[key] = C.TASKS[task](seed)
    return _DATA[key]


def read_rows(pattern):
    rows = []
    for p in sorted(glob.glob(os.path.join(RES, pattern))):
        with open(p) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    return rows


def recorder(name):
    return TC.Recorder(name, L2.code_paths([os.path.abspath(__file__)]))


def write_pick(**row):
    """Append a pick row to t2_picks.jsonl unless the same pick (ignoring code and time) is recorded.
    (r1: resumed phases no longer write duplicate pick rows.)"""
    strip = lambda r: json.dumps({k: v for k, v in r.items() if k not in ('code', 't')}, sort_keys=True)
    if strip(row) not in {strip(r) for r in read_rows('t2_picks.jsonl')}:
        recorder('t2_picks').write(**row)


def shard_of(s):
    k, n = (int(x) for x in s.split('/'))
    return k, n


# ----------------------------------------------------------------------------- recipes and picks

def e6_recipes():
    import e6c_kfac
    return {t: (lr, st) for t, (lr, st, _) in e6c_kfac.picked_recipes().items()}


def base_recipe(arch, task):
    """(lr, steps) of the base recipe. mlp64: E6a's picks (digits2 picked here); mlp32: picked here."""
    if arch == 'mlp64' and task != 'digits2':
        return e6_recipes()[task]
    rows = [r for r in read_rows(f't2_recipe_{arch}_s*.jsonl') if r['task'] == task and 'error' not in r]
    n_out = 10 if task == 'digits10' else 1
    if len(rows) < len(L2.LR_GRID) * len(L2.STEPS_GRID) * len(L2.TUNE_SEEDS):
        raise RuntimeError(f'recipe rows incomplete for {arch} {task}: {len(rows)}')
    return L2.pick_recipe(rows, n_out)[0]


def stage1_pick(arch, task):
    rows = [r for r in read_rows(f't2_stage1_{arch}_s*.jsonl') if r['task'] == task and 'error' not in r]
    n_out = 10 if task == 'digits10' else 1
    if len(rows) < 96 * 3:
        raise RuntimeError(f'stage-1 rows incomplete for {arch} {task}: {len(rows)}')
    k, _ = L2.pick_stage1(rows, n_out)
    return next(c for c in L2.loop_configs() if L2.cfg_key(c) == k)


def stage2_pick(arch, task, arm):
    rows = [r for r in read_rows(f't2_stage2_{arch}_s*.jsonl')
            if r['task'] == task and r['arm'] == arm and 'error' not in r]
    n_out = 10 if task == 'digits10' else 1
    if len(rows) < 18:
        raise RuntimeError(f'stage-2 rows incomplete for {arch} {task} {arm}: {len(rows)}')
    return L2.pick_recipe(rows, n_out)[0]


def cap_task(N):
    return f'randlabel_N{N}'


def cap_lr(N):
    rows = [r for r in read_rows('t2_cap-recipe_mlp32_s*.jsonl') if r['N'] == N and 'error' not in r]
    if len(rows) < 9:
        raise RuntimeError(f'cap-recipe incomplete N={N}')
    return L2.pick_recipe(rows, 1, metric='train')[0][0]


def cap_pick(N):
    rows = [r for r in read_rows('t2_cap-stage1_mlp32_s*.jsonl') if r['N'] == N and 'error' not in r]
    if len(rows) < 96 * 3:
        raise RuntimeError(f'cap-stage1 incomplete N={N}: {len(rows)}')
    rows = [dict(r, val=r['train']) for r in rows]     # select by final train accuracy
    k, _ = L2.pick_stage1(rows, 1)
    return next(c for c in L2.loop_configs() if L2.cfg_key(c) == k)


def cap_stage2_pick(N, arm):
    rows = [r for r in read_rows('t2_cap-stage2_mlp32_s*.jsonl')
            if r['N'] == N and r['arm'] == arm and 'error' not in r]
    if len(rows) < 9:
        raise RuntimeError(f'cap-stage2 incomplete N={N} {arm}')
    return L2.pick_recipe(rows, 1, metric='train')[0]


# ----------------------------------------------------------------------------- one run

def build(D, w, arm, cfg, seed, depth=None):
    if arm == 'loop':
        return L2.make_loop(D, w, cfg, seed)
    if depth is None:
        depth = L2.control_depth(D, w, cfg, arm)
    return L2.make_base(D, w, seed, depth=depth)


def run_one(rec, *, phase, arch, task, arm, cfg, seed, lr, steps, evals=(), read_test=False, w=None,
            depth=None, extra=None):
    """Train one model and write one row per evaluated step count."""
    w = L2.ARCH_W.get(arch, w) if w is None else w
    D = data(task, seed)
    base_fields = dict(phase=phase, arch=arch, task=task, arm=arm, width=w,
                       cfg=None if cfg is None else L2.cfg_key(cfg),
                       variant=None if cfg is None else cfg[0], i=None if cfg is None else cfg[1],
                       j=None if cfg is None else cfg[2], T=None if cfg is None else cfg[3],
                       seed=seed, lr=lr, batch=L2.BATCH, **(extra or {}))
    t0 = L2.now()
    try:
        m = build(D, w, arm, cfg, seed, depth=depth)
        params, macs = L2.cost(m)
        dep = None if arm == 'loop' else len(m.layers) - 1
        res, div_step = L2.train(m, D['Xtr'], D['ytr'], D['n_out'], seed, steps, lr, evals=evals,
                                 eval_fn=L2.eval_fn_for(D, read_test))
        dt = L2.now() - t0
        alpha = float(m.alpha.detach()) if (arm == 'loop' and cfg[0] == 'add') else None
        for st in sorted(res):
            r, div_by = res[st]
            rec.write(**base_fields, steps=st, depth=dep, params=params, macs=macs,
                      train_macs=3 * macs * L2.BATCH * st, val=r['val'], test=r['test'], train=r['train'],
                      finite=r['finite'], diverged=bool(div_by), diverged_step=div_step if div_by else None,
                      alpha=alpha, shared_run=(len(res) > 1), run_steps=steps, seconds=round(dt, 2))
    except Exception as e:  # recorded, never dropped
        rec.write(**base_fields, steps=steps, error=repr(e), tb=traceback.format_exc()[-2000:])
        print('ERROR', base_fields, repr(e), flush=True)


def done_keys(pattern, fields):
    return {tuple(r.get(f) for f in fields) for r in read_rows(pattern)}


# ----------------------------------------------------------------------------- phases

def phase_check():
    rec = recorder('t2_check')
    ok_all = True
    # (a) step sharing: model after 2000 steps of a 4000-step run == a 2000-step run (bit-exact)
    # (NaN == NaN here: a run that diverged early must diverge at the same step in both versions)
    for task, arm, cfg, lr in [('digits10', 'loop', ('mlp', 1, 5, 4), 0.03), ('digits10', 'loop', ('mlp', 1, 5, 4), 0.1),
                               ('planted', 'loop', ('add', 2, 5, 3), 0.03),
                               ('global', 'plain-flop', ('lin', 2, 4, 3), 0.1)]:
        D = data(task, 100)
        snaps = {}

        def ev(m):
            snaps[len(snaps)] = copy.deepcopy(m.state_dict())
            return L2.eval_fn_for(D, False)(m)
        m1 = build(D, 64, arm, cfg, 100)
        r1, d1 = L2.train(m1, D['Xtr'], D['ytr'], D['n_out'], 100, 4000, lr, evals=(2000,), eval_fn=ev)
        m2 = build(D, 64, arm, cfg, 100)
        r2, d2 = L2.train(m2, D['Xtr'], D['ytr'], D['n_out'], 100, 2000, lr, eval_fn=L2.eval_fn_for(D, False))
        same = all(torch.allclose(snaps[0][k], v, rtol=0, atol=0, equal_nan=True)
                   for k, v in m2.state_dict().items())
        same = same and r1[2000][0]['val'] == r2[2000][0]['val']
        same = same and (d1 is None or d1 > 2000) == (d2 is None) and (d2 is None or d1 == d2)
        ok_all &= same
        rec.write(check='step_sharing', task=task, arm=arm, cfg=L2.cfg_key(cfg), lr=lr, ok=bool(same),
                  val_shared=r1[2000][0]['val'], val_separate=r2[2000][0]['val'], diverged_step_shared=d1,
                  diverged_step_separate=d2)
        print('step sharing', task, arm, cfg, same, flush=True)
    # (b) pairing: the loop's base init equals the plain-same net for the same seed
    D = data('planted', 3)
    lp, pl = L2.make_loop(D, 64, ('lin', 2, 5, 3), 3), L2.make_base(D, 64, 3)
    same = all(torch.equal(a, b) for a, b in zip(lp.base.parameters(), pl.parameters()))
    ok_all &= same
    rec.write(check='pairing_init', ok=bool(same))
    print('pairing init', same, flush=True)
    # (c) THEORY.md section 5 cost table (20 inputs, 1 output, mlp64)
    D = data('planted', 0)
    want = {('mlp', 2, 5, 3): (26369, 66880), ('rep', 2, 5, 3): (18049, 50496)}
    for cfg, (p, mc) in want.items():
        got = L2.cost(L2.make_loop(D, 64, cfg, 0))
        ok = got == (p, mc)
        ok_all &= ok
        rec.write(check='theory_cost', cfg=L2.cfg_key(cfg), want=[p, mc], got=list(got), ok=bool(ok))
        print('theory cost', cfg, got, ok, flush=True)
    got = L2.cost(L2.make_base(D, 64, 0, depth=L2.depth_flop(('rep', 2, 5, 3))))
    ok = got == (51329, 50496)
    ok_all &= ok
    rec.write(check='theory_cost', cfg='plain-flop rep_25_T3', want=[51329, 50496], got=list(got), ok=bool(ok))
    print('theory cost flop', got, ok, flush=True)
    # (c2) r1: sc-plain-flop for i = 1 is the MAC-closest depth (SPEC); the two picks the review cited
    for arch, task, cfg, want in [('mlp64', 'planted', ('mlp', 1, 2, 4), (13, 50496, 49984)),
                                  ('mlp32', 'digits10', ('lin', 1, 3, 2), (11, 12608, 12608))]:
        D, w = data(task, 0), L2.ARCH_W[arch]
        dep = L2.control_depth(D, w, cfg, 'plain-flop')
        got = (dep, L2.cost(L2.make_base(D, w, 0, depth=dep))[1], L2.cost(L2.make_loop(D, w, cfg, 0))[1])
        ok = got == want
        ok_all &= ok
        rec.write(check='flop_closest', arch=arch, task=task, cfg=L2.cfg_key(cfg), want=list(want), got=list(got),
                  depth_formula=L2.depth_flop(cfg), ok=bool(ok))
        print('flop closest', arch, task, cfg, got, ok, flush=True)
    # (d) matching of parameters and MACs for every configuration, arch and input size
    for arch in ('mlp64', 'mlp32'):
        w = L2.ARCH_W[arch]
        for task in ('planted', 'digits2', 'digits10'):
            D = data(task, 0)
            for cfg in L2.loop_configs():
                lp = L2.cost(L2.make_loop(D, w, cfg, 0))
                row = dict(check='matching', arch=arch, task=task, d_in=D['d_in'], n_out=D['n_out'],
                           cfg=L2.cfg_key(cfg), loop_params=lp[0], loop_macs=lp[1],
                           path_params=L2.path_params(D, w, cfg), n_extra=L2.n_extra_param(D, w, cfg),
                           depth_flop=L2.depth_flop(cfg))
                for arm in ('plain-same', 'plain-param', 'plain-flop'):
                    pc = L2.cost(L2.make_base(D, w, 0, depth=L2.control_depth(D, w, cfg, arm)))
                    row[f'{arm}_params'], row[f'{arm}_macs'] = pc
                row['param_ratio'] = row['plain-param_params'] / lp[0]
                row['param_within_5pct'] = bool(abs(row['param_ratio'] - 1) <= 0.05)
                row['flop_mac_ratio'] = row['plain-flop_macs'] / lp[1]
                # r1: the depth actually used (MAC-closest for i = 1) and the formula depth's ratio
                row['depth_flop_used'] = L2.control_depth(D, w, cfg, 'plain-flop')
                row['flop_mac_ratio_formula'] = L2.cost(L2.make_base(D, w, 0, depth=L2.depth_flop(cfg)))[1] / lp[1]
                if cfg[1] >= 2:   # the formula must be exactly MAC-matched for i >= 2
                    ok_i2 = row['plain-flop_macs'] == lp[1] and row['depth_flop_used'] == row['depth_flop']
                    ok_all &= ok_i2
                    row['flop_exact_i_ge_2'] = bool(ok_i2)
                rec.write(**row)
    print('CHECKS', 'PASS' if ok_all else 'FAIL', flush=True)
    return 0 if ok_all else 1


def phase_recipe(arch, shard):
    rec = recorder(f't2_recipe_{arch}_s{shard[0]}')
    tasks = ['digits2'] if arch == 'mlp64' else L2.TASKS
    have = done_keys(f't2_recipe_{arch}_s*.jsonl', ('task', 'lr', 'seed', 'steps'))
    jobs = [(t, lr, s) for t in tasks for lr in L2.LR_GRID for s in L2.TUNE_SEEDS]
    for n, (t, lr, s) in enumerate(jobs):
        if n % shard[1] != shard[0] or all((t, lr, s, st) in have for st in L2.STEPS_GRID):
            continue
        run_one(rec, phase='recipe', arch=arch, task=t, arm='plain-same', cfg=None, seed=s, lr=lr,
                steps=max(L2.STEPS_GRID), evals=L2.STEPS_GRID, depth=L2.L)
        print('recipe', arch, t, lr, s, flush=True)
    return 0


def phase_stage1(arch, shard):
    rec = recorder(f't2_stage1_{arch}_s{shard[0]}')
    have = done_keys(f't2_stage1_{arch}_s*.jsonl', ('task', 'cfg', 'seed'))
    recipes = {t: base_recipe(arch, t) for t in L2.TASKS}
    print('base recipes', arch, recipes, flush=True)
    jobs = [(t, c, s) for t in L2.TASKS for c in L2.loop_configs() for s in L2.TUNE_SEEDS]
    n_done = 0
    for n, (t, c, s) in enumerate(jobs):
        if n % shard[1] != shard[0] or (t, L2.cfg_key(c), s) in have:
            continue
        lr, steps = recipes[t]
        run_one(rec, phase='stage1', arch=arch, task=t, arm='loop', cfg=c, seed=s, lr=lr, steps=steps)
        n_done += 1
        if n_done % 25 == 0:
            print('stage1', arch, n, '/', len(jobs), t, L2.cfg_key(c), s, flush=True)
    return 0


STAGE2_ARMS = ['loop', 'plain-same', 'plain-param', 'plain-flop']


def phase_stage2(arch, shard):
    rec = recorder(f't2_stage2_{arch}_s{shard[0]}')
    picks = {t: stage1_pick(arch, t) for t in L2.TASKS}
    if shard[0] == 0:
        for t, c in picks.items():
            write_pick(kind='stage1_pick', arch=arch, task=t, cfg=L2.cfg_key(c))
    print('stage-1 picks', arch, {t: L2.cfg_key(c) for t, c in picks.items()}, flush=True)
    have = done_keys(f't2_stage2_{arch}_s*.jsonl', ('task', 'arm', 'lr', 'seed', 'steps'))
    jobs = [(t, a, lr, s) for t in L2.TASKS for a in STAGE2_ARMS for lr in L2.LR_GRID for s in L2.TUNE_SEEDS]
    for n, (t, a, lr, s) in enumerate(jobs):
        if n % shard[1] != shard[0] or all((t, a, lr, s, st) in have for st in L2.STEPS_GRID):
            continue
        run_one(rec, phase='stage2', arch=arch, task=t, arm=a, cfg=picks[t], seed=s, lr=lr,
                steps=max(L2.STEPS_GRID), evals=L2.STEPS_GRID)
        print('stage2', arch, t, a, lr, s, flush=True)
    return 0


FINAL_ARMS = ['loop', 'plain-same', 'plain-param', 'plain-flop', 'plain-train']


def final_jobs(arch, tasks, arms, seeds):
    picks = {t: stage1_pick(arch, t) for t in tasks}
    jobs = []
    for t in tasks:
        D = data(t, 0)
        w = L2.ARCH_W[arch]
        rp = {a: stage2_pick(arch, t, a) for a in STAGE2_ARMS}
        lp_lr, lp_steps = rp['loop']
        loop_macs = L2.cost(L2.make_loop(D, w, picks[t], 0))[1]
        pp_macs = L2.cost(L2.make_base(D, w, 0, depth=L2.control_depth(D, w, picks[t], 'plain-param')))[1]
        rp['plain-train'] = (lp_lr, int(round(lp_steps * loop_macs / pp_macs)))
        for a in arms:
            for s in seeds:
                jobs.append((t, a, s, picks[t], rp[a]))
    return jobs


def phase_final(arch, shard, phase='final', seeds=None, tasks=None, arms=None):
    seeds = L2.FINAL_SEEDS if seeds is None else seeds
    tasks = L2.TASKS if tasks is None else tasks
    arms = FINAL_ARMS if arms is None else arms
    rec = recorder(f't2_{phase}_{arch}_s{shard[0]}')
    jobs = final_jobs(arch, tasks, arms, seeds)
    if shard[0] == 0:
        seen = set()
        for t, a, s, c, (lr, st) in jobs:
            if (t, a) not in seen:
                seen.add((t, a))
                write_pick(kind=f'{phase}_recipe', arch=arch, task=t, arm=a, cfg=L2.cfg_key(c), lr=lr, steps=st)
    have = done_keys(f't2_{phase}_{arch}_s*.jsonl', ('task', 'arm', 'seed'))
    # longest jobs first so the two shards finish together
    order = sorted(range(len(jobs)), key=lambda n: -jobs[n][4][1])
    for k, n in enumerate(order):
        t, a, s, c, (lr, st) = jobs[n]
        if k % shard[1] != shard[0] or (t, a, s) in have:
            continue
        run_one(rec, phase=phase, arch=arch, task=t, arm=a, cfg=c, seed=s, lr=lr, steps=st, read_test=True)
        print(phase, arch, t, a, s, lr, st, flush=True)
    return 0


def phase_frontier(shard):
    rec = recorder(f't2_frontier_mlp64_s{shard[0]}')
    recipes = {t: base_recipe('mlp64', t) for t in L2.TASKS}
    picks = {t: stage1_pick('mlp64', t) for t in L2.TASKS}
    have = done_keys('t2_frontier_mlp64_s*.jsonl', ('task', 'arm', 'width', 'depth', 'seed'))
    jobs = [(t, 'plain', wd, dp, s) for t in L2.TASKS for wd in FRONT_WIDTHS for dp in FRONT_DEPTHS
            for s in FRONT_SEEDS]
    jobs += [(t, 'loop', wd, None, s) for t in L2.TASKS for wd in FRONT_LOOP_WIDTHS for s in FRONT_SEEDS]
    for n, (t, a, wd, dp, s) in enumerate(jobs):
        if n % shard[1] != shard[0] or (t, a, wd, dp, s) in have:
            continue
        lr, steps = recipes[t]
        if a == 'plain':
            run_one(rec, phase='frontier', arch=f'mlp{wd}x{dp}', task=t, arm='plain', cfg=None, seed=s, lr=lr,
                    steps=steps, read_test=True, w=wd, depth=dp)
        else:
            run_one(rec, phase='frontier', arch=f'mlp{wd}x5', task=t, arm='loop', cfg=picks[t], seed=s, lr=lr,
                    steps=steps, read_test=True, w=wd)
        if n % 20 == shard[0]:
            print('frontier', n, '/', len(jobs), flush=True)
    return 0


def phase_cap(sub, shard):
    w = L2.ARCH_W[CAP_ARCH]
    rec = recorder(f't2_{sub}_{CAP_ARCH}_s{shard[0]}')
    pat = f't2_{sub}_{CAP_ARCH}_s*.jsonl'
    if sub == 'cap-recipe':
        have = done_keys(pat, ('N', 'lr', 'seed'))
        jobs = [(N, 'plain-same', None, lr, s) for N in CAP_NS for lr in L2.LR_GRID for s in L2.TUNE_SEEDS]
    elif sub == 'cap-stage1':
        have = done_keys(pat, ('N', 'cfg', 'seed'))
        lrs = {N: cap_lr(N) for N in CAP_NS}
        print('capacity stage-1 lr', lrs, flush=True)
        jobs = [(N, 'loop', c, lrs[N], s) for N in CAP_NS for c in L2.loop_configs() for s in L2.TUNE_SEEDS]
    elif sub == 'cap-stage2':
        have = done_keys(pat, ('N', 'arm', 'lr', 'seed'))
        picks = {N: cap_pick(N) for N in CAP_NS}
        print('capacity picks', {N: L2.cfg_key(c) for N, c in picks.items()}, flush=True)
        if shard[0] == 0:
            for N, c in picks.items():
                write_pick(kind='cap_stage1_pick', arch=CAP_ARCH, N=N, cfg=L2.cfg_key(c))
        jobs = [(N, a, picks[N], lr, s) for N in CAP_NS for a in ('loop', 'plain-param', 'plain-flop')
                for lr in L2.LR_GRID for s in L2.TUNE_SEEDS]
    elif sub == 'cap-final':
        have = done_keys(pat, ('N', 'arm', 'seed'))
        picks = {N: cap_pick(N) for N in CAP_NS}
        jobs = []
        for N in CAP_NS:
            for a in ('loop', 'plain-param', 'plain-flop'):
                lr = cap_stage2_pick(N, a)[0]
                if shard[0] == 0:
                    write_pick(kind='cap_final_recipe', arch=CAP_ARCH, N=N, arm=a,
                               cfg=L2.cfg_key(picks[N]), lr=lr, steps=CAP_STEPS)
                jobs += [(N, a, picks[N], lr, s) for s in L2.FINAL_SEEDS]
    else:
        raise ValueError(sub)
    for n, (N, a, c, lr, s) in enumerate(jobs):
        if n % shard[1] != shard[0]:
            continue
        key = {'cap-recipe': (N, lr, s), 'cap-stage1': (N, L2.cfg_key(c) if c else None, s),
               'cap-stage2': (N, a, lr, s), 'cap-final': (N, a, s)}[sub]
        if key in have:
            continue
        run_one(rec, phase=sub, arch=CAP_ARCH, task=cap_task(N), arm=a, cfg=c, seed=s, lr=lr, steps=CAP_STEPS,
                read_test=(sub == 'cap-final'), depth=L2.L if c is None else None, extra=dict(N=N))
        if n % 10 == shard[0] or sub != 'cap-stage1':
            print(sub, n, '/', len(jobs), N, a, None if c is None else L2.cfg_key(c), lr, s, flush=True)
    return 0


# ----------------------------------------------------------------------------- r1 exploratory (not pre-registered)
# Suggested by review round 1 (its E2): is the HT5 planted gain only the 5.5% parameter shortfall of
# sc-plain-param? Control `plain-param+1`: sc-plain-param with one more width-w hidden layer (more
# parameters than the loop), the same stage-2 grid and pick rule, then seeds 0-19.
X_ARM = 'plain-param+1'


def x_depth(arch, task, cfg):
    return L2.control_depth(data(task, 0), L2.ARCH_W[arch], cfg, 'plain-param') + 1


def phase_xstage2(arch, shard, tasks):
    rec = recorder(f't2_xstage2_{arch}_s{shard[0]}')
    picks = {t: stage1_pick(arch, t) for t in tasks}
    have = done_keys(f't2_xstage2_{arch}_s*.jsonl', ('task', 'arm', 'lr', 'seed', 'steps'))
    jobs = [(t, lr, s) for t in tasks for lr in L2.LR_GRID for s in L2.TUNE_SEEDS]
    for n, (t, lr, s) in enumerate(jobs):
        if n % shard[1] != shard[0] or all((t, X_ARM, lr, s, st) in have for st in L2.STEPS_GRID):
            continue
        run_one(rec, phase='xstage2', arch=arch, task=t, arm=X_ARM, cfg=picks[t], seed=s, lr=lr,
                steps=max(L2.STEPS_GRID), evals=L2.STEPS_GRID, depth=x_depth(arch, t, picks[t]))
        print('xstage2', arch, t, lr, s, flush=True)
    return 0


def phase_xfinal(arch, shard, tasks, seeds):
    rec = recorder(f't2_xfinal_{arch}_s{shard[0]}')
    picks = {t: stage1_pick(arch, t) for t in tasks}
    jobs = []
    for t in tasks:
        rows = [r for r in read_rows(f't2_xstage2_{arch}_s*.jsonl') if r['task'] == t and 'error' not in r]
        if len(rows) < 18:
            raise RuntimeError(f'xstage2 rows incomplete for {arch} {t}: {len(rows)}')
        lr, st = L2.pick_recipe(rows, 10 if t == 'digits10' else 1)[0]
        if shard[0] == 0:
            write_pick(kind='xfinal_recipe', arch=arch, task=t, arm=X_ARM, cfg=L2.cfg_key(picks[t]), lr=lr, steps=st)
        jobs += [(t, s, lr, st) for s in seeds]
    have = done_keys(f't2_xfinal_{arch}_s*.jsonl', ('task', 'arm', 'seed'))
    for n, (t, s, lr, st) in enumerate(jobs):
        if n % shard[1] != shard[0] or (t, X_ARM, s) in have:
            continue
        run_one(rec, phase='xfinal', arch=arch, task=t, arm=X_ARM, cfg=picks[t], seed=s, lr=lr, steps=st,
                read_test=True, depth=x_depth(arch, t, picks[t]))
        print('xfinal', arch, t, s, lr, st, flush=True)
    return 0


def parse_seeds(s):
    a, b = (int(x) for x in s.split('-'))
    return list(range(a, b + 1))


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    ap = argparse.ArgumentParser()
    ap.add_argument('phase')
    ap.add_argument('--arch', default='mlp64')
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--seeds', default=None)
    ap.add_argument('--tasks', default=None)
    ap.add_argument('--arms', default=None)
    ap.add_argument('--final-phase', default='final')
    a = ap.parse_args(list(argv[1:]))
    sh = shard_of(a.shard)
    if a.phase == 'check':
        return phase_check()
    if a.phase == 'recipe':
        return phase_recipe(a.arch, sh)
    if a.phase == 'stage1':
        return phase_stage1(a.arch, sh)
    if a.phase == 'stage2':
        return phase_stage2(a.arch, sh)
    if a.phase == 'final':
        return phase_final(a.arch, sh, phase=a.final_phase,
                           seeds=None if a.seeds is None else parse_seeds(a.seeds),
                           tasks=None if a.tasks is None else a.tasks.split(','),
                           arms=None if a.arms is None else a.arms.split(','))
    if a.phase == 'frontier':
        return phase_frontier(sh)
    if a.phase == 'xstage2':
        return phase_xstage2(a.arch, sh, a.tasks.split(','))
    if a.phase == 'xfinal':
        return phase_xfinal(a.arch, sh, a.tasks.split(','), parse_seeds(a.seeds))
    if a.phase.startswith('cap-'):
        return phase_cap(a.phase, sh)
    raise SystemExit(f'unknown phase {a.phase}')


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
