"""Reviewer reruns for T2 (round 1): a faithful reimplementation of one T2 training run, applied to a
stratified sample of the builder's rows, plus a few labelled extra runs.

Independent of t2_lib / t2_run: models are built from the frozen shared code (common.MLP, tcommon.Looped),
training is this file's own loop (SGD momentum 0.9, batch 64, stream common.Batches(n, 64, seed), constant lr;
stop at the first non-finite minibatch loss after applying that step), evaluation is this file's own
accuracy (non-finite predictions -> chance).

Usage (from this folder):
  OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python rerun.py <set> --shard k/n
Sets:
  repro   rerun builder rows (all mlp64 final + fresh, all capacity final, mlp32 seeds 0-1 / 10-11 and the
          failed mlp32 global plain-flop seeds, and tuning / frontier rows); writes rerun_repro_s<k>.jsonl with
          the original values and a bit-exact match flag per metric.
  extra   labelled extra runs (not pre-registered): E1 MAC-closest FLOP control for i = 1 picks; E2 a plain
          net with MORE parameters than the planted loop (7 x 64); E3 off-grid recipes (grid edge);
          E4 capacity at lr 0.003. Writes rerun_extra_s<k>.jsonl.
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, 'results')
sys.path.insert(0, os.path.join(ROOT, 'code'))
import tcommon as TC  # noqa: E402  (frozen)
from tcommon import C  # noqa: E402  (frozen common.py)

TUNE = [100, 101, 102]


def load(pattern):
    out = []
    for p in sorted(glob.glob(os.path.join(RES, pattern))):
        with open(p) as f:
            out += [json.loads(l) for l in f if l.strip()]
    return out


_D = {}


def data(task, seed, N=None):
    k = (task, seed, N)
    if k not in _D:
        if len(_D) > 30:
            _D.clear()
        _D[k] = TC.task_randlabel(seed, N=N) if N else C.TASKS[task](seed)
    return _D[k]


def parse_cfg(key):
    v, ij, t = key.split('_')
    return v, int(ij[0]), int(ij[1]), int(t[1:])


def build(D, arm, width, depth, cfg, seed):
    if arm == 'loop':
        v, i, j, T = parse_cfg(cfg)
        base = C.MLP(D['d_in'], [width] * 5, D['n_out'], seed=seed)
        return TC.Looped(base, i, j, T, v, path_init='zero', alpha0=(1.0 if v == 'add' else None), seed=seed)
    return C.MLP(D['d_in'], [width] * depth, D['n_out'], seed=seed)


@torch.no_grad()
def accuracy(model, X, y, n_out):
    model.eval()
    o = model(X)
    model.train()
    if not bool(torch.isfinite(o).all()):
        return (0.5 if n_out == 1 else 0.1), False
    pred = (o > 0).long() if n_out == 1 else o.argmax(-1)
    return float((pred == y).float().mean()), True


def run(D, model, seed, lr, steps, evals, read_test):
    """Own training loop. Returns ({step: metrics}, diverged_step)."""
    X, y, n_out = D['Xtr'], D['ytr'], D['n_out']
    batches = C.Batches(len(X), 64, seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    model.train()
    evals = sorted(set(evals) | {steps})
    out, div = {}, None

    def ev():
        va, f1 = accuracy(model, D['Xva'], D['yva'], n_out)
        tr, f2 = accuracy(model, X, y, n_out)
        te = accuracy(model, D['Xte'], D['yte'], n_out)[0] if read_test else None
        return dict(val=va, train=tr, test=te, finite=f1 and f2)
    for s in range(steps):
        b = next(batches)
        opt.zero_grad(set_to_none=True)
        loss = C.loss_fn(model(X[b]), y[b], n_out)
        loss.backward()
        opt.step()
        if not math.isfinite(loss.item()):
            div = s + 1
            break
        if s + 1 in evals:
            out[s + 1] = dict(ev(), diverged=False)
    if div is not None:
        m = ev()
        for e in evals:
            out.setdefault(e, dict(m, diverged=True))
    return out, div


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def macs(m):
    return int(m.macs()) if isinstance(m, TC.Looped) else int(TC.plain_macs(m))


# ----------------------------------------------------------------------------- job lists

def run_key(r):
    return (r['phase'], r['arch'], r['task'], r['arm'], r.get('cfg'), r.get('depth'), r['width'], r['seed'], r['lr'],
            r.get('run_steps', r['steps']), r.get('N'))


def repro_rows():
    sel = []
    sel += load('t2_final_mlp64_s*.jsonl')
    sel += load('t2_fresh_mlp64_s*.jsonl')
    sel += load('t2_cap-final_mlp32_s*.jsonl')
    f32 = load('t2_final_mlp32_s*.jsonl')
    sel += [r for r in f32 if r['seed'] in (0, 1) or (r['task'] == 'global' and r['arm'] == 'plain-flop'
                                                     and r['seed'] in (3, 5, 9))]
    sel += [r for r in load('t2_fresh_mlp32_s*.jsonl') if r['seed'] in (10, 11) or
            (r['task'] == 'global' and r['arm'] == 'plain-flop' and r['seed'] in (15, 19))]
    s1 = load('t2_stage1_mlp64_s*.jsonl')
    picks = {'planted': 'mlp_12_T4', 'global': 'rep_35_T2', 'digits2': 'rep_25_T2', 'digits10': 'lin_13_T2'}
    sel += [r for r in s1 if r['cfg'] == picks[r['task']]]                      # 12 rows: the picks
    for t in picks:                                                              # one diverged row per task
        d = [r for r in s1 if r['task'] == t and r['diverged']]
        sel += d[:1]
    sel += [r for r in s1 if r['seed'] == 100 and r['cfg'] in ('mlp_15_T3', 'add_25_T4') and r['task'] == 'planted']
    s1_32 = load('t2_stage1_mlp32_s*.jsonl')
    sel += [r for r in s1_32 if r['task'] == 'digits2' and r['cfg'] in ('rep_25_T2', 'mlp_15_T4')]   # the tie
    s2 = load('t2_stage2_mlp64_s*.jsonl')
    sel += [r for r in s2 if r['task'] == 'planted' and r['seed'] == 100 and r['lr'] == 0.03]
    sel += [r for r in s2 if r['task'] == 'global' and r['arm'] == 'loop' and r['lr'] == 0.1]
    sel += [r for r in s2 if r['task'] == 'digits10' and r['arm'] == 'plain-param' and r['lr'] == 0.03]
    sel += [r for r in load('t2_recipe_mlp64_s*.jsonl') if r['seed'] == 100 and r['lr'] in (0.03, 0.1)]
    sel += [r for r in load('t2_recipe_mlp32_s*.jsonl') if r['seed'] == 101 and r['lr'] == 0.03
            and r['task'] == 'digits10']
    sel += [r for r in load('t2_cap-recipe_mlp32_s*.jsonl') if r['N'] == 4000 and r['lr'] == 0.01]
    sel += [r for r in load('t2_cap-stage1_mlp32_s*.jsonl') if (r['N'] == 4000 and r['cfg'] == 'add_34_T4')
            or (r['N'] == 2000 and r['cfg'] == 'rep_23_T2' and r['seed'] == 100)]
    sel += [r for r in load('t2_cap-stage2_mlp32_s*.jsonl') if r['N'] == 4000 and r['arm'] == 'plain-flop'
            and r['seed'] == 100]
    fr = load('t2_frontier_mlp64_s*.jsonl')
    sel += [r for r in fr if r['task'] == 'planted' and r['arm'] == 'loop' and r['width'] in (16, 32)
            and r['seed'] in (0, 1)]
    sel += [r for r in fr if r['task'] == 'planted' and r['arm'] == 'plain' and r['width'] == 16 and r['depth'] == 3]
    sel += [r for r in fr if r['task'] == 'digits10' and r['arm'] == 'loop' and r['width'] == 16 and r['seed'] == 4]
    sel += [r for r in fr if r['task'] == 'digits2' and r['arm'] == 'plain' and r['width'] == 128 and r['depth'] == 2
            and r['seed'] in (0, 1)]
    jobs = {}
    for r in sel:
        jobs.setdefault(run_key(r), []).append(r)
    return [jobs[k] for k in sorted(jobs, key=str)]


def extra_jobs():
    """(label, task, N, arm, width, depth, cfg, seed, lr, steps, evals, read_test)"""
    J = []
    # E1: MAC-closest FLOP control for the i = 1 picks. stage 2 on tuning seeds, then seeds 0-19.
    for (lab, task, w, depth) in (('E1_mlp64_planted_flop13', 'planted', 64, 13),
                                  ('E1_mlp32_digits10_flop11', 'digits10', 32, 11)):
        for lr in (0.01, 0.03, 0.1):
            for s in TUNE:
                J.append((lab + '_tune', task, None, 'plain', w, depth, None, s, lr, 4000, (2000,), False))
    # E2: plain net with MORE parameters than the planted loop (7 x 64 = 26,369 > 23,509), same procedure
    for lr in (0.01, 0.03, 0.1):
        for s in TUNE:
            J.append(('E2_mlp64_planted_plain7_tune', 'planted', None, 'plain', 64, 7, None, s, lr, 4000, (2000,), False))
    # E3: grid edge. planted: lr 0.01 / 0.03 up to 8000 steps (val at 6000, 8000) for loop and plain-param;
    # global: lr 0.2 at 1000 / 2000 steps for loop and plain-param. Tuning seeds, val only.
    for arm, depth, cfg in (('loop', None, 'mlp_12_T4'), ('plain', 6, None)):
        for lr in (0.01, 0.03):
            for s in TUNE:
                J.append(('E3_planted_offgrid', 'planted', None, arm, 64, depth, cfg, s, lr, 8000, (6000,), False))
    for arm, depth, cfg in (('loop', None, 'rep_35_T2'), ('plain', 5, None)):
        for s in TUNE:
            J.append(('E3_global_offgrid', 'global', None, arm, 64, depth, cfg, s, 0.2, 2000, (1000,), False))
    # E4: capacity N = 4000 at lr 0.003 (below the grid) for the loop and plain-param, tuning seeds
    for arm, depth, cfg in (('loop', None, 'add_34_T4'), ('plain', 5, None)):
        for s in TUNE:
            J.append(('E4_cap4000_lr0.003', 'randlabel_N4000', 4000, arm, 32, depth, cfg, s, 0.003, 10000, (), False))
    # E5: the mlp32 planted 'loop - plain-same' WORKS (secondary) was not checked on fresh seeds 10-19.
    # Same nets and recipes as the builder's final rows (loop mlp_35_T2 0.01/2000; plain-same 5 x 32 0.01/2000).
    for arm, depth, cfg in (('loop', None, 'mlp_35_T2'), ('plain', 5, None)):
        for s in range(10, 20):
            J.append(('E5_mlp32_planted_same_fresh', 'planted', None, arm, 32, depth, cfg, s, 0.01, 2000, (), True))
    # E6: how often does the planted mlp64 loop diverge at its picked recipe (0.03/4000)? seeds 20-39, no test.
    for s in range(20, 40):
        J.append(('E6_planted_loop_divrate', 'planted', None, 'loop', 64, None, 'mlp_12_T4', s, 0.03, 4000, (), False))
    return J


def extra_final_jobs(picks):
    """Second stage of E1 / E2 / E4: final seeds 0-9 and fresh 10-19 at the val-picked recipe."""
    J = []
    for lab, task, w, depth in (('E1_mlp64_planted_flop13', 'planted', 64, 13),
                                ('E1_mlp32_digits10_flop11', 'digits10', 32, 11),
                                ('E2_mlp64_planted_plain7', 'planted', 64, 7)):
        lr, st = picks[lab]
        for s in range(20):
            J.append((lab + '_final', task, None, 'plain', w, depth, None, s, lr, st, (), True))
    return J


# ----------------------------------------------------------------------------- main

def main(argc: int, *argv: str) -> int:
    C.setup(1)
    ap = argparse.ArgumentParser()
    ap.add_argument('set')
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--picks', default=None, help='json {label: [lr, steps]} for the extra2 set')
    a = ap.parse_args(list(argv[1:]))
    k, n = (int(x) for x in a.shard.split('/'))
    code = C.code_identity(os.path.abspath(__file__), TC.__file__, C.__file__)
    out = open(os.path.join(HERE, f'rerun_{a.set}_s{k}.jsonl'), 'a', buffering=1)
    done = set()
    if a.set == 'repro':
        jobs = repro_rows()
        for q, rows in enumerate(jobs):
            if q % n != k:
                continue
            r0 = rows[0]
            t0 = time.time()
            D = data(r0['task'], r0['seed'], r0.get('N'))
            m = build(D, 'loop' if r0['arm'] == 'loop' else 'plain', r0['width'], r0.get('depth'), r0.get('cfg'),
                      r0['seed'])
            res, div = run(D, m, r0['seed'], r0['lr'], r0.get('run_steps', r0['steps']),
                           [r['steps'] for r in rows], r0.get('test') is not None)
            for r in rows:
                g = res[r['steps']]
                same = {mt: (g[mt] == r[mt]) for mt in ('val', 'train', 'test')}
                row = dict(kind='repro', phase=r['phase'], arch=r['arch'], task=r['task'], arm=r['arm'],
                           cfg=r.get('cfg'), depth=r.get('depth'), width=r['width'], seed=r['seed'], lr=r['lr'],
                           steps=r['steps'], run_steps=r.get('run_steps'), N=r.get('N'),
                           params=n_params(m), macs=macs(m), val=g['val'], train=g['train'], test=g['test'],
                           diverged=g['diverged'], diverged_step=div if g['diverged'] else None,
                           orig_val=r['val'], orig_train=r['train'], orig_test=r.get('test'),
                           orig_diverged=r['diverged'], orig_diverged_step=r.get('diverged_step'),
                           orig_params=r['params'], orig_macs=r['macs'], orig_code=r.get('code'),
                           same_val=same['val'], same_train=same['train'], same_test=same['test'],
                           same_div=(g['diverged'] == r['diverged'] and
                                     (div if g['diverged'] else None) == r.get('diverged_step')),
                           same_cost=(n_params(m), macs(m)) == (r['params'], r['macs']),
                           seconds=round(time.time() - t0, 2), code=code)
                row['exact'] = all(row[x] for x in ('same_val', 'same_train', 'same_test', 'same_div', 'same_cost'))
                out.write(json.dumps(row) + '\n')
            print('repro', q, '/', len(jobs), r0['phase'], r0['task'], r0['arm'], r0['seed'], flush=True)
        return 0
    if a.set == 'extra':
        jobs = extra_jobs()
    elif a.set == 'extra2':
        jobs = extra_final_jobs({kk: tuple(v) for kk, v in json.loads(a.picks).items()})
    else:
        raise SystemExit('unknown set')
    for q, (lab, task, N, arm, w, depth, cfg, s, lr, steps, evals, read_test) in enumerate(jobs):
        if q % n != k:
            continue
        t0 = time.time()
        D = data(task, s, N)
        m = build(D, arm, w, depth, cfg, s)
        res, div = run(D, m, s, lr, steps, list(evals), read_test)
        for st in sorted(res):
            g = res[st]
            out.write(json.dumps(dict(kind=a.set, label=lab, task=task, N=N, arm=arm, width=w, depth=depth, cfg=cfg,
                                      seed=s, lr=lr, steps=st, run_steps=steps, params=n_params(m), macs=macs(m),
                                      val=g['val'], train=g['train'], test=g['test'], diverged=g['diverged'],
                                      diverged_step=div if g['diverged'] else None,
                                      seconds=round(time.time() - t0, 2), code=code)) + '\n')
        print(a.set, q, '/', len(jobs), lab, arm, s, lr, flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
