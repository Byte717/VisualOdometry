"""E9 (SPEC_E9.md): equal bytes with every pipeline's weight decay tuned, the small dense rival included.

Usage (from code/, OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -W ignore::UserWarning e9_run.py ...)
  comp tune            tuning seeds 100-102: base nets at lambda in {0, 1e-3, 1e-2, 3e-2} (cached under
                       results/e9_nets/), every compression configuration (arm, b) at every beta in both
                       accountings, val only                                         -> results/e9_comp_tune.jsonl
  comp final           first writes the compression picks made on val (kind 'pick'), then final seeds 0-9: base
                       nets (built-in check 2 against E8a / E7a), every configuration (val + test), built-in check 1
                       against E8b                                                  -> results/e9_comp_final.jsonl
  small tune <tag> <tasks>
                       small rivals, tuning seeds: every width needed by any (beta, accounting, kind), lr x lambda,
                       one run per (width, lr, lambda, seed) evaluated at 2000 / 4000 / 8000 steps, fp32 and int8
                                                                             -> results/e9_small_tune_<tag>.jsonl
  small final <tag> <shard> <nshards>
                       writes the small-rival picks made on val (kind 'pick', shard 0 only), then final seeds 0-9
                       for every picked configuration and every near-tie runner-up, plus built-in check 4 (E7b's
                       picked small-dense / small-dense-q8 at beta 0.05, lambda 0)  -> results/e9_small_final_<tag>.jsonl
  smoke                one net (digits10, lambda 1e-2, seed 100) and one small run; nothing recorded

Constant lr and a deterministic batch stream make a run evaluated at step s identical to a separate run of s steps
(checked once: kind 'nest_check', with weight decay on).
"""
import glob
import json
import os
import time
import traceback

import numpy as np
import torch

import common as C
import e7b_lib as E
import e8b_lib as Q
import e9_lib as L
from e6c_kfac import picked_recipes

HERE = os.path.dirname(os.path.abspath(__file__))
NETS = os.path.join(C.RESULTS, 'e9_nets')
CODE_PATHS = [os.path.join(HERE, f) for f in ('e9_run.py', 'e9_lib.py', 'common.py', 'e7b_lib.py', 'e8b_lib.py',
                                               'e6c_kfac.py', 'e7a_sweep.py', 'e8a_run.py', 'e6d_alloc.py')]


def lam_id(lam):
    return f'wd{lam:g}'


# ----------------------------------------------------------------------------- references for the checks

def load_refs():
    refs = {'e8a': {}, 'e7a': {}, 'e8b': {}}
    for f in ('e8a_sgd_a', 'e8a_sgd_b'):
        for r in C.read_jsonl(f):
            if r.get('kind') == 'net' and r['decay_id'] in [lam_id(x) for x in L.LAMS]:
                refs['e8a'][(r['task'], r['decay_id'], r['seed'])] = r
    for f in ('e7a_runs_recipe', 'e7a_runs_a'):
        for r in C.read_jsonl(f):
            if r.get('kind') != 'net':
                continue
            cid = 'wd0' if r['cfg'] == 'recipe' else r['cfg']
            if cid in [lam_id(x) for x in L.LAMS]:
                refs['e7a'][(r['task'], cid, r['seed'])] = r
    for f in ('e8b_final', 'e8b_tune'):
        for r in C.read_jsonl(f):
            if r.get('kind') == 'arm' and r['mode'] == 'weights' and r['arm'] in ('q3-refit', 'q4-refit', 'q8-refit'):
                refs['e8b'][(r['task'], r['seed'], r['beta'], r['arm'])] = r
    return refs


# ----------------------------------------------------------------------------- compression

def comp_net(task, lam, seed, rec, refs, test):
    t0 = time.time()
    os.makedirs(NETS, exist_ok=True)
    cache = os.path.join(NETS, f'{task}_{lam_id(lam)}_s{seed}.pt')
    net = L.BaseNet(task, lam, seed, cache=cache)
    va = C.evaluate(net.m, net.D['Xva'], net.D['yva'], net.D['n_out'])[0]
    te = C.evaluate(net.m, net.D['Xte'], net.D['yte'], net.D['n_out'])[0] if test else None
    shapes = net.shapes
    row = dict(kind='net', task=task, lam=lam, lam_id=lam_id(lam), seed=seed, split='final' if test else 'tune',
               lr=net.lr, steps=net.steps, a_T=net.a_T, val=va, test=te, n_val=len(net.D['yva']),
               finite=net.finite, train_s=round(net.train_s, 2), shapes=shapes,
               dense_weight_bytes=4 * E.dense_weight_values(shapes), bias_bytes=E.bias_bytes(shapes))
    nerr = 0
    r8 = refs['e8a'].get((task, lam_id(lam), seed))
    r7 = refs['e7a'].get((task, lam_id(lam), seed))
    if test:
        row.update(e8a_test=None if r8 is None else r8['test'], e7a_test=None if r7 is None else r7['test'],
                   check2_e8a=(r8 is not None and te == r8['test']), check2_e7a=(r7 is not None and te == r7['test']),
                   check2_e8a_val=(r8 is not None and va == r8['val']))
        if not (row['check2_e8a'] and row['check2_e7a']):
            row['error'] = 'check 2: dense test differs from E8a / E7a'
    else:
        row.update(e8a_val=None if r8 is None else r8['val'], check2_e8a_val=(r8 is not None and va == r8['val']))
        if not row['check2_e8a_val']:
            row['error'] = 'check 2 (tuning seeds, extra): dense val differs from E8a'
    nerr += int('error' in row)
    rec.write(**row)
    for arm in L.ARMS:
        for b in L.BITS9:
            for beta in L.BETAS9:
                for acct in L.ACCTS:
                    t1 = time.time()
                    try:
                        info = L.run_arm(net, arm, b, beta, acct, test)
                        ar = dict(kind='arm', task=task, lam=lam, lam_id=lam_id(lam), seed=seed,
                                  split=row['split'], a_T=net.a_T, n_val=row['n_val'], secs=round(time.time() - t1, 3),
                                  **info)
                        if not test:
                            ar.pop('test')
                        if lam == 0 and arm == 'seed-q' and acct == 'weights':
                            ref = refs['e8b'].get((task, seed, beta, f'q{b}-refit'))
                            if ref is not None:
                                ar.update(e8b_ranks=ref['ranks'], e8b_bytes=ref['bytes'],
                                          check1_ranks=(ref['ranks'] == info['ranks']),
                                          check1_bytes=(ref['bytes'] == info['bytes']),
                                          check1_val=(ref['val'] == info['val']))
                                if test:
                                    ar.update(e8b_test=ref['test'], check1_test=(ref['test'] == info['test']))
                                ok = ar['check1_ranks'] and ar['check1_bytes'] and ar['check1_val'] and \
                                    (ar.get('check1_test', True))
                                if not ok:
                                    ar['error'] = 'check 1: does not reproduce E8b'
                        if not info['budget_ok']:
                            ar['error'] = ar.get('error', '') + ' over budget'
                        if 'error' in ar:
                            nerr += 1
                        rec.write(**ar)
                    except Exception as ex:  # recorded, not dropped
                        nerr += 1
                        rec.write(kind='arm', task=task, lam=lam, lam_id=lam_id(lam), seed=seed, split=row['split'],
                                  arm=arm, b=b, beta=beta, beta_name=L.bname(beta), acct=acct, error=repr(ex),
                                  tb=traceback.format_exc())
    print(task, lam_id(lam), seed, 'dense val', round(va, 4), 'test', te, 'a_T', f'{net.a_T:.3g}', 'errors', nerr,
          't', round(time.time() - t0, 1), flush=True)
    return nerr


def comp_candidates(rows, task, beta, acct):
    """One candidate per (lambda, arm, b): total correct val answers over the tuning seeds, mean val, mean bytes."""
    out = []
    for lam in L.LAMS:
        for arm in L.ARMS:
            for b in L.BITS9:
                rr = [r for r in rows if r['task'] == task and r['beta'] == beta and r['acct'] == acct
                      and r['lam'] == lam and r['arm'] == arm and r['b'] == b and 'error' not in r]
                if sorted(r['seed'] for r in rr) != L.TUNE:
                    raise RuntimeError(f'tuning rows missing: {task} {beta} {acct} {lam} {arm} {b}: {len(rr)}')
                nv = rr[0]['n_val']
                cnt = sum(L.count_of(r['val'], nv) for r in rr)
                out.append(dict(lam=lam, arm=arm, b=b, count=cnt, mean_val=cnt / (nv * len(L.TUNE)),
                                bytes=float(np.mean([r['bytes'] for r in rr])), order=L.comp_order(arm, b)))
    return out


COMP_PICKS = {'best': lambda c: True, 'best_seed': lambda c: c['arm'] in L.SEED_ARMS,
              'best_noseed': lambda c: c['arm'] == 'W-q',
              **{f'best_{a}': (lambda c, a=a: c['arm'] == a) for a in L.ARMS}}


def comp_picks(rows):
    out = []
    for task in L.TASKS:
        for beta in L.BETAS9:
            for acct in L.ACCTS:
                cands = comp_candidates(rows, task, beta, acct)
                for name, flt in COMP_PICKS.items():
                    p, ru, gap, near = L.pick_with_runner([c for c in cands if flt(c)], same=L.comp_identical)
                    out.append(dict(kind='pick', family='comp', pick=name, task=task, beta=beta,
                                    beta_name=L.bname(beta), acct=acct, lam=p['lam'], arm=p['arm'], b=p['b'],
                                    count=p['count'], mean_val=p['mean_val'], mean_bytes=p['bytes'],
                                    runner=None if ru is None else dict(lam=ru['lam'], arm=ru['arm'], b=ru['b'],
                                                                         count=ru['count'], mean_val=ru['mean_val'],
                                                                         mean_bytes=ru['bytes']),
                                    gap_pts=gap, near_tie=near))
    return out


def cmd_comp(part):
    rec = C.Recorder('e9_comp_' + part, CODE_PATHS)
    print('code', rec.code, flush=True)
    refs = load_refs()
    nerr = 0
    if part == 'tune':
        seeds, test = L.TUNE, False
    elif part == 'final':
        seeds, test = L.FINAL, True
        rows = [r for r in C.read_jsonl('e9_comp_tune') if r.get('kind') == 'arm']
        for p in comp_picks(rows):
            rec.write(**p)
            if p['pick'] in ('best', 'best_seed', 'best_noseed'):
                print('pick', p['task'], p['beta_name'], p['acct'], p['pick'], p['lam'], p['arm'], p['b'],
                      round(p['mean_val'], 4), 'near tie' if p['near_tie'] else '', flush=True)
    else:
        raise ValueError(part)
    for task in L.TASKS:
        for lam in L.LAMS:
            for s in seeds:
                nerr += comp_net(task, lam, s, rec, refs, test)
    print('rows with errors:', nerr, flush=True)
    print('EXIT', 0 if nerr == 0 else 1, flush=True)
    return 0 if nerr == 0 else 1


# ----------------------------------------------------------------------------- small rivals

def widths_needed(task):
    d_in, n_out = L.task_info(task)
    shapes = L.base_shapes(task)
    ws = {}
    for beta in L.BETAS9:
        budget = E.budget_bytes(shapes, beta)
        for acct in L.ACCTS:
            for kind in L.KINDS:
                w = L.small_width(d_in, n_out, budget, kind, acct)
                ws.setdefault(w, []).append((L.bname(beta), acct, kind))
    return ws


def done_keys(path, kind):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get('kind') == kind and 'error' not in r:
                        done.add((r['task'], r['width'], r['lr'], r['lam'], r['seed'], r.get('steps_run')))
    return done


def cmd_small_tune(tag, tasks):
    rec = C.Recorder('e9_small_tune_' + tag, CODE_PATHS)
    print('code', rec.code, flush=True)
    done = done_keys(rec.path, 'tune_run')
    nerr = 0
    for task in tasks:
        ws = widths_needed(task)
        print(task, 'widths', {w: v for w, v in sorted(ws.items())}, flush=True)
        data = {s: C.TASKS[task](s) for s in L.TUNE}
        for w in sorted(ws):
            for lr in L.SM_LRS:
                for lam in L.LAMS:
                    for s in L.TUNE:
                        key = (task, w, lr, lam, s, max(L.SM_STEPS))
                        if key in done:
                            continue
                        t0 = time.time()
                        try:
                            out, finite = L.train_small(data[s], w, lr, lam, s, set(L.SM_STEPS))
                        except Exception as ex:
                            nerr += 1
                            rec.write(kind='tune_run', task=task, width=w, lr=lr, lam=lam, seed=s,
                                      steps_run=max(L.SM_STEPS), error=repr(ex), tb=traceback.format_exc())
                            continue
                        secs = round(time.time() - t0, 2)
                        for st in L.SM_STEPS:
                            rec.write(kind='tune_seed', task=task, width=w, lr=lr, lam=lam, seed=s, steps=st,
                                      val_small=out[st]['small']['val'], val_q8=out[st]['small-q8']['val'],
                                      n_val=len(data[s]['yva']), finite=finite, roles=ws[w])
                        rec.write(kind='tune_run', task=task, width=w, lr=lr, lam=lam, seed=s,
                                  steps_run=max(L.SM_STEPS), finite=finite, secs=secs)
                print(task, 'width', w, 'lr', lr, 'done', flush=True)
    if 'nest' in tasks or tag == 'a':
        # nesting check with weight decay on: 2000-step evaluation of an 8000-step run == a separate 2000-step run
        D = C.TASKS['planted'](100)
        a, _ = L.train_small(D, 12, 0.03, 1e-2, 100, {2000, 8000})
        b, _ = L.train_small(D, 12, 0.03, 1e-2, 100, {2000})
        rec.write(kind='nest_check', task='planted', seed=100, width=12, lr=0.03, lam=1e-2,
                  val_nested=a[2000]['small']['val'], val_separate=b[2000]['small']['val'],
                  q8_nested=a[2000]['small-q8']['val'], q8_separate=b[2000]['small-q8']['val'],
                  match=(a[2000]['small']['val'] == b[2000]['small']['val']
                         and a[2000]['small-q8']['val'] == b[2000]['small-q8']['val']))
    print('errors', nerr, flush=True)
    print('EXIT', 0 if nerr == 0 else 1, flush=True)
    return 0 if nerr == 0 else 1


def read_small_tune():
    rows = []
    for p in sorted(glob.glob(os.path.join(C.RESULTS, 'e9_small_tune_*.jsonl'))):
        rows += C.read_jsonl(os.path.basename(p)[:-6])
    return [r for r in rows if r.get('kind') == 'tune_seed']


def small_candidates(rows, task, beta, acct):
    d_in, n_out = L.task_info(task)
    budget = E.budget_bytes(L.base_shapes(task), beta)
    idx = {}
    for r in rows:
        if r['task'] == task:
            idx.setdefault((r['width'], r['lr'], r['lam'], r['steps']), {})[r['seed']] = r
    out = []
    for kind in L.KINDS:
        w = L.small_width(d_in, n_out, budget, kind, acct)
        nbytes = L.small_bytes(d_in, n_out, w, kind, acct)
        assert nbytes <= budget
        for lr in L.SM_LRS:
            for st in L.SM_STEPS:
                for lam in L.LAMS:
                    per = idx.get((w, lr, lam, st), {})
                    if sorted(per) != L.TUNE:
                        raise RuntimeError(f'small tuning rows missing {task} w{w} {lr} {lam} {st}: {sorted(per)}')
                    nv = per[L.TUNE[0]]['n_val']
                    key = 'val_small' if kind == 'small' else 'val_q8'
                    cnt = sum(L.count_of(per[s][key], nv) for s in L.TUNE)
                    out.append(dict(kind=kind, width=w, lr=lr, steps=st, lam=lam, count=cnt,
                                    mean_val=cnt / (nv * len(L.TUNE)), bytes=nbytes, budget=budget,
                                    n_nonfinite=sum(not per[s]['finite'] for s in L.TUNE),
                                    order=L.small_order(kind, lr, st)))
    return out


SMALL_PICKS = {'best': lambda c: True, 'best_lam0': lambda c: c['lam'] == 0,
               'best_small': lambda c: c['kind'] == 'small', 'best_small-q8': lambda c: c['kind'] == 'small-q8'}
CFG_KEYS = ('kind', 'width', 'lr', 'steps', 'lam')


def small_picks(rows):
    out = []
    for task in L.TASKS:
        for beta in L.BETAS9:
            for acct in L.ACCTS:
                cands = small_candidates(rows, task, beta, acct)
                for name, flt in SMALL_PICKS.items():
                    p, ru, gap, near = L.pick_with_runner([c for c in cands if flt(c)])
                    out.append(dict(kind='pick', family='small', pick=name, task=task, beta=beta,
                                    beta_name=L.bname(beta), acct=acct,
                                    **{('small_kind' if k == 'kind' else k): p[k] for k in CFG_KEYS},
                                    count=p['count'], mean_val=p['mean_val'], bytes=p['bytes'], budget=p['budget'],
                                    runner=None if ru is None else {**{k: ru[k] for k in CFG_KEYS},
                                                                    'count': ru['count'], 'mean_val': ru['mean_val'],
                                                                    'bytes': ru['bytes']},
                                    gap_pts=gap, near_tie=near))
    return out


def e7b_check4_configs():
    out = []
    for r in C.read_jsonl('e7b_small'):
        if r.get('kind') == 'pick' and r['beta'] == 0.05:
            kind = 'small' if r['arm'] == 'small-dense' else 'small-q8'
            out.append((r['task'], kind, r['width'], r['lr'], r['steps'], 0.0))
    return out


def small_final_jobs(picks):
    """{(task, width, lr, steps, lam): set of kinds} for every pick, every near-tie runner-up, and check 4."""
    jobs = {}
    for p in picks:
        cfgs = [(p['small_kind'], p['width'], p['lr'], p['steps'], p['lam'])]
        if p['near_tie']:
            ru = p['runner']
            cfgs.append((ru['kind'], ru['width'], ru['lr'], ru['steps'], ru['lam']))
        for kind, w, lr, st, lam in cfgs:
            jobs.setdefault((p['task'], w, lr, st, lam), set()).add(kind)
    for task, kind, w, lr, st, lam in e7b_check4_configs():
        jobs.setdefault((task, w, lr, st, lam), set()).add(kind)
    return jobs


def cmd_small_final(tag, shard, nshards):
    rec = C.Recorder('e9_small_final_' + tag, CODE_PATHS)
    print('code', rec.code, flush=True)
    rows = read_small_tune()
    picks = small_picks(rows)
    if shard == 0:
        for p in picks:
            rec.write(**p)
            if p['pick'] in ('best', 'best_lam0'):
                print('pick', p['task'], p['beta_name'], p['acct'], p['pick'], p['small_kind'], p['width'], p['lr'],
                      p['steps'], p['lam'], round(p['mean_val'], 4), 'near tie' if p['near_tie'] else '', flush=True)
    jobs = sorted(small_final_jobs(picks).items())
    mine = [j for i, j in enumerate(jobs) if i % nshards == shard]
    print('final configurations', len(jobs), 'this shard', len(mine), flush=True)
    e7b = {}
    for r in C.read_jsonl('e7b_small'):
        if r.get('kind') == 'final' and r['beta'] == 0.05:
            e7b[(r['task'], 'small' if r['arm'] == 'small-dense' else 'small-q8', r['width'], r['lr'], r['steps'],
                 r['seed'])] = r
    nerr = 0
    for (task, w, lr, st, lam), kinds in mine:
        d_in, n_out = L.task_info(task)
        for s in L.FINAL:
            D = C.TASKS[task](s)
            t0 = time.time()
            try:
                out, finite = L.train_small(D, w, lr, lam, s, {st}, test_steps={st}, kinds=tuple(sorted(kinds)))
            except Exception as ex:
                nerr += 1
                rec.write(kind='final', task=task, width=w, lr=lr, steps=st, lam=lam, seed=s, error=repr(ex),
                          tb=traceback.format_exc())
                continue
            secs = round(time.time() - t0, 2)
            for kind in sorted(kinds):
                row = dict(kind='final', task=task, small_kind=kind, width=w, lr=lr, steps=st, lam=lam, seed=s,
                           val=out[st][kind]['val'], test=out[st][kind]['test'], finite=finite, secs=secs,
                           bytes_all=L.small_bytes(d_in, n_out, w, kind, 'all'),
                           bytes_weights=L.small_bytes(d_in, n_out, w, kind, 'weights'),
                           params=L.small_params(d_in, n_out, w))
                ref = e7b.get((task, kind, w, lr, st, s)) if lam == 0 else None
                if ref is not None:
                    row.update(e7b_val=ref['val'], e7b_test=ref['test'], check4=(ref['val'] == row['val']
                                                                                 and ref['test'] == row['test']))
                    if not row['check4']:
                        row['error'] = 'check 4: does not reproduce E7b'
                        nerr += 1
                rec.write(**row)
        print('final', task, 'w', w, lr, st, lam, sorted(kinds), flush=True)
    print('errors', nerr, flush=True)
    print('EXIT', 0 if nerr == 0 else 1, flush=True)
    return 0 if nerr == 0 else 1


# ----------------------------------------------------------------------------- smoke

class NullRec:
    code = 'smoke'

    def __init__(self):
        self.rows = []

    def write(self, **row):
        self.rows.append(row)


def cmd_smoke():
    refs = load_refs()
    rec = NullRec()
    t0 = time.time()
    nerr = comp_net('digits10', 0.0, 100, rec, refs, False)
    nerr += comp_net('digits10', 1e-2, 100, rec, refs, False)
    for r in rec.rows:
        if r['kind'] == 'net':
            print({k: v for k, v in r.items() if k != 'shapes'})
        elif r['beta'] == 0.05:
            print(r['lam'], r['arm'], r['b'], r['acct'], 'val', round(r['val'], 4), 'ranks', r['ranks'], 'bytes',
                  r['bytes'], '/', r['budget'], 'check1', r.get('check1_ranks'), r.get('check1_val'),
                  r.get('error', ''))
    print('comp smoke', round(time.time() - t0, 1), 's', flush=True)
    for task in L.TASKS:
        print(task, 'widths', widths_needed(task), flush=True)
    D = C.TASKS['digits10'](100)
    t0 = time.time()
    out, fin = L.train_small(D, 9, 0.03, 0.0, 100, set(L.SM_STEPS))
    print('small w9 lr0.03 lam0 seed100', {st: out[st] for st in L.SM_STEPS}, fin, round(time.time() - t0, 1), 's')
    e7b = {(r['steps'], r['arm']): r['val'] for r in C.read_jsonl('e7b_small') if r.get('kind') == 'tune_seed'
           and r['task'] == 'digits10' and r['width'] in (9,) and r['lr'] == 0.03 and r['seed'] == 100}
    print('E7b tune_seed rows at width 9:', e7b)
    D = C.TASKS['global'](100)
    t0 = time.time()
    out, fin = L.train_small(D, 40, 0.1, 3e-2, 100, set(L.SM_STEPS))
    print('small w40 global lr0.1 lam3e-2', out[8000], fin, round(time.time() - t0, 1), 's')
    print('EXIT', 0 if nerr == 0 else 1, flush=True)
    return 0 if nerr == 0 else 1


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    cmd = argv[1]
    if cmd == 'comp':
        return cmd_comp(argv[2])
    if cmd == 'small':
        if argv[2] == 'tune':
            return cmd_small_tune(argv[3], argv[4].split(','))
        if argv[2] == 'final':
            return cmd_small_final(argv[3], int(argv[4]), int(argv[5]))
    if cmd == 'smoke':
        return cmd_smoke()
    raise SystemExit(f'unknown command {argv[1:]}')


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
