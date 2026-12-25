"""Reviewer E7c round 1: rerun a stratified sample of the builder's rows from scratch with the builder's code
(code/e7c_run.py: build + common.sgd_steps, exactly as run_final / run_tune / run_ref do) and compare bit for bit
with the recorded rows. Records: verify/E7c_r1/rerun_builder.jsonl (append-only; one row per rerun).

Usage: cd verify/E7c_r1 && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python rerun_builder.py <part>
  part = final | tune | ref | extra   (each part writes its own rows)
"""
import json
import math
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))

import torch  # noqa: E402

import common as C  # noqa: E402
import e7c_run as E  # noqa: E402
from e6c_kfac import picked_recipes, sqrt_pair, train_record  # noqa: E402
from e6d_alloc import evaluate_ranks, greedy  # noqa: E402

OUT = os.path.join(HERE, 'rerun_builder.jsonl')


class Rec:
    def __init__(self, path):
        self.f = open(path, 'a', buffering=1)
        self.code = C.code_identity(*E.CODE_PATHS)

    def write(self, **row):
        row.setdefault('builder_code', self.code)
        row.setdefault('t', time.strftime('%Y-%m-%dT%H:%M:%S'))
        self.f.write(json.dumps(row) + '\n')
        self.f.flush()
        os.fsync(self.f.fileno())


def load_rows(prefixes):
    out = []
    for f in sorted(os.listdir(C.RESULTS)):
        if any(f.startswith(p) for p in prefixes) and f.endswith('.jsonl'):
            out += C.read_jsonl(f[:-6])
    return out


def same(a, b):
    if a is None or b is None:
        return a is b
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def final_one(task, beta, arm, seed, rec, orig):
    lr, steps = orig['lr'], orig['steps']
    D = C.TASKS[task](seed)
    t0 = time.time()
    model, bat, nsteps, info = E.build(arm, D, seed, beta, lr=lr, steps=steps)
    E.check_budget(info)
    extra = {}
    if arm not in ('small-dense',):
        # structural checks: base equals the seeded init, W0 frozen (buffer), trainable = U, V, biases (+ betas)
        m0 = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed)
        extra['base_is_seed_init'] = all(torch.equal(getattr(model, f'W0_{i}'), L.weight) for i, L in enumerate(m0.layers))
        names = sorted(n.split('.')[0] for n, _ in model.named_parameters())
        extra['param_groups'] = sorted(set(names))
        extra['start_equals_W0'] = None
        if arm != 'warm-proj' and arm != 'warm-proj-bal':
            extra['start_equals_W0'] = all(torch.equal(model.weight(i), L.weight) for i, L in enumerate(m0.layers))
            extra['V_row_norms'] = [[round(float(x), 6) for x in v.norm(dim=1)] for v in model.V]
    C.sgd_steps(model, D['Xtr'], D['ytr'], D['n_out'], bat, nsteps, lr)
    va, vl = C.evaluate(model, D['Xva'], D['yva'], D['n_out'])
    te, tl = C.evaluate(model, D['Xte'], D['yte'], D['n_out'])
    keys = dict(val=va, val_loss=vl, test=te, test_loss=tl, ranks=info.get('ranks'), stored=info['stored'],
                factor_norms=info.get('factor_norms'), width=info.get('width'))
    cmpres = {k: same(v, orig.get(k)) for k, v in keys.items() if k in orig}
    rec.write(kind='final', task=task, beta=beta, arm=arm, seed=seed, lr=lr, steps=steps, **keys,
              orig_test=orig['test'], orig_val=orig['val'], match=cmpres, all_match=all(cmpres.values()),
              wall_s=round(time.time() - t0, 2), **extra)
    print(task, beta, arm, seed, 'match' if all(cmpres.values()) else f'MISMATCH {cmpres}', round(te, 4),
          round(orig['test'], 4), flush=True)


def part_final(rec):
    rows = load_rows(['e7c_final_primary', 'e7c_final_expl'])
    idx = {(r['task'], r['beta'], r['arm'], r['seed']): r for r in rows}
    plan = []
    seeds = {0.1: [0, 7], 0.05: [3, 9]}
    for beta in E.BETAS:
        for task in E.TASKS:
            for arm in E.ARMS:
                for s in seeds[beta]:
                    plan.append((task, beta, arm, s))
    # special cases: diverged / collapsed / the one non-diverged warm-proj digits10 seed
    plan += [('digits10', 0.05, 'lora-u', 6), ('digits10', 0.05, 'lora-ginit', 5), ('digits10', 0.1, 'warm-proj', 9),
             ('digits10', 0.1, 'lora-u-beta', 0), ('planted', 0.1, 'lora-u-beta', 8)]
    for task in E.TASKS:
        for arm in E.EXPL_ARMS:
            plan.append((task, 0.1, arm, 4))
    for task, beta, arm, s in plan:
        final_one(task, beta, arm, s, rec, idx[(task, beta, arm, s)])


def part_tune(rec):
    rows = load_rows(['e7c_tune_primary', 'e7c_tune_expl'])
    plan = [('planted', 0.1, 'lora-gboth', 0.003, 100), ('digits10', 0.1, 'lora-u', 0.03, 102),
            ('global', 0.1, 'small-dense', 0.01, 100), ('global', 0.05, 'lora-galloc', 0.03, 101),
            ('global', 0.1, 'warm-proj', 0.03, 101), ('digits10', 0.1, 'warm-proj', 0.003, 100),
            ('planted', 0.1, 'warm-proj', 0.1, 102), ('planted', 0.1, 'lora-ginit', 0.03, 101),
            ('digits10', 0.05, 'lora-u-beta', 0.01, 100), ('global', 0.1, 'warm-proj-bal', 0.03, 100)]
    for task, beta, arm, lr, s in plan:
        lrs, sts = E.grid(arm)
        plans = [(st, [st]) for st in sts] if arm.startswith('warm-proj') else [(max(sts), sorted(sts))]
        for total, cps in plans:
            if arm.startswith('warm-proj') and total != 4000:
                continue
            D = C.TASKS[task](s)
            orig = {r['steps']: r for r in rows if r['task'] == task and r['beta'] == beta and r['arm'] == arm
                    and r['lr'] == lr and r['seed'] == s}
            try:
                model, bat, nsteps, info = E.build(arm, D, s, beta, lr=lr, steps=total)
                offset = total - nsteps
                marks = {c - offset: c for c in cps}
                out = {}

                def hook(i, mm):
                    if (i + 1) in marks:
                        out[marks[i + 1]] = C.evaluate(mm, D['Xva'], D['yva'], D['n_out'])
                C.sgd_steps(model, D['Xtr'], D['ytr'], D['n_out'], bat, nsteps, lr, hook=hook)
                for c in cps:
                    va, vl = out[c]
                    o = orig[c]
                    m = {'val': same(va, o['val']), 'val_loss': same(vl, o['val_loss']),
                         'factor_norms': same(info.get('factor_norms'), o.get('factor_norms')),
                         'ranks': same(info.get('ranks'), o.get('ranks'))}
                    rec.write(kind='tune', task=task, beta=beta, arm=arm, lr=lr, seed=s, steps=c, val=va, val_loss=vl,
                              ranks=info.get('ranks'), factor_norms=info.get('factor_norms'), orig_val=o['val'],
                              match=m, all_match=all(m.values()))
                    print('tune', task, beta, arm, lr, s, c, 'match' if all(m.values()) else f'MISMATCH {m}', flush=True)
            except Exception as e:
                for c in cps:
                    o = orig[c]
                    ok = bool(o.get('error')) and o['error'] == f'{type(e).__name__}: {e}'
                    rec.write(kind='tune', task=task, beta=beta, arm=arm, lr=lr, seed=s, steps=c, val=None,
                              error=f'{type(e).__name__}: {e}', orig_error=o.get('error'), all_match=ok)
                    print('tune', task, beta, arm, lr, s, c, 'error', 'match' if ok else 'MISMATCH', flush=True)


def part_ref(rec):
    rows = C.read_jsonl('e7c_ref')
    idx = {(r['task'], r['beta'], r['seed']): r for r in rows if r['kind'] == 'final'}
    recipes = picked_recipes()
    for task in E.TASKS:
        lr, steps, _ = recipes[task]
        for s in (1, 8):
            D = C.TASKS[task](s)
            m, W0, Sh, Sg = train_record(D, [64] * 5, lr, steps, s)
            costs, caps = E.costs_caps(D)
            metric = [(sqrt_pair(sh), sqrt_pair(sg)) for sh, sg in zip(Sh, Sg)]
            dWs = [(L.weight.detach() - w0).double() for L, w0 in zip(m.layers, W0)]
            spec = [torch.linalg.svdvals(B @ d @ A) for d, ((A, _), (B, _)) in zip(dWs, metric)]
            for beta in E.BETAS:
                budget = E.budget_values(D, beta)
                rk = greedy(spec, costs, caps, budget)
                va, te = evaluate_ranks(m, W0, rk, D, metric=metric)
                o = idx[(task, beta, s)]
                mm = {'val': va == o['val'], 'test': te == o['test'], 'ranks': rk == o['ranks']}
                rec.write(kind='ref', task=task, beta=beta, seed=s, val=va, test=te, ranks=rk, orig_test=o['test'],
                          match=mm, all_match=all(mm.values()))
                print('ref', task, beta, s, 'match' if all(mm.values()) else f'MISMATCH {mm}', flush=True)


def part_extra(rec):
    """fresh-seed row and an sdext final row, via the builder's scripts' functions."""
    fresh = {(r['arm'], r['seed']): r for r in C.read_jsonl('e7c_fresh')}
    for arm in ('warm-proj', 'small-dense'):
        o = fresh[(arm, 13)]
        final_one('global', 0.1, arm, 13, rec, o)
    import e7c_sdext as X
    sd = [r for f in ('e7c_sdext_s0', 'e7c_sdext_s1') for r in C.read_jsonl(f)]
    for task, beta, arm, s in [('planted', 0.1, 'small-dense-tot', 2), ('planted', 0.1, 'small-dense-ext', 5)]:
        o = [r for r in sd if r['kind'] == 'final' and r['task'] == task and r['beta'] == beta and r['arm'] == arm
             and r['seed'] == s][0]
        D = C.TASKS[task](s)
        m, info = X.make(arm, D, beta, s)
        C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], C.Batches(len(D['Xtr']), 64, s), o['steps'], o['lr'])
        va, vl = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])
        te, tl = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])
        mm = {'val': va == o['val'], 'test': te == o['test'], 'width': info['width'] == o['width']}
        rec.write(kind='sdext', task=task, beta=beta, arm=arm, seed=s, val=va, test=te, orig_test=o['test'], match=mm,
                  all_match=all(mm.values()))
        print('sdext', task, beta, arm, s, 'match' if all(mm.values()) else f'MISMATCH {mm}', flush=True)


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    warnings.filterwarnings('ignore', message='Full backward hook is firing')
    rec = Rec(OUT)
    print('builder code identity', rec.code, flush=True)
    {'final': part_final, 'tune': part_tune, 'ref': part_ref, 'extra': part_extra}[argv[1]](rec)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
