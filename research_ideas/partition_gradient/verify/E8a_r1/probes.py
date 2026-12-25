"""Reviewer E8a r1: probes for confounds and fragile claims (reads the builder's JSONL and my rerun JSONL; one small
new computation).

1. Collapsed nets: HE1 / HE2 / HE5 marks with collapsed final-seed nets left out (dense test < chance + 0.10).
2. Bootstrap fragility: marks of every primary cell under 20 bootstrap seeds (common.paired_ci seed 0..19); the
   protocol fixes seed 0, so this only shows which marks sit on a knife edge.
3. AdamW: the grid's lambda-0 nets at the picked lr for tuning seeds equal the lr-tuning nets (determinism), and
   the lr pick is the argmax of mean dense val.
4. Figure CSV equals my recomputation.
5. The int8 explanation: at a_T < 1e-3 (SGD digits10 decays 1e-2, 3e-2), seedA with the 8 seed bytes given back
   (seed bytes 0) should equal kfac-W exactly. Retrains 20 nets with my rerun.py code.
6. c_l placebo (from my rerun): median c_l with the net's own W_0, with an unrelated W_0' (seed + 1000) and the
   plain-metric projection, per SGD cell.
7. HE4 with collapsed tuning nets removed; HE4 with each single tuning seed left out (pick stability).
Writes verify/E8a_r1/probes.jsonl and prints a summary.
"""
import csv
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'code'))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import recompute as RC  # noqa: E402  (my data loader and mark function)

TASKS = RC.TASKS
FINAL = RC.FINAL
TUNE = RC.TUNE
SGD_ORDER = RC.SGD_ORDER
CHANCE = RC.CHANCE
OUT = open(os.path.join(HERE, 'probes.jsonl'), 'w')


def w(**r):
    OUT.write(json.dumps(r, default=str) + '\n')
    OUT.flush()


def ci_of(Dd, opt, task, did, a, b, seeds, boot_seed=0, rho=0.1, prot='values'):
    d = [100 * (Dd.acc(opt, task, did, s, a, rho, prot) - Dd.acc(opt, task, did, s, b, rho, prot)) for s in seeds]
    return C.paired_ci(d, seed=boot_seed)


def collapsed(Dd, opt, task, did, s):
    return Dd.net[(opt, task, did, s)]['test'] < CHANCE[task] + 0.10


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    Dd = RC.D()
    # ---------------------------------------------------------------- 1. collapsed nets left out
    print('## 1. marks with collapsed final-seed nets left out (only cells that contain collapsed nets)')
    for hyp, a, b in (('HE1', 'seedA', 'kfac-W'), ('HE2', 'seedA', 'seed')):
        for task in TASKS:
            for did in SGD_ORDER:
                keep = [s for s in FINAL if not collapsed(Dd, 'sgd', task, did, s)]
                if len(keep) == 10:
                    continue
                full = RC.mark(ci_of(Dd, 'sgd', task, did, a, b, FINAL))
                if len(keep) < 2:
                    print(f'  {hyp} {task} {did}: kept {len(keep)} nets -> no test (all collapsed); full mark {full}')
                    w(probe='collapsed', hyp=hyp, task=task, did=did, kept=len(keep), full=full, without=None)
                    continue
                ci = ci_of(Dd, 'sgd', task, did, a, b, keep)
                print(f'  {hyp} {task} {did}: full {full}; without collapsed ({len(keep)} nets) {RC.fmt(ci)} {RC.mark(ci)}')
                w(probe='collapsed', hyp=hyp, task=task, did=did, kept=len(keep), full=full, without=RC.mark(ci), ci=ci)
                d = [round(100 * (Dd.acc('sgd', task, did, s, a) - Dd.acc('sgd', task, did, s, b)), 2) for s in FINAL]
                print(f'      per-seed diffs {d}; collapsed seeds {[s for s in FINAL if s not in keep]}')
    # ---------------------------------------------------------------- 2. bootstrap fragility
    print('\n## 2. primary cells whose mark changes under bootstrap seeds 0..19 (protocol uses seed 0)')
    fr = 0
    sets = [('HE1', 'sgd', 'seedA', 'kfac-W', SGD_ORDER), ('HE2', 'sgd', 'seedA', 'seed', SGD_ORDER)]
    for hyp, opt, a, b, order in sets:
        for task in TASKS:
            for did in order:
                marks = [RC.mark(ci_of(Dd, opt, task, did, a, b, FINAL, bs)) for bs in range(20)]
                if len(set(marks)) > 1:
                    fr += 1
                    cnt = {m: marks.count(m) for m in set(marks)}
                    print(f'  {hyp} {task} {did}: seed-0 mark {marks[0]}; over 20 bootstrap seeds {cnt}')
                    w(probe='bootstrap', hyp=hyp, task=task, did=did, marks=marks)
    # HE4 / HE5
    for task in TASKS:
        x = [100 * (Dd.acc('sgd', task, 'wd0', s, 'seed') - Dd.acc('sgd', task, 'wd0', s, 'kfac-W')
                    - Dd.acc('adamw', task, 'aT1', s, 'seed') + Dd.acc('adamw', task, 'aT1', s, 'kfac-W')) for s in FINAL]
        marks = [RC.mark(C.paired_ci(x, seed=bs)) for bs in range(20)]
        if len(set(marks)) > 1:
            print(f'  HE5 {task}: {dict((m, marks.count(m)) for m in set(marks))}')
    pk = {'digits10': ('wd0.03', 'kfac-W'), 'planted': ('wd0', 'seed'), 'global': ('aT0.7', 'kfac-W')}
    for task, (did, arm) in pk.items():
        x = [100 * (Dd.acc('sgd', task, did, s, arm) - Dd.acc('sgd', task, 'wd0', s, 'seed')) for s in FINAL]
        marks = [RC.mark(C.paired_ci(x, seed=bs)) for bs in range(20)]
        his = [round(C.paired_ci(x, seed=bs)['hi'], 3) for bs in range(20)]
        print(f'  HE4 {task}: marks {dict((m, marks.count(m)) for m in set(marks))}; CI upper range {min(his)}..{max(his)}')
    print(f'  fragile HE1/HE2 cells: {fr}')
    # ---------------------------------------------------------------- 3. AdamW tuning consistency
    print('\n## 3. AdamW lambda-0 grid nets (picked lr, tuning seeds) vs lr-tuning nets')
    same = tot = 0
    for task in TASKS:
        lr = Dd.lr[('adamw', task)]
        for s in TUNE:
            g = Dd.net[('adamw', task, 'aT1', s)]
            t = Dd.tune_net[('adamw', task, 'aT1', s, lr)]
            tot += 1
            same += g['val'] == t['val'] and g['c'] == t['c'] and g['R'] == t['R']
    print(f'  equal (val, c, Q): {same}/{tot}')
    w(probe='adam_tune_consistency', equal=same, total=tot)
    # ---------------------------------------------------------------- 4. figure CSV
    print('\n## 4. figures/e8a_adv_vs_aT.csv vs my recomputation')
    bad = 0
    n = 0
    with open(os.path.join(ROOT, 'figures', 'e8a_adv_vs_aT.csv')) as f:
        for r in csv.DictReader(f):
            n += 1
            a = Dd.diff(r['opt'], r['task'], r['decay_id'], 'seed', 'kfac-W')
            b = Dd.diff(r['opt'], r['task'], r['decay_id'], 'seedA', 'kfac-W')
            for k, v in (('adv_mean', a['mean']), ('adv_lo', a['lo']), ('adv_hi', a['hi']), ('advA_mean', b['mean']),
                         ('advA_lo', b['lo']), ('advA_hi', b['hi']), ('a_T', Dd.aT(r['opt'], r['task'], r['decay_id'])),
                         ('dense_test', Dd.dense(r['opt'], r['task'], r['decay_id']))):
                if abs(float(r[k]) - v) > 1e-9:
                    bad += 1
                    print('  CSV mismatch', r['opt'], r['task'], r['decay_id'], k, r[k], v)
    print(f'  rows {n}, mismatches {bad}')
    w(probe='figure_csv', rows=n, mismatches=bad)
    # ---------------------------------------------------------------- 7. HE4 stability
    print('\n## 7. HE4 pick stability (val, tuning seeds only)')
    order = {'kfac-W': 0, 'seed': 1, 'seedA': 2}
    for task in TASKS:
        for drop in [None] + TUNE + ['collapsed']:
            cand = []
            for did in SGD_ORDER:
                lam = Dd.net[('sgd', task, did, 100)]['lam']
                seeds = [s for s in TUNE if s != drop]
                if drop == 'collapsed':
                    seeds = [s for s in TUNE if Dd.net[('sgd', task, did, s)]['val'] >= CHANCE[task] + 0.10]
                if not seeds:
                    continue
                for arm in order:
                    v = np.mean([Dd.acc('sgd', task, did, s, arm, field='val') for s in seeds])
                    cand.append((-v, lam, order[arm], did, arm))
            cand.sort()
            print(f'  {task} drop {drop}: pick ({cand[0][3]}, {cand[0][4]}) val {-cand[0][0]:.4f}')
    # ---------------------------------------------------------------- 6. c_l placebo (my rerun)
    print('\n## 6. c_l with own W_0 vs placebo W_0\' (seed + 1000) vs plain metric; hidden layers 0-4, final seeds')
    rr = {}
    for part in ('sgd', 'adam'):
        p = os.path.join(HERE, f'rerun_{part}.jsonl')
        if os.path.exists(p):
            for r in map(json.loads, open(p)):
                if 'error' not in r and r['stage'] == 'grid':
                    rr[(r['opt'], r['task'], r['decay_id'], r['seed'])] = r
    print('| task | decay | a_T | median c_l (own W_0) | median c (placebo W_0\') | median |c placebo| | median plain c |')
    for task in TASKS:
        for did in SGD_ORDER:
            rows = [rr[('sgd', task, did, s)] for s in FINAL if ('sgd', task, did, s) in rr]
            if len(rows) < 10:
                continue
            c = [r['mine']['c'][l] for r in rows for l in RC.HIDDEN]
            cp = [r['mine']['c_placebo'][l] for r in rows for l in RC.HIDDEN]
            cpl = [r['mine']['c_plain'][l] for r in rows for l in RC.HIDDEN]
            print(f'| {task} | {did} | {rows[0]["a_T"]:.3g} | {np.median(c):.3f} | {np.median(cp):.3f} | '
                  f'{np.median(np.abs(cp)):.3f} | {np.median(cpl):.3f} |')
            w(probe='c_placebo', task=task, did=did, c=float(np.median(c)), c_placebo=float(np.median(cp)),
              c_placebo_abs=float(np.median(np.abs(cp))), c_plain=float(np.median(cpl)))
    # ---------------------------------------------------------------- 5. int8 seed-byte explanation (new runs)
    print('\n## 5. int8 at a_T < 1e-3: seedA with 0 seed bytes vs kfac-W (digits10 wd0.01 and wd0.03, final seeds)')
    import rerun as RR
    eq = tot = 0
    for did in ('wd0.01', 'wd0.03'):
        lam = RR.SGD_LAM['digits10'][did]
        a_T = RR.aT_sgd(0.03, lam, 4000)
        for s in FINAL:
            D = C.TASKS['digits10'](s)
            m, W0, Sh, Sg = RR.train(D, 'sgd', 0.03, lam, 4000, s)
            with torch.no_grad():
                Ws = [L.weight.detach().double() for L in m.layers]
                shapes = [tuple(x.shape) for x in Ws]
                met = [(RR.msqrt(a), RR.msqrt(b)) for a, b in zip(Sh, Sg)]
                budget = int(np.floor(0.05 * 4 * sum(a * b for a, b in shapes) + 1e-9))
                bcost = [a + b + 8 for a, b in shapes]
                caps = [min(a, b) for a, b in shapes]
                res = {}
                for name, base, sb in (('kfac-W', [torch.zeros_like(x) for x in Ws], 0),
                                       ('seedA_0bytes', [a_T * x.double() for x in W0], 0),
                                       ('seedA_8bytes', [a_T * x.double() for x in W0], 8)):
                    sv = [torch.linalg.svd(B @ (W - b) @ A, full_matrices=False) for W, b, ((A, _), (B, _)) in zip(Ws, base, met)]
                    ranks, used = RR.greedy_bytes([x[1] for x in sv], bcost, caps, budget - sb)
                    res[name] = ranks
                tot += 1
                eq += res['seedA_0bytes'] == res['kfac-W']
                w(probe='int8_seed_bytes', did=did, seed=s, ranks=res)
            print(f'  digits10 {did} seed {s}: kfac-W {res["kfac-W"]} seedA(0 B) {res["seedA_0bytes"]} '
                  f'seedA(8 B) {res["seedA_8bytes"]}')
    print(f'  seedA with 0 seed bytes has the same ranks as kfac-W in {eq}/{tot} nets')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
