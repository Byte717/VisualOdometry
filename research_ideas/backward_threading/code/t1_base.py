"""T1 base nets (SPEC.md T1 and section 0). Usage:
  t1_base.py tune  <worker> <n_workers>   recipe grid on the tuning seeds (val only) where no E6a pick exists,
                                          and the tuning-seed bases of the E6a recipes
  t1_base.py pick                         write one pick row per (arch, task) (single process)
  t1_base.py final <worker> <n_workers>   bases for the final seeds 0-9 (val and test)
  t1_base.py fresh <worker> <n_workers> [arch ...]   bases for fresh seeds 10-19

A base net for seed s: init seed s, data C.TASKS[task](s), minibatch stream C.Batches(n, 64, s), SGD
momentum 0.9. Steps 2000 and 4000 of one lr share one run (the 2000-step net is the 4000-step run's prefix,
saved at step 2000). Every net is cached in results/t1_nets/ and recorded in results/t1_base.jsonl.
"""
import os
import time

import numpy as np
import torch

import tcommon as T
from tcommon import C
import t1_lib as L

SCRIPT = 't1_base.py'


def train_and_save(rec, kind, arch, task, seed, lr, steps_list, read_test, extra=None):
    D = L.data(task, seed)
    m = L.make_base(arch, D, seed)
    os.makedirs(L.NETS, exist_ok=True)
    batches, opt, done, t0 = None, None, 0, time.time()
    diverged = False
    for st in sorted(steps_list):
        res = L.train(m, D, seed, st - done, lr, batches=batches, opt=opt)
        batches, opt, done = res['batches'], res['opt'], st
        diverged = diverged or res['diverged']
        torch.save(m.state_dict(), L.base_file(arch, task, seed, lr, st))
        va, fva = L.evaluate(m, D['Xva'], D['yva'], D['n_out'])
        row = dict(kind=kind, arch=arch, task=task, seed=seed, lr=lr, steps=st, val=va, finite_val=fva,
                   diverged=diverged, params=L.n_params(m), macs=T.plain_macs(m),
                   train_macs=3 * T.plain_macs(m) * L.BS * st, train_s=round(time.time() - t0, 2))
        if read_test:
            row['test'], row['finite_test'] = L.evaluate(m, D['Xte'], D['yte'], D['n_out'])
        if extra:
            row.update(extra)
        rec.write(**row)
        print(kind, arch, task, seed, lr, st, round(va, 4), flush=True)


def tune_items():
    e6a = L.e6a_recipes()
    items = []
    for arch in L.ARCHS:
        for task in L.TASKS:
            if arch == 'mlp64' and task in e6a:
                lr, st = e6a[task]
                items += [('tune-e6a', arch, task, s, lr, [st]) for s in L.TUNE]
            else:
                items += [('tune', arch, task, s, lr, [2000, 4000]) for lr in (0.01, 0.03, 0.1) for s in L.TUNE]
    return items


def done(rows, kind, arch, task, seed, lr, steps_list):
    have = {(r['kind'], r['arch'], r['task'], r.get('seed'), r['lr'], r['steps']) for r in rows}
    return all((kind, arch, task, seed, lr, st) in have for st in steps_list)


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    mode = argv[1]
    rec = T.Recorder('t1_base', L.code_paths(SCRIPT))
    rows = L.read_rows('t1_base')
    if mode == 'tune':
        w, n = int(argv[2]), int(argv[3])
        for k, (kind, arch, task, s, lr, sl) in enumerate(tune_items()):
            if k % n != w or done(rows, kind, arch, task, s, lr, sl):
                continue
            train_and_save(rec, kind, arch, task, s, lr, sl, read_test=False)
        print('EXIT tune 0', flush=True)
        return 0
    if mode == 'pick':
        e6a = L.e6a_recipes()
        if any(r.get('kind') == 'pick' for r in rows):
            print('picks already written', flush=True)
            return 0
        for arch in L.ARCHS:
            for task in L.TASKS:
                if arch == 'mlp64' and task in e6a:
                    lr, st = e6a[task]
                    rec.write(kind='pick', arch=arch, task=task, lr=lr, steps=st, source='E6a picked_recipes()')
                    print('pick', arch, task, lr, st, 'E6a', flush=True)
                    continue
                groups = {}
                for r in rows:
                    if r.get('kind') == 'tune' and r['arch'] == arch and r['task'] == task:
                        groups.setdefault((r['lr'], r['steps']), {})[r['seed']] = r['val']
                assert all(len(groups.get(g, {})) == len(L.TUNE) for g in L.BASE_GRID), (arch, task)
                (lr, st), mean = L.pick_best({k: list(v.values()) for k, v in groups.items()},
                                             lambda k: k[1], lambda k: k[0])
                rec.write(kind='pick', arch=arch, task=task, lr=lr, steps=st, mean_val=mean,
                          source='t1 tuning seeds 100-102, ties to fewer steps then smaller lr',
                          grid={f'{a}/{b}': float(np.mean(list(v.values()))) for (a, b), v in groups.items()})
                print('pick', arch, task, lr, st, round(mean, 4), flush=True)
        print('EXIT pick 0', flush=True)
        return 0
    if mode in ('final', 'fresh'):
        w, n = int(argv[2]), int(argv[3])
        archs = list(argv[4:]) or L.ARCHS
        seeds = L.FINAL if mode == 'final' else L.FRESH
        rec_ = L.base_recipes()
        e6a_rows = {}
        pg = os.path.join(os.path.dirname(T.PG_CODE), 'results', 'e6_lead_a.jsonl')
        for r in C.read_jsonl('e6_lead_a') if os.path.exists(pg) else []:
            if r.get('kind') == 'full':
                e6a_rows[(r['task'], r['seed'])] = r
        items = [(a, t, s) for a in archs for t in L.TASKS for s in seeds]
        for k, (arch, task, s) in enumerate(items):
            lr, st = rec_[(arch, task)]
            if k % n != w or done(rows, mode, arch, task, s, lr, [st]):
                continue
            extra = None
            if arch == 'mlp64' and (task, s) in e6a_rows:
                e = e6a_rows[(task, s)]
                extra = dict(e6a_val=e['val'], e6a_test=e['test'], e6a_lr=e['lr'], e6a_steps=e['steps'])
            train_and_save(rec, mode, arch, task, s, lr, [st], read_test=True, extra=extra)
        print(f'EXIT {mode} 0', flush=True)
        return 0
    raise SystemExit(f'unknown mode {mode}')


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
