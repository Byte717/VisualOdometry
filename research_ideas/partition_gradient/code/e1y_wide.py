"""E1y (EXPLORATORY, not pre-registered): is the routing gain in the cap regime just K x parameters?

`route` keeps K = 4 specialists (K x the base model's parameters). Here one plain model with about
K x the cap model's parameters is trained with the cap recipe (4000 steps, lr 0.05, batch 64) and then
given the dp budget (500 steps at batch 256, LR from the E1 grid picked on val with tuning seeds 100-102).
Final seeds 0-9: val and test read once per (method, seed). Compared (paired by seed) with the E1
route arm picked for H1.3 (results/e1_final.jsonl).

Usage (from code/): python e1y_wide.py
"""
import numpy as np
import torch

import common as C
import e1_lib as L
import e1_run as E


def n_params_arch(d_in, widths):
    dims = [d_in] + list(widths) + [1]
    return sum(a * b + b for a, b in zip(dims[:-1], dims[1:]))


def wide_width(task, d_in, cw):
    target = L.K * n_params_arch(d_in, L.arch(task, 'cap', cw))
    return min(range(1, 200), key=lambda w: abs(n_params_arch(d_in, L.arch(task, 'cap', w)) - target)), target


def run(task, seed, w, lrs, want_test):
    D = C.TASKS[task](seed)
    m = C.MLP(D['d_in'], L.arch(task, 'cap', w), 1, seed=seed)
    b = C.Batches(len(D['Xtr']), 64, seed)
    C.sgd_steps(m, D['Xtr'], D['ytr'], 1, b, 4000, 0.05)
    th = L.model_params(m)
    g = [{'p': 'full', 'merge': 'none', 'lam': None, 'lr': lr, 'masked': False} for lr in lrs]
    nd, _, _ = L.run_engine(th, D['Xtr'], D['ytr'], {'full': [torch.arange(len(D['Xtr']))]}, g, 1, L.K * L.BS, L.T,
                            None, E.gen_for(task, 'cap-wide', seed, 'dp'))
    mods = [p[:, 0] for p in nd]
    va, _ = L.metrics(L.bank_logits(mods, D['Xva']), D['yva'])
    out = {'base_val': C.evaluate(m, D['Xva'], D['yva'], 1)[0], 'val': va}
    if want_test:
        out['base_test'] = C.evaluate(m, D['Xte'], D['yte'], 1)[0]
        out['test'] = L.metrics(L.bank_logits(mods, D['Xte']), D['yte'])[0]
    return out


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    rec = C.Recorder('e1y_wide', [__file__] + E.code_paths())
    fin = {}
    for r in C.read_jsonl('e1_final'):
        fin[(r['task'], r['regime'], r['arm'], r['seed'])] = r
    picks = {}
    for r in C.read_jsonl('e1_select'):
        if r['kind'] == 'picks':
            picks[(r['task'], r['regime'])] = r['picks']
    for task in E.TASKS:
        cw = E.cap_width(task)
        d_in = C.TASKS[task](0)['d_in']
        w, target = wide_width(task, d_in, cw)
        npar = n_params_arch(d_in, L.arch(task, 'cap', w))
        # tune dp LR for the wide model on tuning seeds (val)
        tv = np.mean([run(task, s, w, L.LRS, False)['val'] for s in E.TUNE_SEEDS], 0)
        lr = L.LRS[int(np.argmax(tv))]
        rec.write(kind='tune', task=task, cap_width=cw, wide_width=w, params=npar, target_params=target,
                  tune_val={str(a): float(b) for a, b in zip(L.LRS, tv)}, lr=lr)
        route_arm = picks[(task, 'cap')]['H1.3_route']
        d_route, d_dp, rows = [], [], []
        for s in E.FINAL_SEEDS:
            o = run(task, s, w, [lr], True)
            rt = fin[(task, 'cap', route_arm, s)]['test_acc']
            dp = fin[(task, 'cap', 'dp', s)]['test_acc']
            rec.write(kind='final', task=task, seed=s, wide_width=w, params=npar, lr=lr, val_acc=float(o['val'][0]),
                      test_acc=float(o['test'][0]), wide_base_val=o['base_val'], wide_base_test=o['base_test'],
                      route_arm=route_arm, route_test=rt, small_dp_test=dp)
            d_route.append(100 * (rt - o['test'][0]))
            d_dp.append(100 * (o['test'][0] - dp))
            rows.append(o['test'][0])
        ci_r = C.paired_ci(d_route)
        ci_d = C.paired_ci(d_dp)
        rec.write(kind='summary', task=task, wide_width=w, params=npar, lr=lr, wide_test_mean=float(np.mean(rows)),
                  route_minus_wide=ci_r, wide_minus_small_dp=ci_d)
        print(task, 'cap width', cw, 'wide width', w, 'params', npar, 'target', target, 'lr', lr,
              'wide test', round(100 * float(np.mean(rows)), 2),
              'route - wide', {k: round(v, 2) for k, v in ci_r.items() if k in ('mean', 'lo', 'hi')},
              'wide - small dp', {k: round(v, 2) for k, v in ci_d.items() if k in ('mean', 'lo', 'hi')}, flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
