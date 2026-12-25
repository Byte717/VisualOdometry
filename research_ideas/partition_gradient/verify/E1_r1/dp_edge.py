"""Reviewer diagnostic (E1 round 1): is the dp baseline under-tuned at the UPPER edge of the LR grid?

In digits2 (under and cap) dp picked lr = 0.3, the largest grid value, and its tuning-seed val accuracy
rises monotonically with lr. E1x only extended the grid downwards. Here dp is re-run with
lr in {0.1, 0.3, 0.6, 1.0, 1.5} (each lr in its own engine call, so every lr sees the SAME minibatch
sequence as the builder's dp run with that seed and phase key). Tuning seeds 100-102: val only, lr picked
by val mean (ties: lower val loss). Final seeds 0-9: val + test once per (lr, seed); the lr=0.3 final run
must reproduce the builder's e1_final dp row bit-for-bit (same generator key, one group per call).
Then the builder's H1.1 / H1.3 picks for the cell are compared with dp at the val-picked lr (paired, test).

Usage (from code/, PYTHONPATH=code): python ../verify/E1_r1/dp_edge.py <task> <regime>
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'code'))
import common as C  # noqa: E402
import e1_lib as L  # noqa: E402
import e1_run as E  # noqa: E402

LRS = (0.1, 0.3, 0.6, 1.0, 1.5)


_BASE = {}


def dp_run(task, regime, seed, phase, lr):
    if (task, regime, seed) not in _BASE:
        cw = E.cap_width(task) if regime == 'cap' else None
        D, model, _ = L.make_base(task, regime, seed, cw)
        _BASE[(task, regime, seed)] = (D, L.model_params(model))
    D, th = _BASE[(task, regime, seed)]
    g = [{'p': 'full', 'merge': 'none', 'lam': None, 'lr': lr, 'masked': False}]
    nd, _, _ = L.run_engine(th, D['Xtr'], D['ytr'], {'full': [torch.arange(len(D['Xtr']))]}, g, 1, L.K * L.BS,
                            L.T, None, E.gen_for(task, regime, seed, phase, 'dp'))
    mods = [p[:, 0] for p in nd]
    va, vl = L.metrics(L.bank_logits(mods, D['Xva']), D['yva'])
    out = {'val_acc': float(va[0]), 'val_loss': float(vl[0])}
    if phase == 'final':
        ta, tl = L.metrics(L.bank_logits(mods, D['Xte']), D['yte'])
        out.update(test_acc=float(ta[0]), test_loss=float(tl[0]))
    return out


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    task, regime = argv[1], argv[2]
    rec = C.Recorder('verify_E1_r1_dpedge', [__file__] + E.code_paths())
    tv = {}
    for lr in LRS:
        rows = [dp_run(task, regime, s, 'tune', lr) for s in E.TUNE_SEEDS]
        tv[lr] = (float(np.mean([r['val_acc'] for r in rows])), float(np.mean([r['val_loss'] for r in rows])))
        rec.write(kind='tune', task=task, regime=regime, lr=lr, val_acc=tv[lr][0], val_loss=tv[lr][1],
                  per_seed=[r['val_acc'] for r in rows])
        print('tune', task, regime, lr, tv[lr], flush=True)
    best = max(LRS, key=lambda a: (tv[a][0], -tv[a][1]))
    rec.write(kind='pick', task=task, regime=regime, lr=best, tune_val={str(a): tv[a][0] for a in LRS})
    print('picked dp lr', best, flush=True)
    fin = {}
    for r in C.read_jsonl('e1_final'):
        if r['task'] == task and r['regime'] == regime:
            fin[(r['arm'], r['seed'])] = r
    picks = [r for r in C.read_jsonl('e1_select') if r['kind'] == 'picks' and r['task'] == task and r['regime'] == regime][-1]['picks']
    lrs_final = sorted({0.3, best})
    res = {lr: [] for lr in lrs_final}
    for s in E.FINAL_SEEDS:
        for lr in lrs_final:
            o = dp_run(task, regime, s, 'final', lr)
            b = fin[('dp', s)]
            o['same_as_builder_dp'] = bool(lr == b['lr'] and o['test_acc'] == b['test_acc'] and o['val_loss'] == b['val_loss'])
            rec.write(kind='final', task=task, regime=regime, seed=s, lr=lr, **o)
            res[lr].append(o)
            print('final', s, lr, o, flush=True)
    seeds = list(E.FINAL_SEEDS)
    for lr in lrs_final:
        dpt = np.array([o['test_acc'] for o in res[lr]])
        for h in ('H1.1', 'H1.3_route', 'H1.3_softmix'):
            a = picks[h]
            at = np.array([fin[(a, s)]['test_acc'] for s in seeds])
            ci = C.paired_ci(100 * (at - dpt))
            rec.write(kind='compare', task=task, regime=regime, dp_lr=lr, hyp=h, arm=a, ci=ci)
            print(f'{h} {a} - dp@{lr}: {ci["mean"]:+.2f} [{ci["lo"]:+.2f}, {ci["hi"]:+.2f}] W/L {ci["wins"]}/{ci["losses"]}', flush=True)
        print(f'dp@{lr} test mean {100 * dpt.mean():.2f}; reproduces builder dp: '
              f'{sum(o["same_as_builder_dp"] for o in res[lr])}/{len(seeds)}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
