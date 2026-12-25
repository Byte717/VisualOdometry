"""T3 item 1, EXPLORATORY sensitivity arm (not pre-registered): how much did the 5000-step stage 1 cost?

The pre-registered stage 1 runs at Adam 0.001 / 20,000 steps. It was started that way and stopped after 4
configurations (the 4 with the most MACs: mlp_15_T5, mlp_25_T5, lin_15_T5, mlp_14_T5) because it was too
slow; the whole stage 1 was then run at 5,000 steps (allowed fallback). This script takes, per K, the best
of those 4 configurations at 20,000 steps by mean val over the tuning seeds (ties -> fewer MACs), runs the
same stage-2 grid and the final seeds 0-9, and records arm 'sc-loop-alt' in results/t3_pointer_alt.jsonl.
Its parameter-matched control (5 + round(path / (w^2 + w)) = 7 hidden layers for every mlp configuration)
is the same network as the primary sc-plain-param, so the analysis pairs it with those final runs.
The subset of 4 is not a random sample (they are the 4 most expensive configurations): this is a
sensitivity check, not a selection that replaces the primary one.

Usage (from code/): t3_pointer_alt.py --Ks 3,4,2
"""
import argparse
import os
import time

import numpy as np

import tcommon as T
from tcommon import C
import t3_stack as S
import t3_pointer as TP

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = TP.CODE + [os.path.abspath(__file__)]
REC = 't3_pointer_alt'
W = 64


def pick_20k(K):
    rows = [r for r in T.read_jsonl('t3_pointer') if r.get('stage') == 's1' and r['width'] == W
            and r['K'] == K and r['steps'] == 20000 and 'error' not in r]
    by = {}
    for r in rows:
        by.setdefault(r['cfg'], {})[r['seed']] = r
    tab = sorted(((np.mean([d[s]['val'] for s in TP.TUNE]), -d[TP.TUNE[0]]['macs'], c) for c, d in by.items()
                  if len(d) == len(TP.TUNE)), reverse=True)
    return TP.parse_cfg(tab[0][2]), float(tab[0][0]), len(tab)


def done(stage):
    p = os.path.join(T.RESULTS, f'{REC}.jsonl')
    if not os.path.exists(p):
        return set()
    return {(r['K'], r['opt'], r['lr'], r['steps'], r['seed']) for r in T.read_jsonl(REC)
            if r.get('stage') == stage and 'error' not in r}


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--Ks', default='3,4,2')
    a = ap.parse_args(list(argv[1:]))
    C.setup(1)
    rec = T.Recorder(REC, CODE)
    tasks = TP.Tasks()
    d_in = tasks(2, TP.TUNE[0])['d_in']
    for K in [int(k) for k in a.Ks.split(',')]:
        cfg, mv, n = pick_20k(K)
        TP.log(f'alt K {K}: best of {n} configs at 20000 steps: {TP.cfg_id(cfg)} (mean val {mv:.4f})')
        v, i, j, TT = cfg
        meta0 = dict(item='pointer', arm='sc-loop-alt', width=W, K=K, task=f'pointer_n6_K{K}', cfg=TP.cfg_id(cfg),
                     variant=v, i=i, j=j, T=TT, p=S.p_of(v), depth=TP.L, s1_steps=20000, s1_subset=n,
                     s1_val=mv, plain_param_depth=TP.arm_depth('sc-plain-param', cfg, W, d_in))
        dn = done('s2')
        keys, metas, kinds, lrs, mods = [], [], [], [], []
        for o, lr in TP.OPT_GRID:
            for s in TP.TUNE:
                if all((K, o, lr, st, s) in dn for st in TP.STEPS_GRID):
                    continue
                keys.append((K, s)); kinds.append(o); lrs.append(lr)
                metas.append(dict(meta0, stage='s2', opt=o, lr=lr, seed=s))
                mods.append(TP.make_loop(cfg, W, s, d_in))
        if mods:
            t0 = time.time()
            TP.run_stack(rec, metas, mods, kinds, lrs, keys, tasks, max(TP.STEPS_GRID), TP.STEPS_GRID, False)
            TP.log(f'  alt stage 2 K {K} done in {time.time() - t0:.0f}s')
        rows = [r for r in T.read_jsonl(REC) if r.get('stage') == 's2' and r['K'] == K and 'error' not in r]
        by = {}
        for r in rows:
            by.setdefault((r['opt'], r['lr'], r['steps']), {})[r['seed']] = r['val']
        cand = sorted(((np.mean(list(d.values())), -k[2], -gi, k) for gi, (k, d) in enumerate(
            sorted(by.items(), key=lambda kv: (TP.OPT_GRID.index((kv[0][0], kv[0][1])), kv[0][2])))
            if len(d) == len(TP.TUNE)), reverse=True)
        o, lr, st = cand[0][3]
        TP.log(f'  alt final K {K}: {o} lr {lr} steps {st} (tuning val {cand[0][0]:.4f})')
        dn = done('final')
        seeds = [s for s in TP.FINAL if (K, o, lr, st, s) not in dn]
        if seeds:
            metas = [dict(meta0, stage='final', opt=o, lr=lr, seed=s, tuning_val=float(cand[0][0])) for s in seeds]
            mods = [TP.make_loop(cfg, W, s, d_in) for s in seeds]
            t0 = time.time()
            TP.run_stack(rec, metas, mods, [o] * len(seeds), [lr] * len(seeds), [(K, s) for s in seeds], tasks,
                         st, [st], True)
            TP.log(f'  alt final K {K} done in {time.time() - t0:.0f}s')
    TP.log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
