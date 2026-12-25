"""Reviewer extra test X1 (labelled; the SPEC's own stage 1, which the builder cut): T3.1 stage 1 at the
pre-registered budget Adam 0.001 / 20,000 steps, width 64, K in {3, 4}, all 128 configurations, tuning
seeds 100-102, val only. The builder's training code is used unchanged (t3_pointer.run_stack, make_loop,
batch stream 70_000 + s), so rows are comparable with the builder's stage-1 / stage-2 rows. Checkpoints at
5,000 and 20,000 steps (the 5,000-step rows double as a reproduction check of the builder's stage 1).

Why: RESULT_T3 deviation 1 ran stage 1 at 5,000 steps. The builder's own stage-2 rows give mlp_12_T2 at
Adam 0.001 / 20,000 steps mean val 99.29 (K = 3), below mlp_14_T5 (99.32) from the stopped 20k stage 1, so
the pre-registered stage 1 would not have picked mlp_12_T2 at K = 3.

Usage (from this folder): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python s1_20k.py --shard 0 --nshards 2
Configurations are ordered by the builder's 5,000-step mean val at K = 3 (best first) and dealt round-robin to
shards, so early rows cover the most likely picks. Restart-safe (finished configurations are skipped).
"""
import argparse
import os
import time

import numpy as np

import vrec
from vrec import T, C
import t3_pointer as TP

W, KS, STEPS = 64, (3, 4), 20000


def order():
    rows = [r for r in vrec.builder('t3_pointer') if r.get('stage') == 's1' and r['width'] == W
            and r['K'] == 3 and r['steps'] == 5000]
    by = {}
    for r in rows:
        by.setdefault(r['cfg'], []).append(r['val'])
    cfgs = [TP.cfg_id(c) for c in TP.configs()]
    return sorted(cfgs, key=lambda c: (-np.mean(by[c]), c))


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0, help='stop after this many configurations (timing test)')
    a = ap.parse_args(list(argv[1:]))
    C.setup(1)
    name = f's1_20k_shard{a.shard}'
    rec = vrec.VRec(name, [os.path.abspath(__file__), os.path.join(vrec.HERE, 'vrec.py')] + TP.CODE)
    done = {(r['cfg'], r['K'], r['seed']) for r in vrec.mine(name) if r['steps'] == STEPS and 'error' not in r}
    tasks = TP.Tasks()
    d_in = tasks(3, TP.TUNE[0])['d_in']
    mine = order()[a.shard::a.nshards]
    TP.log(f'stage 1 at {STEPS} steps, K {KS}, shard {a.shard}/{a.nshards}: {len(mine)} configs')
    n_run = 0
    for n, cid in enumerate(mine):
        keys = [(K, s) for K in KS for s in TP.TUNE]
        if all((cid, K, s) in done for K, s in keys):
            continue
        cfg = TP.parse_cfg(cid)
        v, i, j, TT = cfg
        t0 = time.time()
        mods = [TP.make_loop(cfg, W, s, d_in) for K, s in keys]
        metas = [dict(item='pointer', stage='s1-20k-review', arm='sc-loop', width=W, K=K, cfg=cid, variant=v, i=i,
                      j=j, T=TT, p=TP.S.p_of(v), depth=TP.L, opt='adam', lr=0.001, seed=s, task=f'pointer_n6_K{K}')
                 for K, s in keys]
        TP.run_stack(rec, metas, mods, ['adam'] * len(keys), [0.001] * len(keys), keys, tasks, STEPS,
                     [5000, STEPS], read_test=False)
        TP.log(f'[{n + 1}/{len(mine)}] {cid} done in {time.time() - t0:.0f}s')
        n_run += 1
        if a.limit and n_run >= a.limit:
            break
    TP.log('finished')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
