"""Reviewer extra test X1 (T3 round 2, labelled exploratory): HT8 at K = 4 for another near-tied stage-1 configuration.

Why: the K = 4 stage-1 ranking moves with float rounding. Builder (9-net stacks): lin_23_T2 13,637 > mlp_12_T2 13,581 >
mlp_12_T5 13,552. Round-1 reviewer (6-net stacks): mlp_12_T5 13,637 > mlp_34_T2 13,594 > mlp_12_T2 13,589. Reviewer
round 2, unstacked torch.optim (indep.py): mlp_34_T2 13,621 > mlp_12_T5 13,585 > mlp_12_T2 13,563 > lin_23_T2 13,477.
The RESULT says "In no case does K = 4 WORK" from three candidates; mlp_34_T2 was never run through HT8.

What: mlp_34_T2 (path 8,320 parameters -> plain-param = plain_d7, the first run's K = 4 control, same nets / stream /
stacks) through the SPEC stage-2 grid (one 15-net stack, as t3_r1.run_stage2), then seeds 0-9 and 10-19 at its pick
(10-net stacks, as t3_r1.run_finals). The builder's code is used unchanged (t3_pointer.run_stack, t3_r1.make_net /
arm_meta). Rows: verify/T3_r2/extra_k4.jsonl.

Later (same file, same code otherwise): the configuration is an argument, to also run the builder's own stage-1 ranks 4
and 5 at K = 4 (mlp_12_T3 13,551 and mlp_23_T2 13,534; both have plain_d7 as plain-param).

Usage (from this folder): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python extra_k4.py [cfg, default mlp_34_T2]
"""
import os
import time

import numpy as np

import vrec
from vrec import T, C
import t3_pointer as TP
import t3_r1 as R

K, PROTO = 4, 's1-20k-review2'


def main(argc: int, *argv: str) -> int:
    CID = argv[1] if argc > 1 else 'mlp_34_T2'
    C.setup(1)
    rec = vrec.VRec('extra_k4', [os.path.abspath(__file__), os.path.join(vrec.HERE, 'vrec.py')] + TP.CODE
                    + [os.path.join(vrec.CODE_DIR, 't3_r1.py')])
    tasks = TP.Tasks()
    cfg = TP.parse_cfg(CID)
    assert R.arm_depth('sc-plain-param', cfg) == 7
    meta0 = R.arm_meta(PROTO, 'sc-loop', cfg, K, 20000)
    keys, metas, kinds, lrs, mods = [], [], [], [], []
    for o, lr in TP.OPT_GRID:
        for s in TP.TUNE:
            keys.append((K, s)); kinds.append(o); lrs.append(lr)
            metas.append(dict(meta0, stage='s2', opt=o, lr=lr, seed=s))
            mods.append(R.make_net('sc-loop', cfg, s))
    t0 = time.time()
    TP.run_stack(rec, metas, mods, kinds, lrs, keys, tasks, 20000, [5000, 20000], read_test=False)
    TP.log(f'stage 2 done in {time.time() - t0:.0f}s')
    rows = [r for r in vrec.mine('extra_k4') if r['stage'] == 's2' and r['cfg'] == CID]
    by = {}
    for r in rows:
        by.setdefault((r['opt'], r['lr'], r['steps']), {})[r['seed']] = int(round(r['val'] * 5000))
    cand = sorted(((sum(by[(o, lr, st)].values()), -st, -gi, o, lr, st) for gi, (o, lr) in enumerate(TP.OPT_GRID)
                   for st in TP.STEPS_GRID), reverse=True)
    tot, _, _, o, lr, st = cand[0]
    TP.log(f'stage-2 pick {o} {lr} {st} ({tot} of 15,000)')
    for stage, seeds in (('final', TP.FINAL), ('fresh', list(range(10, 20)))):
        metas = [dict(meta0, stage=stage, opt=o, lr=lr, seed=s, tuning_val=tot / 15000) for s in seeds]
        mods = [R.make_net('sc-loop', cfg, s) for s in seeds]
        t0 = time.time()
        TP.run_stack(rec, metas, mods, [o] * 10, [lr] * 10, [(K, s) for s in seeds], tasks, st, [st], read_test=True)
        TP.log(f'{stage} done in {time.time() - t0:.0f}s')
    TP.log('finished')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
