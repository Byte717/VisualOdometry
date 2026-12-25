"""T3 repair round 1, blocking issue B1: the SPEC's own stage 1 for pointer chasing (SPEC T3.1).

SPEC: sc-loop stage 1 at Adam 0.001 / 20,000 steps, all 128 configurations (rep, add, lin, mlp x their
pairs x T in {2, 3, 4, 5}), tuning seeds 100-102, K in {2, 3, 4}, width 64, val only. The first T3 run cut
this to 5,000 steps (RESULT_T3 deviation 1); the reviewer showed that the cut changed the pick at K = 3
and K = 4. This script runs the stage 1 exactly as `t3_pointer.stage1` does (same configuration order and
sharding, the same 9-net stacks of keys (K, seed) for K in (2, 3, 4) x seeds (100, 101, 102), the same
`t3_pointer.run_stack`, `make_loop`, training stream 70_000 + seed), with checkpoints at 5,000 and 20,000
steps. The only differences: rows go to results/t3_pointer_r1_s1.jsonl, and the 4 configurations that the
first run already finished at 20,000 steps are run again (their rows must be bit-identical to the old
ones, and the 5,000-step rows bit-identical to the old 5,000-step stage 1; t3_analyze.py checks both).

Usage (from code/): t3_r1_stage1.py --shard 0 --nshards 2
"""
import argparse
import os
import time

import tcommon as T
from tcommon import C
import t3_stack as S
import t3_pointer as TP

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = TP.CODE + [os.path.abspath(__file__)]
REC = 't3_pointer_r1_s1'
W = 64
STEPS = 20000
KS = (2, 3, 4)


def done_keys():
    p = os.path.join(T.RESULTS, f'{REC}.jsonl')
    if not os.path.exists(p):
        return set()
    return {(r['K'], r['cfg'], r['seed']) for r in T.read_jsonl(REC)
            if r.get('stage') == 's1' and r['steps'] == STEPS and 'error' not in r}


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=2)
    a = ap.parse_args(list(argv[1:]))
    C.setup(1)
    rec = T.Recorder(REC, CODE)
    tasks = TP.Tasks()
    d_in = tasks(2, TP.TUNE[0])['d_in']
    cfgs = sorted(TP.configs(), key=lambda c: -TP.make_loop(c, W, 0, d_in).macs())   # as t3_pointer.stage1
    mine = cfgs[a.shard::a.nshards]
    done = done_keys()
    TP.log(f'r1 stage1 width {W} steps {STEPS} shard {a.shard}/{a.nshards}: {len(mine)} configs')
    for n, cfg in enumerate(mine):
        cid = TP.cfg_id(cfg)
        keys = [(K, s) for K in KS for s in TP.TUNE]
        if all((K, cid, s) in done for K, s in keys):
            continue
        t0 = time.time()
        mods = [TP.make_loop(cfg, W, s, d_in) for K, s in keys]
        v, i, j, TT = cfg
        metas = [dict(item='pointer', stage='s1', arm='sc-loop', width=W, K=K, cfg=cid, variant=v, i=i, j=j,
                      T=TT, p=S.p_of(v), depth=TP.L, opt='adam', lr=0.001, seed=s, task=f'pointer_n6_K{K}',
                      repair='r1') for K, s in keys]
        TP.run_stack(rec, metas, mods, ['adam'] * len(keys), [0.001] * len(keys), keys, tasks, STEPS,
                     [5000, STEPS], read_test=False)
        TP.log(f'[{n + 1}/{len(mine)}] {cid} done in {time.time() - t0:.0f}s')
    TP.log('r1 stage1 finished')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
