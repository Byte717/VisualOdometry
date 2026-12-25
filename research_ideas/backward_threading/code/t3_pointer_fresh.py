"""T3 item 1, CONFIRMATION on fresh seeds 10-19 (not part of the pre-registered primary table).

SPEC 'What would change the conclusions': anything that WORKS on the standard tasks is checked on fresh
seeds 10-19. The pointer task is the positive control, not a standard task, but HT8 at K = 3 is the only
WORKS of the primary and its margin is small, so the same check is applied. Configurations, optimisers and
step counts are exactly the ones picked for the primary final runs (read from results/t3_pointer.jsonl);
nothing is re-selected. Seeds 10-19 give new val / test sets (pointer_task seeds) and new training streams
(70_000 + s). Rows: results/t3_pointer_fresh.jsonl.

Usage (from code/): t3_pointer_fresh.py --Ks 3,4
"""
import argparse
import os
import time

import tcommon as T
from tcommon import C
import t3_pointer as TP

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = TP.CODE + [os.path.abspath(__file__)]
REC = 't3_pointer_fresh'
FRESH = list(range(10, 20))
W = 64


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--Ks', default='3,4')
    a = ap.parse_args(list(argv[1:]))
    C.setup(1)
    rec = T.Recorder(REC, CODE)
    tasks = TP.Tasks()
    d_in = tasks(2, TP.TUNE[0])['d_in']
    p = os.path.join(T.RESULTS, f'{REC}.jsonl')
    done = set()
    if os.path.exists(p):
        done = {(r['K'], r['arm'], r['seed']) for r in T.read_jsonl(REC) if 'error' not in r}
    for K in [int(k) for k in a.Ks.split(',')]:
        cfg, _, _ = TP.pick_s1(W, K, 5000)
        for arm in TP.ARMS:
            o, lr, st, mv = TP.pick_s2(W, K, arm, TP.cfg_id(cfg))
            meta0 = TP.arm_meta(arm, cfg, W, d_in, K, W, 5000)
            seeds = [s for s in FRESH if (K, arm, s) not in done]
            if not seeds:
                continue
            TP.log(f'fresh K {K} {arm} {meta0["cfg"]}: {o} lr {lr} steps {st}')
            metas = [dict(meta0, stage='fresh', opt=o, lr=lr, seed=s, tuning_val=mv) for s in seeds]
            mods = [TP.make_net(arm, cfg, W, s, d_in) for s in seeds]
            t0 = time.time()
            TP.run_stack(rec, metas, mods, [o] * len(seeds), [lr] * len(seeds), [(K, s) for s in seeds], tasks,
                         st, [st], True)
            TP.log(f'  done in {time.time() - t0:.0f}s')
    TP.log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
