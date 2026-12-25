"""Review T4cd round 1: a third faithful implementation of the stage-2 selections that decide the T4c and T4d picks:
the builder's own stacked code (imported), but with one 5-net stack per tuning seed (the 5 optimiser settings of that
seed) instead of one 15-net stack per variant. Only the float rounding differs (t3_stack: each net gets exactly its own
gradient and update). Val only, tuning seeds 100-102.

Usage (from this folder):
  alt_stack.py c add,mlp,lin,rep     T4c stage 2 (20,000 steps, checkpoint 5,000)
  alt_stack.py d mlp_23_T6,lin_23_T6  T4d stage 2
Rows: verify/T4cd_r1/alt_stack_<c|d>.jsonl
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vrec as V  # noqa: E402
from tcommon import C  # noqa: E402
import t3_extrap as E  # noqa: E402
import t4cd_lib as LB  # noqa: E402
import t4cd_extrap as X  # noqa: E402
import t4cd_hard as H  # noqa: E402

CODE = X.CODE + H.CODE + [os.path.abspath(__file__), os.path.join(HERE, 'vrec.py')]


def log(m):
    print(time.strftime('%H:%M:%S'), m, flush=True)


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    part, items = argv[1], argv[2].split(',')
    rec = V.VRec(f'alt_stack_{part}', CODE)
    if part == 'c':
        data = X.Data()
        for v in items:
            for s in LB.TUNE:
                metas = [X.meta('s2-alt', v, 2, 3, stage='s2', opt=o, lr=lr, seed=s) for o, lr in LB.OPT_GRID]
                mods = [E.make_loop(v, 2, 3, 3, s, 50) for _ in LB.OPT_GRID]
                t0 = time.time()
                X.run_stack(rec, metas, mods, [o for o, _ in LB.OPT_GRID], [lr for _, lr in LB.OPT_GRID], data,
                            max(LB.STEPS_GRID), LB.STEPS_GRID, read_test=False)
                log(f'c {v} s{s} {time.time() - t0:.0f}s')
    else:
        tasks = H.Tasks()
        for cfg in items:
            v = cfg.split('_')[0]
            for s in LB.TUNE:
                metas = [H.meta_loop(v, stage='s2', opt=o, lr=lr, seed=s, protocol='s2-alt') for o, lr in LB.OPT_GRID]
                mods = [H.make_loop(v, s) for _ in LB.OPT_GRID]
                t0 = time.time()
                H.run_stack(rec, metas, mods, [o for o, _ in LB.OPT_GRID], [lr for _, lr in LB.OPT_GRID],
                            [(H.KK, s)] * len(mods), tasks, max(LB.STEPS_GRID), LB.STEPS_GRID, read_test=False)
                log(f'd {cfg} s{s} {time.time() - t0:.0f}s')
    log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
