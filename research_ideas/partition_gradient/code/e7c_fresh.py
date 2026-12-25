"""E7c exploratory (not pre-registered): the one HC2 cell that WORKS (global, beta 0.1: warm-proj - small-dense)
repeated on fresh seeds 10-19, which played no part in any pick or in the design. Recipes are the ones picked on
val with tuning seeds 100-102 (e7c_run.picks). Records: results/e7c_fresh.jsonl.
Usage (from code/): e7c_fresh.py
"""
import math
import os
import time
import warnings

import common as C
from e7c_run import build, check_budget, finite, picks

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_PATHS = [os.path.join(HERE, f) for f in ('e7c_fresh.py', 'e7c_run.py', 'common.py', 'e6c_kfac.py', 'e6d_alloc.py')]
FRESH = list(range(10, 20))
CELLS = [('global', 0.1, 'warm-proj'), ('global', 0.1, 'small-dense')]


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    warnings.filterwarnings('ignore', message='Full backward hook is firing')
    rec = C.Recorder('e7c_fresh', CODE_PATHS)
    pk = picks('primary')
    for task, beta, arm in CELLS:
        lr, steps, tv = pk[(task, beta, arm)]
        for s in FRESH:
            D = C.TASKS[task](s)
            t0 = time.time()
            base = dict(kind='fresh', task=task, beta=beta, arm=arm, lr=lr, steps=steps, tune_val=tv, seed=s)
            try:
                model, bat, nsteps, info = build(arm, D, s, beta, lr=lr, steps=steps)
                check_budget(info)
                C.sgd_steps(model, D['Xtr'], D['ytr'], D['n_out'], bat, nsteps, lr)
                va, vl = C.evaluate(model, D['Xva'], D['yva'], D['n_out'])
                te, tl = C.evaluate(model, D['Xte'], D['yte'], D['n_out'])
                rec.write(**base, val=va, val_loss=vl, test=te, test_loss=tl,
                          diverged=not (math.isfinite(vl) and finite(model)), wall_s=round(time.time() - t0, 2), **info)
            except Exception as e:
                rec.write(**base, val=None, test=None, error=f'{type(e).__name__}: {e}')
        print(task, beta, arm, 'fresh done', (lr, steps), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
