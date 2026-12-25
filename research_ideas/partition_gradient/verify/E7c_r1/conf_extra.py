"""Reviewer E7c round 1, extra checks (exploratory, not pre-registered):
  sd     small-dense on digits10 beta 0.1 at the pick it would get on the LoRA grid (lr 0.03 / 4000 steps, computed
         from the builder's small-dense-ext tuning rows), finals 0-9: does deviation 3 (E7b's grid for small-dense)
         change HC2 on digits10?
  fresh  HC1 on fresh seeds 10-19 (never used by the builder): lora-gboth and lora-u at their picked recipes, all
         three tasks, beta 0.1; plus lora-ufill (conf_budget.py) on planted and global at its pre-registered-grid pick.
Records: verify/E7c_r1/conf_extra.jsonl.
Usage: cd verify/E7c_r1 && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python conf_extra.py <sd|fresh>
"""
import json
import math
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402
import e7c_run as E  # noqa: E402
import conf_budget as CB  # noqa: E402

OUT = os.path.join(HERE, 'conf_extra.jsonl')


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    warnings.filterwarnings('ignore', message='Full backward hook is firing')
    fo = open(OUT, 'a', buffering=1)

    def w(**row):
        row['t'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        fo.write(json.dumps(row) + '\n')
        fo.flush()
        os.fsync(fo.fileno())
    if argv[1] == 'sd':
        for s in E.FINAL:
            D = C.TASKS['digits10'](s)
            m, bat, _, info = E.build('small-dense', D, s, 0.1, lr=0.03, steps=4000)
            C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], bat, 4000, 0.03)
            va, vl = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])
            te, tl = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])
            w(kind='sd_loragrid', task='digits10', beta=0.1, arm='small-dense', lr=0.03, steps=4000, seed=s, val=va,
              test=te, val_loss=vl, width=info['width'], stored=info['stored'])
            print('sd', s, round(te, 4), flush=True)
    elif argv[1] == 'fresh':
        pk = E.picks('primary')
        cb = [json.loads(l) for l in open(os.path.join(HERE, 'conf_budget.jsonl'))]
        cbp = {(r['task'], r['arm']): r['pre'][0] for r in cb if r['kind'] == 'pick'}
        plan = [(t, a, pk[(t, 0.1, a)][:2]) for t in E.TASKS for a in ('lora-u', 'lora-gboth')]
        plan += [(t, 'lora-ufill', tuple(cbp[(t, 'lora-ufill')])) for t in ('planted', 'global')]
        for task, arm, (lr, steps) in plan:
            for s in range(10, 20):
                D = C.TASKS[task](s)
                if arm == 'lora-ufill':
                    m, bat, info = CB.make(arm, D, s)
                else:
                    m, bat, _, info = E.build(arm, D, s, 0.1, lr=lr, steps=steps)
                C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], bat, steps, lr)
                va, vl = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])
                te, tl = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])
                w(kind='fresh_hc1', task=task, beta=0.1, arm=arm, lr=lr, steps=steps, seed=s, val=va, test=te,
                  val_loss=vl, diverged=not math.isfinite(vl), ranks=info['ranks'], stored=info['stored'])
            print('fresh', task, arm, (lr, steps), 'done', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
