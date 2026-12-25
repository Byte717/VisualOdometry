"""Reviewer E8a r1, exploratory (not a SPEC item): the AdamW lr picks sit at the edge of the SPEC grid
{3e-4, 1e-3, 3e-3}. Train one step beyond each edge at lambda 0 (digits10 and global: 1e-2; planted: 1e-4), tuning
seeds 100-102, dense val only. If the outside lr beats the picked lr on mean val, also train final seeds 0-9 at it
and recompute HE5 (Adv_SGD - Adv_Adam, rho 0.1 greedy, seed vs kfac-W), clearly labelled exploratory.
Uses my rerun.py implementation (bit-identical to the builder's on all 534 E8a nets).
Writes verify/E8a_r1/adam_edge.jsonl.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'code'))
import common as C  # noqa: E402
import rerun as RR  # noqa: E402

OUTSIDE = {'digits10': 1e-2, 'planted': 1e-4, 'global': 1e-2}
PICKED_VAL = {'digits10': 0.9601, 'planted': 0.8788, 'global': 0.8644}


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    fo = open(os.path.join(HERE, 'adam_edge.jsonl'), 'a', buffering=1)
    sgd = {}
    for f in ('e8a_sgd_a.jsonl', 'e8a_sgd_b.jsonl'):
        for r in map(json.loads, open(os.path.join(HERE, '..', '..', 'results', f))):
            if r['kind'] == 'comp' and r['decay_id'] == 'wd0' and r['protocol'] == 'values' and r['rho'] == 0.1 \
                    and r['seed'] < 10:
                sgd[(r['task'], r['seed'], r['arm'])] = r['test']
    for task, lr in OUTSIDE.items():
        _, T = RR.RECIPE[task]
        vals = []
        for s in RR.TUNE:
            D = C.TASKS[task](s)
            m, W0, Sh, Sg = RR.train(D, 'adamw', lr, 0.0, T, s)
            va = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0]
            fin = all(bool(torch.isfinite(p).all()) for p in m.parameters())
            vals.append(va)
            fo.write(json.dumps(dict(stage='tune', task=task, lr=lr, seed=s, val=va, finite=fin)) + '\n')
        mv = float(np.mean(vals))
        better = mv > PICKED_VAL[task]
        print(f'{task}: AdamW lr {lr:g} mean dense val {mv:.4f} vs picked-lr {PICKED_VAL[task]:.4f} -> '
              f'{"OUTSIDE LR WINS" if better else "picked lr stays"}', flush=True)
        if not better:
            continue
        d, aa = [], []
        for s in range(10):
            D = C.TASKS[task](s)
            m, W0, Sh, Sg = RR.train(D, 'adamw', lr, 0.0, T, s)
            res = RR.measure(m, W0, Sh, Sg, D, 1.0, s)
            adv_a = 100 * (res['values|seed|0.1']['test'] - res['values|kfac-W|0.1']['test'])
            adv_s = 100 * (sgd[(task, s, 'seed')] - sgd[(task, s, 'kfac-W')])
            d.append(adv_s - adv_a)
            aa.append(adv_a)
            fo.write(json.dumps(dict(stage='final', task=task, lr=lr, seed=s, dense_test=res['dense']['test'],
                                     adv_adam=adv_a, adv_sgd=adv_s)) + '\n')
        ci = C.paired_ci(d)
        print(f'   exploratory HE5 at lr {lr:g}: Adv_Adam {np.mean(aa):+.1f}; Adv_SGD - Adv_Adam '
              f"{ci['mean']:+.1f} [{ci['lo']:+.1f}, {ci['hi']:+.1f}] {ci['wins']}/{ci['n']}", flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
