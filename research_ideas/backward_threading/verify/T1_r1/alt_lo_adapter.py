"""Review T1_r1, sensitivity check for HT3: the lo-adapter control under the other reading of SPEC T1.4.

SPEC T1.4: "Control lo-adapter: base frozen, only an Adapted path trained (j and kind picked the same way)."
The builder read "the same way" as an own stage-1 search over j in {2..5} x kind {lin, mlp}. The other
reading follows T1.3's rule for ft-adapter: the adapter takes the picked loop's j and kind (lin for a
picked rep/add loop). For the mlp64 lo-loop picks this gives j=2 mlp (planted, same as the builder's),
j=5 lin (global: lin (3,5)), j=5 lin (digits2: add (2,5)), j=5 lin (digits10: add (4,5)).

This script runs that adapter with the same protocol as every arm: stage 2 grid lr {0.003, 0.01, 0.03} x
steps {1000, 2000} on tuning seeds 100-102 (val only), pick by mean val (ties: fewer steps, then smaller
lr), then final seeds 0-9 (val and test, test read once). Implementation: rerun.py (which reproduced the
builder's runs bit for bit). Writes verify/T1_r1/alt_lo_adapter_w<w>.jsonl.
Usage: alt_lo_adapter.py <worker> <n_workers> <phase: s2 | final>
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rerun as R  # noqa: E402

GRID = [(lr, st) for lr in (0.003, 0.01, 0.03) for st in (1000, 2000)]
ALT = {'global': 'variant=None|i=None|j=5|T=None|kind=lin|n_new=None',
       'digits2': 'variant=None|i=None|j=5|T=None|kind=lin|n_new=None',
       'digits10': 'variant=None|i=None|j=5|T=None|kind=lin|n_new=None'}
RECIPE = {'global': (0.1, 2000), 'digits2': (0.03, 2000), 'digits10': (0.03, 4000)}


def rows(w):
    p = os.path.join(HERE, f'alt_lo_adapter_w{w}.jsonl')
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def pick(task):
    g = {}
    for w in (0, 1):
        for r in rows(w):
            if r['phase'] == 's2' and r['task'] == task:
                g.setdefault((r['lr'], r['steps']), {})[r['seed']] = r['val']
    assert set(g) == set(GRID) and all(len(v) == 3 for v in g.values()), (task, g)
    mx = max(np.mean(list(v.values())) for v in g.values())
    tied = sorted([k for k, v in g.items() if abs(np.mean(list(v.values())) - mx) < 1e-6], key=lambda k: (k[1], k[0]))
    return tied[0], mx, {f'{a}/{b}': float(np.mean(list(v.values()))) for (a, b), v in g.items()}


def main(argc: int, *argv: str) -> int:
    R.C.setup(1)
    w, n, phase = int(argv[1]), int(argv[2]), argv[3]
    out = R.Out(os.path.join(HERE, f'alt_lo_adapter_w{w}.jsonl'))
    items = []
    for task, ck in ALT.items():
        if phase == 's2':
            items += [(task, s, lr, st, None) for (lr, st) in GRID for s in (100, 101, 102)]
        else:
            (lr, st), mx, grid = pick(task)
            print(f'{task}: stage-2 pick {lr}/{st} (mean val {mx:.4f}); grid {grid}', flush=True)
            items += [(task, s, lr, st, dict(picked_s2_val=mx, grid=grid)) for s in range(10)]
    for k, (task, s, lr, st, extra) in enumerate(items):
        if k % n != w:
            continue
        t0 = time.time()
        D = R.data(task, s)
        base = R.train_base('mlp64', task, s, *RECIPE[task])
        m, tr = R.build('lo-adapter', base, R.parse(ALT[task]), s)
        v0 = R.acc(m, D['Xva'], D['yva'], D['n_out'])[0]
        import torch
        opt = torch.optim.SGD(tr, lr=lr, momentum=0.9)
        R.C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], R.C.Batches(len(D['Xtr']), 64, 1000 + s), st, lr, opt=opt)
        va = R.acc(m, D['Xva'], D['yva'], D['n_out'])[0]
        te = R.acc(m, D['Xte'], D['yte'], D['n_out'])[0] if phase == 'final' else None
        out.write(phase=phase, arch='mlp64', task=task, seed=s, arm='lo-adapter-alt', cfg=ALT[task], lr=lr, steps=st,
                  val0=v0, val=va, test=te, trainable=int(sum(p.numel() for p in tr)), train_s=round(time.time() - t0, 2),
                  **(extra or {}))
    print(f'EXIT alt {phase} worker {w} 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
