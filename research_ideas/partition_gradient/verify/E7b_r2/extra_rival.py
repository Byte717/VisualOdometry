"""Review round 2 of E7b, exploratory (added by the reviewer after seeing the results; changes no verdict).

Question: the HB6 rival (small-dense, beta 0.05) had its steps picked at the grid maximum (8000) on all three
tasks. Does a rival with a longer steps grid change the HB6 picture?

Protocol: the extended recipe is picked on val with tuning seeds 100-102 only, from the builder's grid rows
(steps 2000 / 4000 / 8000, results/e7b_small.jsonl) plus my rows at 16000 / 32000 steps (rerun_extra.jsonl;
the 8000-step rows there reproduce the builder's exactly). Ties go to the smaller lr and fewer steps, as the
builder's rule. Then small-dense is trained on final seeds 0-9 at the extended pick and test is read once at
(picked steps) and (picked steps + 1000). Compared with the builder's +ft (R = 1000) test values.

Run: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python ../verify/E7b_r2/extra_rival.py
Output: verify/E7b_r2/extra_rival.jsonl, verify/E7b_r2/extra_rival_out.txt
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402

CODE = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:16]
LRS, STEPS = [0.01, 0.03, 0.1], [2000, 4000, 8000, 16000, 32000]
WIDTH = {'digits10': 9, 'planted': 12, 'global': 12}


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def fmt(ci):
    return f"{ci['mean']:+.1f} [{ci['lo']:+.1f}, {ci['hi']:+.1f}] {ci['wins']}/{ci['n']}"


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    out_lines = []

    def say(s):
        out_lines.append(s)
        print(s, flush=True)

    small = C.read_jsonl('e7b_small')
    fin = C.read_jsonl('e7b_posthoc_final')
    with open(os.path.join(HERE, 'rerun_extra.jsonl')) as f:
        ex = [json.loads(l) for l in f if l.strip()]
    wr = open(os.path.join(HERE, 'extra_rival.jsonl'), 'a', buffering=1)
    say('# Exploratory: HB6 against a small-dense rival with an extended steps grid (picked on val, tuning seeds)\n')
    for task in ('digits10', 'planted', 'global'):
        vals = {}
        for lr in LRS:
            for st in STEPS:
                if st <= 8000:
                    v = [r['val'] for r in small if r['kind'] == 'tune_seed' and r['arm'] == 'small-dense' and r['task'] == task
                         and r['beta'] == 0.05 and r['lr'] == lr and r['steps'] == st]
                else:
                    v = [r['val'] for r in ex if r['task'] == task and r['lr'] == lr and r['steps'] == st]
                assert len(v) == 3, (task, lr, st, len(v))
                vals[(lr, st)] = float(np.mean(v))
        lr, st = max(vals, key=lambda k: (vals[k], -LRS.index(k[0]), -STEPS.index(k[1])))
        say(f'- {task}: extended-grid pick lr {lr}, steps {st}, mean val {vals[(lr, st)]:.4f} '
            f'(builder grid pick: 0.03 / 8000, {vals[(0.03, 8000)]:.4f})')
        rec = {}
        if st == 8000 and lr == 0.03:
            say('  same as the recorded pick: no new run needed')
            for r in small:
                if r['task'] == task and r['beta'] == 0.05 and r['arm'] == 'small-dense' and r['kind'] == 'final':
                    rec.setdefault(r['seed'], {})['picked'] = r['test']
                if r['task'] == task and r['beta'] == 0.05 and r['kind'] == 'rival' and r['R'] == 1000:
                    rec.setdefault(r['seed'], {})['plus1000'] = r['test']
        else:
            for s in range(10):
                D = C.TASKS[task](s)
                m = C.MLP(D['d_in'], [WIDTH[task]] * 5, D['n_out'], seed=s)
                opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9)
                bt = C.Batches(len(D['Xtr']), 64, s)
                t0 = time.time()
                res = {}
                for k in range(1, st + 1001):
                    idx = next(bt)
                    opt.zero_grad(set_to_none=True)
                    C.loss_fn(m(D['Xtr'][idx]), D['ytr'][idx], D['n_out']).backward()
                    opt.step()
                    if k in (st, st + 1000):
                        res['picked' if k == st else 'plus1000'] = (
                            C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0], C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0])
                fin_ok = all(bool(torch.isfinite(p).all()) for p in m.parameters())
                row = dict(kind='extended_rival', task=task, beta=0.05, width=WIDTH[task], seed=s, lr=lr, steps=st,
                           val=res['picked'][0], test=res['picked'][1], val_plus1000=res['plus1000'][0],
                           test_plus1000=res['plus1000'][1], finite=fin_ok, secs=round(time.time() - t0, 2), code=CODE)
                wr.write(json.dumps(row) + '\n')
                wr.flush()
                rec[s] = {'picked': res['picked'][1], 'plus1000': res['plus1000'][1]}
        ft = {r['seed']: r['test'] for r in fin if r['kind'] == 'ft_final' and r['task'] == task and r['beta'] == 0.05
              and r['R'] == 1000}
        for key, name in (('picked', f'small-dense ({st} steps)'), ('plus1000', f'small-dense ({st} + 1000 steps)')):
            rv = {s: rec[s][key] for s in range(10)}
            ci = C.paired_ci([100 * (ft[s] - rv[s]) for s in range(10)])
            say(f'  +ft (R 1000, test {np.mean(list(ft.values())):.3f}) - {name} (test {np.mean(list(rv.values())):.3f}): '
                f'{fmt(ci)} {mark(ci)}')
    wr.close()
    with open(os.path.join(HERE, 'extra_rival_out.txt'), 'w') as f:
        f.write('\n'.join(out_lines) + '\n')
    print('EXIT 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
