"""Reviewer (E1 round 1): compare the reproduction (results/verify_E1_r1*.jsonl) with the builder's
results/e1_final.jsonl and e1_parts.jsonl, row by row, for the reproduced (task, regime, arm, seed)."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'results')
FIELDS = ('lr', 'val_acc', 'val_loss', 'test_acc', 'test_loss', 'base_val_acc', 'base_test_acc', 'base_steps', 'lam')
PFIELDS = ('shard_sizes', 'c', 'c_norm', 'nmi_with_g', 'router_train_agree', 'router_val_agree', 'pos_frac')


def load(name):
    return [json.loads(l) for l in open(os.path.join(RES, name + '.jsonl')) if l.strip()]


def main(argc: int, *argv: str) -> int:
    b = {(r['task'], r['regime'], r['arm'], r['seed']): r for r in load('e1_final')}
    v = {(r['task'], r['regime'], r['arm'], r['seed']): r for r in load('verify_E1_r1')}
    n_exact, n_rows, worst = 0, 0, {}
    cells = {}
    for k, r in v.items():
        n_rows += 1
        o = b[k]
        same = all(r.get(f) == o.get(f) for f in FIELDS)
        n_exact += same
        cells.setdefault(k[:2] + (k[3],), [0, 0])
        cells[k[:2] + (k[3],)][0] += same
        cells[k[:2] + (k[3],)][1] += 1
        for f in ('val_acc', 'test_acc', 'val_loss', 'test_loss'):
            if f in r:
                worst[f] = max(worst.get(f, 0.0), abs(r[f] - o[f]))
        if not same:
            print('MISMATCH', k, {f: (o.get(f), r.get(f)) for f in FIELDS if r.get(f) != o.get(f)})
    print(f'final rows: {n_rows} reproduced, {n_exact} identical in all of {FIELDS}')
    for c, (a, n) in sorted(cells.items()):
        print('  cell/seed', c, f'{a}/{n} identical')
    print('  max |diff|:', worst)
    bp = {(r['task'], r['regime'], r['partition'], r['seed']): r for r in load('e1_parts') if r['phase'] == 'final'}
    vp = {(r['task'], r['regime'], r['partition'], r['seed']): r for r in load('verify_E1_r1_parts')}
    pm = 0
    for k, r in vp.items():
        o = bp[k]
        bad = {f: (o.get(f), r.get(f)) for f in PFIELDS if r.get(f) != o.get(f)}
        if bad:
            pm += 1
            print('PART MISMATCH', k, bad)
    print(f'partition rows: {len(vp)} reproduced, {len(vp) - pm} identical in {PFIELDS}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
