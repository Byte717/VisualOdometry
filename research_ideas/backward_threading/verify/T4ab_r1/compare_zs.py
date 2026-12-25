"""Review T4ab round 1: compare the independent T4a rerun (rerun_zs.jsonl or a fresh-seed file) with the builder's
results/t4ab_zs.jsonl, field by field. Usage: compare_zs.py [rerun_name]"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def load(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def main(argc: int, *argv: str) -> int:
    name = argv[1] if argc > 1 else 'rerun_zs'
    mine = load(os.path.join(HERE, f'{name}.jsonl'))
    theirs = load(os.path.join(ROOT, 'results', 't4ab_zs.jsonl'))
    key = lambda r: (r['arch'], r['task'], r['seed'], r['variant'], r['i'], r['j'], r['T'], r['method'], r['eta'])
    T = {key(r): r for r in theirs if r['kind'] == 'cell'}
    TB = {(r['arch'], r['task'], r['seed']): r for r in theirs if r['kind'] == 'base'}
    n = {'cells': 0, 'val_eq': 0, 'test_eq': 0, 'test_n': 0}
    flt = {k: [0, 0, 0.0] for k in ('znorm', 'zbar_norm', 'znoise_norm', 'move_norm')}
    bad = []
    by_method = {}
    for r in mine:
        if r['kind'] == 'base':
            b = TB[(r['arch'], r['task'], r['seed'])]
            n.setdefault('base', 0)
            n.setdefault('base_eq', 0)
            n['base'] += 1
            n['base_eq'] += int(b['base_val'] == r['base_val'] and b['base_test'] == r['base_test'])
            continue
        t = T[key(r)]
        n['cells'] += 1
        ev = r['val'] == t['val']
        n['val_eq'] += int(ev)
        et = True
        if t['test'] is not None:
            n['test_n'] += 1
            et = r['test'] == t['test']
            n['test_eq'] += int(et)
        mm = (r['method'], r['eta'])
        by_method.setdefault(mm, [0, 0])
        by_method[mm][0] += 1
        by_method[mm][1] += int(ev and et)
        if not (ev and et):
            bad.append((key(r), r['val'], t['val'], r['test'], t['test']))
        for k in flt:
            if k in r and k in t:
                a, b = np.atleast_1d(np.array(r[k], float)), np.atleast_1d(np.array(t[k], float))
                assert a.shape == b.shape, (k, key(r))
                flt[k][0] += 1
                flt[k][1] += int(np.array_equal(a, b))
                flt[k][2] = max(flt[k][2], float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-30))))
    print(f'compare {name} with results/t4ab_zs.jsonl')
    print(n)
    for mm, (a, b) in sorted(by_method.items(), key=lambda x: str(x[0])):
        print(f'  {mm}: {b}/{a} cells with val and test equal')
    for k, (a, b, c) in flt.items():
        print(f'  {k}: bit-equal {b}/{a}; max relative difference {c:.3g}')
    print(f'cells with any accuracy difference: {len(bad)}')
    for x in bad[:20]:
        print('  ', x)
    print('EXIT compare 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
