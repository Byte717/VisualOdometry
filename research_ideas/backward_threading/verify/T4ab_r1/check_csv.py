"""Review T4ab round 1: check results/t4ab_zs_cells.csv and figures/t4ab_zs_drop.csv against my own per-cell
computation from results/t4ab_zs.jsonl. Usage: check_csv.py"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'partition_gradient', 'code'))
import common as C  # noqa: E402

METHODS = [('damped', e) for e in (1.0, 0.5, 0.25, 0.1)] + [('avg', None), ('noise', None)]
PAIRS = [(i, j) for i in range(2, 6) for j in range(i + 1, 6)]


def main(argc: int, *argv: str) -> int:
    rows = [json.loads(l) for l in open(os.path.join(ROOT, 'results', 't4ab_zs.jsonl'))]
    base = {(r['arch'], r['task'], r['seed']): r['base_test'] for r in rows if r['kind'] == 'base'}
    cells = {(r['arch'], r['task'], r['seed'], r['variant'], r['i'], r['j'], r['T'], r['method'], r['eta']): r['test']
             for r in rows if r['kind'] == 'cell' and r['role'] == 'final'}
    nm = lambda m, e: f'eta={e:g}' if m == 'damped' else m
    n = bad = 0
    drops = {}
    with open(os.path.join(ROOT, 'results', 't4ab_zs_cells.csv')) as f:
        for r in csv.DictReader(f):
            a, t, v, i, j, T = r['arch'], r['task'], r['variant'], int(r['i']), int(r['j']), int(r['T'])
            for m, e in METHODS:
                c = C.paired_ci([100 * (base[(a, t, s)] - cells[(a, t, s, v, i, j, T, m, e)]) for s in range(10)])
                drops[(a, t, v, (i, j), T, nm(m, e))] = c['mean']
                for k, x in (('mean', 'drop_mean'), ('lo', 'drop_lo'), ('hi', 'drop_hi')):
                    n += 1
                    bad += int(abs(round(c[k], 4) - float(r[f'{nm(m, e)}_{x}'])) > 1e-9)
    print(f'cells csv: {n} numbers checked, {bad} differ')
    n = bad = 0
    with open(os.path.join(ROOT, 'figures', 't4ab_zs_drop.csv')) as f:
        for r in csv.DictReader(f):
            a, v, t, m, T = r['arch'], r['variant'], r['task'], r['method'], int(r['T'])
            mine = np.mean([drops[(a, t, v, p, T, m)] for p in (PAIRS)])
            n += 1
            bad += int(abs(round(mine, 4) - float(r['mean_test_drop_pts'])) > 1e-9)
    print(f'figure csv: {n} numbers checked, {bad} differ')
    print('EXIT check_csv 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
