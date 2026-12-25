"""Review T1_r1: robustness of the HT1 (b) and (c) operationalisations (mlp64 zero-shot rows).
(b) alternatives: Spearman(T, drop) per (variant, pair) on per-seed points (n = 40) instead of 4 cell means;
    and counted per variant (6 pairs each).
(c) context: mean ratio and mean drop of rep and add at T = 2, and within-variant Spearman.
Usage: ht1_alternatives.py
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(BT), 'partition_gradient', 'code'))
import common as C  # noqa: E402


def main(argc: int, *argv: str) -> int:
    zs = [json.loads(l) for l in open(os.path.join(BT, 'results', 't1_zs.jsonl'))]
    cell = collections.defaultdict(dict)
    for r in zs:
        if r['variant'] in ('rep', 'add'):
            cell[(r['arch'], r['task'], r['variant'], r['i'], r['j'], r['T'])][r['seed']] = (
                100 * (r['base_test'] - r['test']), r['ratio'])
    pairs = [(i, j) for i in range(2, 6) for j in range(i + 1, 6)]
    for arch in ('mlp64', 'res64', 'mlp32'):
        for task in ('planted', 'global', 'digits2', 'digits10'):
            per_seed = {}
            for v in ('rep', 'add'):
                n = 0
                for (i, j) in pairs:
                    ts, ds = [], []
                    for t in (2, 3, 4, 8):
                        for s, (d, _) in cell[(arch, task, v, i, j, t)].items():
                            ts.append(t)
                            ds.append(d)
                    n += C.spearman(ts, ds) > 0
                per_seed[v] = n
            line = (f'{arch} {task}: (b) per-seed Spearman > 0: rep {per_seed["rep"]}/6, add {per_seed["add"]}/6, '
                    f'total {per_seed["rep"] + per_seed["add"]}/12')
            for v in ('rep', 'add'):
                rs = [x[1] for (i, j) in pairs for x in cell[(arch, task, v, i, j, 2)].values()]
                ds = [x[0] for (i, j) in pairs for x in cell[(arch, task, v, i, j, 2)].values()]
                line += f' | T=2 {v}: mean ratio {np.mean(rs):.2f} [{min(rs):.2f}, {max(rs):.2f}], mean drop {np.mean(ds):.1f}'
            print(line)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
