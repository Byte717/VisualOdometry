"""Reviewer E7a_r1 (descriptive, not pre-registered): how much of the per-configuration Adv tracks the headroom of
greedy kfac-W (full - kfac-W greedy at rho 0.1)? Spearman over the 13 configurations per task, from the records.

Usage: headroom_check.py
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PG = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PG, 'code'))
import common as C  # noqa: E402


def main(argc: int, *argv: str) -> int:
    rows = []
    for p in sorted(glob.glob(os.path.join(PG, 'results', 'e7a_runs_*.jsonl'))):
        rows += [json.loads(l) for l in open(p) if l.strip()]
    N = {(r['task'], r['cfg'], r['seed']): r for r in rows if r['kind'] == 'net'}
    K = {(r['task'], r['cfg'], r['seed'], r['rho'], r['arm'], r['alloc']): r for r in rows if r['kind'] == 'comp'}
    for t in ('digits10', 'planted', 'global'):
        cf = sorted({k[1] for k in N if k[0] == t})
        A, H, R, L = [], [], [], []
        for c in cf:
            ok = [n for (tt, cc, s), n in N.items() if tt == t and cc == c and not n['diverged']]
            A.append(np.mean([100 * (K[(t, c, n['seed'], 0.1, 'seed+kfac-dW', 'greedy')]['test']
                                     - K[(t, c, n['seed'], 0.1, 'kfac-W', 'greedy')]['test']) for n in ok]))
            H.append(np.mean([100 * (n['test'] - K[(t, c, n['seed'], 0.1, 'kfac-W', 'greedy')]['test']) for n in ok]))
            L.append(np.mean([100 * (n['test'] - K[(t, c, n['seed'], 0.1, 'seed+kfac-dW', 'greedy')]['test']) for n in ok]))
            R.append(np.mean([n['R'] for n in ok]))
        print(f'{t}: Spearman(Adv, headroom kfac-W) {C.spearman(A, H):+.3f}; Spearman(Adv, loss of seed arm) '
              f'{C.spearman(A, L):+.3f}; Spearman(R, headroom) {C.spearman(R, H):+.3f}; Spearman(R, loss of seed arm) '
              f'{C.spearman(R, L):+.3f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
