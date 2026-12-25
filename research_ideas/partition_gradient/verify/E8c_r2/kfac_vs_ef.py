"""E8c review round 2, exploratory (mine): per hidden layer, c_EF(V) against c_KFAC(V; final, delta 0) from the
builder's records (read only), non-collapsed nets, V = W0 and W0'. If every per-example gradient d_i h_i^T lay in one
direction (rank-1 Fisher), K-FAC would equal the exact empirical Fisher up to a scalar and the two c would be equal.

Run from this folder: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python kfac_vs_ef.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PG = os.path.dirname(os.path.dirname(HERE))


def main(argc: int, *argv: str) -> int:
    rows = []
    for name in ('e8c_nets_a', 'e8c_nets_b'):
        with open(os.path.join(PG, 'results', name + '.jsonl')) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    nets = {(r['task'], r['decay_id'], r['seed']): r for r in rows if r['kind'] == 'net'}
    cs = {(r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['reference'], r['delta'], r['window']): r
          for r in rows if r['kind'] == 'c'}
    for t in ('digits10', 'planted', 'global'):
        for d in ('wd0', 'wd0.001', 'wd0.01', 'wd0.03'):
            for ref in ('W0', 'W0null'):
                rel = []
                for s in range(10):
                    if nets[(t, d, s)]['collapsed']:
                        continue
                    for l in (1, 2, 3, 4):
                        a = cs[(t, d, s, l, 'ef', ref, None, 'final')]['value']
                        b = cs[(t, d, s, l, 'kfac', ref, 0.0, 'final')]['value']
                        if a is not None and b is not None:
                            rel.append(abs(a - b) / max(abs(a), 1e-300))
                if rel:
                    print(f'{t:8s} {d:7s} {ref:6s} layers {len(rel):3d}: |c_EF - c_KFAC(final, 0)| / |c_EF| median '
                          f'{np.median(rel):.4f}, 90% {np.quantile(rel, 0.9):.4f}')
    print('EXIT 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
