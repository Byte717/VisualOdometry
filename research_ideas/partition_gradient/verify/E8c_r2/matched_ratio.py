"""E8c review round 2, exploratory (mine): what does the norm-matched null (RESULT 4.3b) test when the metric is
nearly rank 1?

Per hidden layer, r_k = c_matched(k) / c(W0) = cos_M(W, W0'(k)) / cos_M(W, W0), from the builder's null-family
records (results/e8c_nulls_*.jsonl, read only), non-collapsed nets. If the metric were exactly rank 1, every
|cos_M| would be 1 and r_k = +-1: half the matched nulls would equal c(W0). Printed per (task, decay, metric): the
share of (net, layer, k) with |r_k| > 0.9 and with r_k > 0.9, the median |r_k|, and the share of layers whose
largest r_k over the 40 draws exceeds 0.9.

Run from this folder: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python matched_ratio.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PG = os.path.dirname(os.path.dirname(HERE))


def main(argc: int, *argv: str) -> int:
    rows = []
    for name in ('e8c_nulls_a', 'e8c_nulls_b'):
        with open(os.path.join(PG, 'results', name + '.jsonl')) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    nets = {(r['task'], r['decay_id'], r['seed']): r for r in rows if r['kind'] == 'net'}
    specs = [('kfac', 0.01, 'traj30', 'HE12 K-FAC'), ('ef', None, 'final', 'c_EF'), ('tf', None, 'final', 'c_TF')]
    for t in ('digits10', 'planted', 'global'):
        for d in ('wd0', 'wd0.001', 'wd0.01', 'wd0.03'):
            for met, dl, w, lab in specs:
                rs = []
                top = []
                for r in rows:
                    if r['kind'] != 'cnull' or (r['task'], r['decay_id']) != (t, d) or r['metric'] != met \
                            or r['delta'] != dl or r['window'] != w or nets[(t, d, r['seed'])]['collapsed']:
                        continue
                    if r['value_W0'] is None or any(v is None for v in r['null_values']):
                        continue
                    c0, d0 = r['value_W0'], r['den_W0']
                    rk = np.array([v * np.sqrt(x / d0) for v, x in zip(r['null_values'], r['null_dens'])]) / c0
                    rs.append(rk)
                    top.append(rk.max())
                if not rs:
                    continue
                a = np.concatenate(rs)
                print(f'{t:8s} {d:7s} {lab:10s} layers {len(rs):3d}: |r|>0.9 {np.mean(np.abs(a) > 0.9):.3f}  '
                      f'r>0.9 {np.mean(a > 0.9):.3f}  median |r| {np.median(np.abs(a)):.3f}  layers with max_k r > 0.9 '
                      f'{np.mean(np.array(top) > 0.9):.3f}  max r {a.max():.3f}')
    print('EXIT 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
