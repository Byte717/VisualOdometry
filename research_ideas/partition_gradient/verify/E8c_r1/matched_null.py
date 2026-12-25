"""Reviewer E8c round 1 (exploratory, not in the SPEC): a metric-norm-matched null from the builder's null family.

c(aV) = c(V) / a. Rescaling each null W_0'(k) to the metric norm of W_0 (a = |W_0|_M / |W_0'(k)|_M) gives
    c_matched(k) = c(W_0'(k)) * sqrt(den(W_0'(k)) / den(W_0)),
which ranks the nulls exactly as the metric cosine cos_M(W, V) = <W, V>_M / (|W|_M |V|_M) does. It asks: is W more
aligned with W_0 in the metric than with an unrelated init, once W_0's larger metric norm is taken out?
Per layer, then the mean over hidden layers 1-4 per net; non-collapsed nets; K-FAC 0.01 traj30 (HE12 metric),
c_TF and c_EF (HE14). Reads results/e8c_nulls_*.jsonl only.

Usage (from verify/E8c_r1/): matched_null.py
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402

HID = (1, 2, 3, 4)


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'REAL'
    if ci['hi'] < 0.2:
        return 'ARTIFACT'
    return 'UNCLEAR'


def main(argc: int, *argv: str) -> int:
    rows = []
    for name in ('e8c_nulls_a', 'e8c_nulls_b'):
        with open(os.path.join(ROOT, 'results', name + '.jsonl')) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    nets = {(r['task'], r['decay_id'], r['seed']): r for r in rows if r['kind'] == 'net'}
    cn = {(r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['delta'], r['window']): r
          for r in rows if r['kind'] == 'cnull'}
    for met, dl, w in (('kfac', 0.01, 'traj30'), ('tf', None, 'final'), ('ef', None, 'final')):
        print(f'\n== {met} {dl} {w}: c(W0) vs norm-matched nulls (40 per net)')
        for t in ('digits10', 'planted', 'global'):
            for d in ('wd0', 'wd0.001', 'wd0.01', 'wd0.03'):
                cw, raw, mat = [], [], []
                for s in range(10):
                    if (t, d, s) not in nets or nets[(t, d, s)]['collapsed']:
                        continue
                    a, b, c = [], [], []
                    ok = True
                    for l in HID:
                        r = cn[(t, d, s, l, met, dl, w)]
                        if r['value_W0'] is None or any(v is None for v in r['null_values']) or r['den_W0'] <= 0:
                            ok = False
                            break
                        nv = np.array(r['null_values'])
                        nd = np.array(r['null_dens'])
                        a.append(r['value_W0'])
                        b.append(nv)
                        c.append(nv * np.sqrt(nd / r['den_W0']))
                    if ok:
                        cw.append(np.mean(a))
                        raw.append(np.mean(b, 0))
                        mat.append(np.mean(c, 0))
                if not cw:
                    continue
                cw, raw, mat = np.array(cw), np.array(raw), np.array(mat)
                sd = mat.std(1, ddof=1)
                z = (cw - mat.mean(1)) / sd
                ge = float((mat >= cw[:, None]).mean())
                marks = defaultdict(int)
                for k in range(mat.shape[1]):
                    marks[mark(C.paired_ci(list(cw - mat[:, k])))] += 1
                zr = (cw - raw.mean(1)) / raw.std(1, ddof=1)
                print(f'  {t:8s} {d:7s} n {len(cw):2d} | c(W0) {cw.mean():+.3f} | matched null: within-net sd median '
                      f'{np.median(sd):.3f}, z median {np.median(z):5.1f} [min {z.min():5.1f}], share >= c(W0) {ge:.3f}, '
                      f'HE marks over 40 draws REAL {marks["REAL"]} UNCLEAR {marks["UNCLEAR"]} ARTIFACT '
                      f'{marks["ARTIFACT"]} | raw null z median {np.median(zr):4.1f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
