"""L01_resample_units candidate 4: S3 "The best constant in hindsight would bring 8.5% [4.6, 12.5]" (N230, results/r4_C1/verdict.json best_constant_alone).
code/c1_score.py:75 fits the hindsight constant once on all benchmark sites (shift(B)) and keeps it fixed while compare() redraws sites.
code/x4_constant.py (K42, D_hindsight) fits its hindsight constant again in every draw (K[m] = fit(e, W)).
(a) ORIGINAL c1_score.compare with the fixed constant; (b) the constant fitted again in every draw on the same site draws (rng 0, families in order).
usage: py.sh L01_resample_units_4.py"""
import json
import sys

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'


def main(argc: int, *argv: str) -> int:
    sys.path.insert(0, f'{RA}/code'); import c1_score as c1
    v = json.load(open(f'{RA}/results/r4_C1/verdict.json')); runs = [f'{RA}/results/r4_C1/runs/b{i}' for i in range(3)]
    B = {s: c1.rows([f'{d}/panel/{s}.jsonl' for d in runs], lambda r: True)[s] for s in c1.SETS}
    q = c1.shift(B); a = c1.compare(B, lambda r: r['old'], lambda r: r['old']+q)['gain']
    print(f'(a) ORIGINAL: hindsight constant {q:.4f} (stored {v["best_constant"]:.4f}); gain {a[0]:.2f} [{a[1]:.2f}, {a[2]:.2f}]; stored {[round(x, 2) for x in v["best_constant_alone"]["gain"]]}')
    g = np.random.default_rng(0); E, Wt = [], []                     # the draws of compare(): one g.integers call per family, sites sorted
    for s, R in B.items():
        sites = sorted({r['site'] for r in R}); n = len(sites); idx = g.integers(n, size=(c1.N, n)); cnt = np.stack([np.bincount(row, minlength=n) for row in idx])/n
        j = np.array([sites.index(r['site']) for r in R]); c = np.bincount(j, minlength=n); E.append(np.array([r['old'] for r in R])); Wt.append(np.vstack([np.ones(n)/n, cnt])[:, j]/c[j])
    e = np.concatenate(E); W = np.hstack(Wt)/len(B)
    fixed = 100*(1-(W*np.abs(e+q)).sum(1)/(W*np.abs(e)).sum(1)); print(f'    same draws rebuilt here, fixed constant: {fixed[0]:.2f} [{np.percentile(fixed[1:], 2.5):.2f}, {np.percentile(fixed[1:], 97.5):.2f}]')
    o = np.argsort(-e); cs = np.cumsum(W[:, o], 1); k = -e[o][(cs >= cs[:, -1:]/2).argmax(1)]
    gg = 100*(1-(W*np.abs(e[None]+k[:, None])).sum(1)/(W*np.abs(e)).sum(1))
    print(f'(b) constant fitted again in every draw: {gg[0]:.2f} [{np.percentile(gg[1:], 2.5):.2f}, {np.percentile(gg[1:], 97.5):.2f}]; constant of row 0 {k[0]:.4f}; constants over draws {np.percentile(k[1:], 2.5):.4f} to {np.percentile(k[1:], 97.5):.4f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
