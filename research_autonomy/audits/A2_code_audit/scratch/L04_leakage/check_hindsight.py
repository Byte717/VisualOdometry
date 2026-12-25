"""L04 check 4: S3 'best constant in hindsight 8.5% [4.6, 12.5]' (N230, c1_score best_constant_alone): constant fitted once on all seven benchmarks, held fixed in the site draws.
Here: the same draws as c1_score.compare (rng 0, 10,000 draws), constant refitted in every draw (weighted median, sites and sets equal)."""
import os, sys
import numpy as np
RA = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..'))
sys.path.insert(0, RA+'/code')
import c1_score as c1


def main(argc: int, *argv: str) -> int:
    B = {s: c1.rows([f'{RA}/results/r4_C1/runs/b{i}/panel/{s}.jsonl' for i in range(3)], lambda r: True)[s] for s in c1.SETS}; q = c1.shift(B); print('best constant %.4f' % q, 'stored compare', c1.compare(B, lambda r: r['old'], lambda r: r['old']+q)['gain'])
    g = np.random.default_rng(0); N = 10000; cols, wts, sid = [], [], []
    for j, (s, R) in enumerate(B.items()):
        sites = sorted({r['site'] for r in R}); ix = {x: i for i, x in enumerate(sites)}; n = len(sites); I = g.integers(n, size=(N, n)); cnt = np.stack([np.bincount(row, minlength=n) for row in I]); W0 = np.vstack([np.ones(n), cnt])/n
        c = {x: sum(r['site'] == x for r in R) for x in sites}; e = np.array([r['old'] for r in R]); k = np.array([ix[r['site']] for r in R]); cols.append(e); wts.append(W0[:, k]/np.array([c[r['site']] for r in R])); sid.append(np.full(len(R), j))
    e = np.concatenate(cols); W = np.hstack(wts)/7; v = -e; o = np.argsort(v); cw = np.cumsum(W[:, o], 1); k = v[o][(cw >= cw[:, -1:]/2).argmax(1)]
    raw = (W*np.abs(e)).sum(1); new = (W*np.abs(e+k[:, None])).sum(1); x = 100*(1-new/raw); print('refit in every draw: %.1f [%.1f, %.1f]; constant row 0 %.4f' % (x[0], *np.percentile(x[1:], [2.5, 97.5]), k[0]))
    newf = (W*np.abs(e+q)).sum(1); y = 100*(1-newf/raw); print('fixed, same draws: %.1f [%.1f, %.1f]' % (y[0], *np.percentile(y[1:], [2.5, 97.5])))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
