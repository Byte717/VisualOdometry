"""L01 check: S3 'The best constant in hindsight would bring 8.5% [4.6, 12.5]' = results/r4_C1/verdict.json best_constant_alone, from code/c1_score.py: the constant is fitted once on all benchmark sites (shift(B)) and kept fixed in every draw of the sites.
Here the same draws as c1_score.compare (rng 0, sites per set), with the constant fitted again in every draw (as code/x4_constant.py does for its hindsight column)."""
import sys, json
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA + '/code')
import numpy as np
import c1_score as c1
v = json.load(open(f'{RA}/results/r4_C1/verdict.json'))
runs = [f'{RA}/results/r4_C1/runs/b{i}' for i in range(3)]
B = {s: c1.rows([f'{d}/panel/{s}.jsonl' for d in runs], lambda r: True)[s] for s in c1.SETS}
q = c1.shift(B); print('hindsight constant', round(q, 4), 'stored', round(v['best_constant'], 4)); print('stored gain', v['best_constant_alone']['gain'])
print('recomputed, fixed constant', c1.compare(B, lambda r: r['old'], lambda r: r['old']+q)['gain'])
# refit in every draw: photo weights per draw from the same site draws as compare()
g = np.random.default_rng(0); N = c1.N; E, Wt = [], []
for s, R in B.items():
    sites = sorted({r['site'] for r in R}); n = len(sites); idx = g.integers(n, size=(N, n)); cnt = np.stack([np.bincount(row, minlength=n) for row in idx])/n
    si = {x: i for i, x in enumerate(sites)}; j = np.array([si[r['site']] for r in R]); c = np.bincount(j, minlength=n)
    E.append(np.array([r['old'] for r in R])); Wt.append(np.vstack([np.ones(n)/n, cnt])[:, j]/c[j])
e = np.concatenate(E); W = np.hstack(Wt)/len(B)
o = np.argsort(-e); cs = np.cumsum(W[:, o], 1); k = -e[o][(cs >= cs[:, -1:]/2).argmax(1)]
a = (W*np.abs(e[None]+k[:, None])).sum(1); b = (W*np.abs(e)[None]).sum(1); gg = 100*(1-a/b)
print(f'refitted in every draw: {gg[0]:.1f} [{np.percentile(gg[1:], 2.5):.1f}, {np.percentile(gg[1:], 97.5):.1f}]  (constant of row 0 {k[0]:.4f})')
