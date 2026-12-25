"""How .0407 depends on the weighting of the 165 stop places: c1_score.shift (7 families equal, CARLA's one place = 1/7), without CARLA, places pooled equal, photos pooled."""
import collections, json, sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code'); import c1_score as c1
S = c1.rows([f'{RA}/results/r4_C1/runs/b{i}/gate.jsonl' for i in range(3)], lambda r: r['role'] == 'stop')
print('as coded, 7 families equal: %.4f' % c1.shift(S))
print('without CARLA, 6 families equal: %.4f' % c1.shift({f: R for f, R in S.items() if f != 'CARLA'}))
e, w = [], []
n = sum(len({r['site'] for r in R}) for R in S.values())
for f, R in S.items():
    c = collections.Counter(r['site'] for r in R); [(e.append(-r['old']), w.append(1/n/c[r['site']])) for r in R]
o = np.argsort(e); cw = np.cumsum(np.array(w)[o]); print('165 places pooled equal: %.4f' % np.array(e)[o][np.searchsorted(cw, cw[-1]/2)])
x = np.array([-r['old'] for R in S.values() for r in R]); print('photos pooled: %.4f' % np.median(x))
print({f: (len({r['site'] for r in R}), round(float(np.median([-r['old'] for r in R])), 3)) for f, R in S.items()})
