import sys, numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/x12')
import e28_without_diode as D
E, ds, pl, own, bad = D.read_public(); A = np.abs
X = np.stack([A(E[m]) for m in D.FIXED8], 1)
for S in (D.SEVEN, D.SIX):
    c = {}
    for s in S: c[s] = D.FIXED8[int(np.argmin([np.mean([X[ds == q, i].mean() for q in S if q != s]) for i in range(8)]))]
    print(len(S), c)
# per-set photo-equal mean of each of FIXED8 and five-average
for i, m in enumerate(D.FIXED8): print(m, round(float(np.mean([X[ds == q, i].mean() for q in D.SEVEN])), 4))
