"""L01 check: paper_numbers_2.every / ends (exact intervals) against brute force over all n^n ordered draws, n = 4, 5, 6; made-up data."""
import sys, itertools
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA + '/code')
import numpy as np
import paper_numbers as P
import paper_numbers_2 as P2
np.seterr(all='ignore'); g = np.random.default_rng(5); worst = 0
for n in (4, 5, 6):
    X = g.normal(.05, .15, (n, 2)); W, p = P2.every(n)
    e = P2.ends(P2.lines(X, W), p)
    I = np.array(list(itertools.product(range(n), repeat=n))); V = np.array([P.two_lines(X[i]) for i in I])
    # weighted inverse cdf on equally likely ordered draws, skipping NaN
    def inv(v, z):
        v = np.sort(v[np.isfinite(v)]); k = int(np.ceil(z*len(v)))-1; return v[max(k, 0)]
    b = np.array([[inv(V[:, j], z) for j in range(7)] for z in (.025, .975)])
    d = np.nanmax(np.abs(e-b)); worst = max(worst, d); print(n, 'multisets', len(p), 'sum p', round(p.sum(), 12), 'largest gap to brute force', d)
print('worst', worst)
