import sys, numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code')
import x6_tau
from g1 import bounds
g = np.random.default_rng(7); worst = [0, 0]
for n, p in ((31, 3), (26, 4), (31, 2)):
    for _ in range(200):
        A = g.normal(0, .01, (n, p)); A[:, 0] = np.abs(A[:, 0]); A[:, -1] *= (g.random(n) < .6)*3
        a = bounds(A); t = x6_tau.tau(A, np.arange(n))['tau']
        worst = [max(worst[0], abs(a[0]-t[0])), max(worst[1], abs(a[1]-t[1]))]
print('SEED', x6_tau.SEED, 'DRAWS', x6_tau.DRAWS, 'max |g1 - x6_tau| total, place:', worst)
