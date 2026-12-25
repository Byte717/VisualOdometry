"""L01 check: sensitivity of Table 4 (DDAD, NYUv2) and key Table 5 / constant verdicts to the block size of the made-up places (DDAD 80 frame numbers, NYUv2 8 photo numbers)."""
import sys, re
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path[:0] = [RA + '/code']
import numpy as np
import paper_numbers as P
import paper_numbers_2 as P2
PUB = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
np.seterr(all='ignore')
E = {m: P.published(PUB, m) for m in (P.M2, P.MA, P.UD, P.UK)}
K = sorted(set.intersection(*map(set, E.values())))
for s, f, sizes in (('DDAD', lambda n, b: int(n.split('/')[1])//b, (79, 80, 160, 400)), ('NYUv2', lambda n, b: int(n)//b, (8, 16, 32, 64))):
    for b in sizes:
        G = {}
        for k in K:
            if k[0] == s: G.setdefault(f(k[1], b), []).append([E[m][k] for m in (P.M2, P.MA, P.UD, P.UK)])
        X = np.array([[np.array(v)[:, :2].mean(), np.array(v)[:, 2:].mean()] for v in G.values()])
        v = P.two_lines(X); d = P2.ends(P2.lines(X, P2.draw(len(X), np.random.default_rng(20261223))))
        print(f'{s} block {b}: {len(X)} places; c {v[0]:.2f} [{d[0][0]:.2f}, {d[1][0]:.2f}]; c_place {v[1]:.2f} [{d[0][1]:.2f}, {d[1][1]:.2f}]')
