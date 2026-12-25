# last_checks.py part A with the width of the second way of measuring (s_side 1.0116 of 1321.38, lens_result.json) in place of the free fit 1336.3/1321.38.
import sys
import numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/x12')
import e28_without_diode as D
E, ds, pl, own, bad = D.read_public(); A = np.abs; K = lambda m: E[m+'_withK']; base = K(D.M2); five = np.mean([K(m) for m in D.FIVE], 0)
for name, FULL in (('free fit 1336.3/1321.38', float(np.log(1336.3/1321.38))), ('s_side 1.0116', float(np.log(1.0116263358943012)))):
    d = (ds == 'DIODE')*FULL; S = np.linspace(0, 1, 5); n = len(S); cells = [(a, b) for a in S for b in S]; draws = {c: [] for c in cells}; one = {}; low = []
    X = np.stack([A(base+a*d) for a in S]+[A(five+(a+4*b)/5*d) for a, b in cells], 1)
    for seed in range(20261223, 20261233):
        D.SEED = seed; m = D.mean(D.means(X, ds, own, True), D.SEVEN)
        for q, (a, b) in enumerate(cells): g = 100*(1-m[:, n+q]/m[:, q//n]); one[a, b] = g[0]; draws[a, b].append(g[1:]); low.append(np.percentile(g[1:], 2.5))
    g = {c: (one[c], *np.percentile(np.concatenate(v), [2.5, 97.5])) for c, v in draws.items()}
    print(f'{name} ({FULL:.4f}): gain {min(q[0] for q in g.values()):.2f} to {max(q[0] for q in g.values()):.2f}; lower end {min(q[1] for q in g.values()):.2f} to {max(q[1] for q in g.values()):.2f}; single seeds {min(low):.2f} to {max(low):.2f}')
