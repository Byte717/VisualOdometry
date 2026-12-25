"""L01 check: S8 'On none of the six sets is a change of the place part shown' and the change of c: HAMMER (7 places) by bootstrap in shared.py / shared_after.py part 1; here exact over all multisets (1716, multinomial weights) for the change whole minus cut."""
import sys, os
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path[:0] = [RA + '/code/x22', RA + '/code']
import numpy as np
import judge as J
import shared as S
import paper_numbers_2 as P2
D = J.D
np.seterr(all='ignore')
P, ds, pl, *_ = D.read_public(); fn = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R = J.load(RA + '/results/x22', ds, fn); keys = list(zip(ds.tolist(), fn.tolist()))
was = {(m, c): P[m+J.KEY[c]] for m in J.FIVE for c in 'UK'}; new = {(m, c): np.array([was[m, c][j] if s == 'DIODE' else R[m, s, i, 'W', c]['e'] for j, (s, i) in enumerate(keys)], float) for m, c in was}
for s in ('HAMMER', 'ETH3D'):
    q = np.unique(pl[ds == s]); n = len(q)
    W, p = P2.every(n)
    for c in 'UK':
        T = [np.array([[np.mean([z[m, c][(ds == s) & (pl == g)].mean() for m in L]) for L in S.LINES] for g in q]) for z in (was, new)]
        a, b = (P2.lines(t, W)[:, :2] for t in T)   # c, c_place per draw
        a0, b0 = (S.share(t[None])[0] for t in T)
        d = b - a; e = P2.ends(d, p)
        print(f'{s} {c}: c whole-cut {b0[0]-a0[0]:+.3f} exact [{e[0][0]:+.3f}, {e[1][0]:+.3f}]; c_place whole-cut {b0[1]-a0[1]:+.3f} exact [{e[0][1]:+.3f}, {e[1][1]:+.3f}]')
        ec = P2.ends(np.c_[a[:, 1], b[:, 1]], p); print(f'   c_place cut {a0[1]:+.2f} [{ec[0][0]:+.2f}, {ec[1][0]:+.2f}], whole {b0[1]:+.2f} [{ec[0][1]:+.2f}, {ec[1][1]:+.2f}]')
