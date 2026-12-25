"""L08 check 5: S8 "On none of the six sets is a change of the place part shown". shared.py uses 10,000 random draws for HAMMER (7 places): change +.01 [-.01, +.08].
Exact interval of the paired change (whole minus cut) over all draws of the 7 places, and of c; also ETH3D (10 places)."""
import os
import sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code/x22'); sys.path.insert(0, RA+'/code')
import judge as J
import shared as S
import paper_numbers_2 as P2


def main(argc: int, *argv: str) -> int:
    np.seterr(all='ignore'); D = J.D; P, ds, pl, *_ = D.read_public(); fn = np.load(f'{J.ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R = J.load(f'{RA}/results/x22', ds, fn); keys = list(zip(ds.tolist(), fn.tolist()))
    was = {(m, c): P[m+J.KEY[c]] for m in J.FIVE for c in 'UK'}; new = {(m, c): np.array([was[m, c][j] if s == 'DIODE' else R[m, s, i, 'W', c]['e'] for j, (s, i) in enumerate(keys)], float) for m, c in was}
    for c in 'UK':
        for s in ('HAMMER', 'ETH3D'):
            k = ds == s; q = np.unique(pl[k]); T = [np.array([[np.mean([z[m, c][k & (pl == g)].mean() for m in L]) for L in S.LINES] for g in q]) for z in (was, new)]
            W, p = P2.every(len(q)); a, b = P2.lines(T[0], W), P2.lines(T[1], W); v0 = [P2.P.two_lines(t) for t in T]
            for j, name in ((1, 'c_place'), (0, 'c')):
                d = b[:, j]-a[:, j]; e = P2.ends(d[:, None], p).ravel(); print(f'{c} {s} ({len(q)}) {name}: cut {v0[0][j]:+.3f}, whole {v0[1][j]:+.3f}; change {v0[1][j]-v0[0][j]:+.3f}, exact [{e[0]:+.3f}, {e[1]:+.3f}]')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
