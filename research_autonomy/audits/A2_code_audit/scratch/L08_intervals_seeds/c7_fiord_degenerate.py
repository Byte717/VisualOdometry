"""L08 check 7: FIORD exact c_place/rank ends when the 4 one-place draws (1.56%) are kept with c_place 0, or counted as missing without renormalising, instead of being dropped (PN2 ends)."""
import sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code')
import paper_numbers as P
import paper_numbers_2 as P2


def q(x, p, z):
    o = np.argsort(x); c = np.cumsum(p[o]); return x[o][np.searchsorted(c, z*c[-1])]


def main(argc: int, *argv: str) -> int:
    np.seterr(all='ignore'); pub = argv[1]
    for arm in 'UK':
        X = P2.pair(P2.table(pub, arm, [P.M2, P.MA, P.UD, P.UK], P2.TEN))['FIORD']; W, p = P2.every(4); L = P2.lines(X, W)
        for j, n in ((1, 'c_place'), (2, 'rank')):
            x = L[:, j]; k = np.isfinite(x)
            a = [q(x[k], p[k], z) for z in (.025, .975)]; b = [q(np.where(k, x, 0.), p, z) for z in (.025, .975)]
            print(arm, n, 'dropped (printed):', np.round(a, 3).tolist(), '| as 0:', np.round(b, 3).tolist())
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
