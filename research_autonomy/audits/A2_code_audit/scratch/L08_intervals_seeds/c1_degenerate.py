"""L08 check 1: do degenerate draws (one place drawn n times) give NaN in paper_numbers.two_lines, and how do exact vs random ends differ on FIORD/HAMMER/ETH3D?"""
import sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code')
import paper_numbers as P
import paper_numbers_2 as P2


def main(argc: int, *argv: str) -> int:
    np.seterr(all='ignore'); pub = argv[1]
    for arm in 'UK':
        D = P2.pair(P2.table(pub, arm, [P.M2, P.MA, P.UD, P.UK], P2.TEN))
        for s in ('FIORD', 'HAMMER', 'ETH3D'):
            X = D[s]; n = len(X)
            # degenerate draws through two_lines
            deg = [P.two_lines(X[np.full(n, j)]) for j in range(n)]
            print(arm, s, 'degenerate draws via two_lines: c_place', [round(float(v[1]), 4) if np.isfinite(v[1]) else 'nan' for v in deg], 'rank', ['nan' if not np.isfinite(v[2]) else round(float(v[2]), 3) for v in deg])
            W, p = P2.every(n); L = P2.lines(X, W)
            # exact distribution of c_place, around the 2.5 and 97.5 points
            x = L[:, 1]; k = np.isfinite(x); o = np.argsort(x[k]); q = np.cumsum(p[k][o]); q /= q[-1]
            i = np.searchsorted(q, .025); j = np.searchsorted(q, .975)
            print('   exact c_place ends', round(float(x[k][o][i]), 4), round(float(x[k][o][j]), 4), '| P(no c_place)', round(float(p[~k].sum()), 4), '| cdf around low end', [(round(float(a), 3), round(float(b), 4)) for a, b in zip(x[k][o][max(i-3, 0):i+4], q[max(i-3, 0):i+4])])
            # unconditional alternative: treat degenerate draws as c_place 0 (worst case for "lower end above 0")
            # random draws, several seeds, 4,000 like paper_numbers part 1
            lows = []
            for sd in range(10):
                g = np.random.default_rng(sd); d = np.nanpercentile([P.two_lines(X[g.integers(n, size=n)]) for _ in range(4000)], [2.5, 97.5], 0); lows.append(round(float(d[0][1]), 3))
            print('   random 4,000 draws, c_place lower end over 10 seeds:', lows)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
