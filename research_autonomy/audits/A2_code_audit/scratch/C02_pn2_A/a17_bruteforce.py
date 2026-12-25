"""Independent check of A17 (exact intervals): enumerate compositions by recursion, multinomial chance by factorials,
P.two_lines on the repeated places, inverse-CDF quantile. Read-only on repo data."""
import math
import sys
import warnings
import numpy as np

sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code')
import paper_numbers as P

PUB = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'


def comps(n, k):
    if k == 1:
        yield (n,)
        return
    for i in range(n+1):
        for r in comps(n-i, k-1):
            yield (i,)+r


def q_inv(x, p, z):
    k = np.isfinite(x); x, p = x[k], p[k]; o = np.argsort(x, kind='stable'); c = np.cumsum(p[o]); return x[o][np.searchsorted(c, z*c[-1])]


def q_interp(x, p, z):
    k = np.isfinite(x); x, p = x[k], p[k]; o = np.argsort(x, kind='stable'); x, p = x[o], p[o]; c = (np.cumsum(p)-p/2)/p.sum(); return np.interp(z, c, x)


def main(argc, *argv):
    warnings.simplefilter('ignore'); np.seterr(all='ignore')
    for arm in 'UK':
        T = P.table(PUB, arm, [P.M2, P.MA, P.UD, P.UK], True)
        for s in ('ETH3D', 'HAMMER', 'FIORD'):
            X = np.array([[p[:, :2].mean(), p[:, 2:].mean()] for p in T[s]]); n = len(X)
            C = list(comps(n, n)); f = [math.factorial(i) for i in range(n+1)]
            pr = np.array([f[n]/np.prod([f[c] for c in cc])/n**n for cc in C]); V = np.array([P.two_lines(np.repeat(X, cc, axis=0)) for cc in C])
            pt = P.two_lines(X)
            out = []
            for j, nm in enumerate(['c', 'c_place', 'rank', 'pooled', 'better', 'MoGe', 'Uni']):
                out.append(f'{nm} {pt[j]:.3f} [{q_inv(V[:, j], pr, .025):.3f}, {q_inv(V[:, j], pr, .975):.3f}] interp [{q_interp(V[:, j], pr, .025):.3f}, {q_interp(V[:, j], pr, .975):.3f}]')
            print(arm, s, n, len(C), f'{pr.sum():.12f}', '\n   '+'\n   '.join(out))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
