"""L08 check 6: FIORD has 4 places (35 draws). The exact upper ends -0.8 (UniDepthV2-L over MoGe-2, true camera, PN2 A8), -0.7 and -0.9 (trained network, PN2 A18) are read as 'behind' / 'clearly worse'.
Show the exact distribution around the 97.5% point: how much probability lies between the printed end and 0, and what other quantile rules give."""
import sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code')
import paper_numbers as P
import paper_numbers_2 as P2


def show(name, A, new, old):
    W, p = P2.every(len(A)); f = lambda D: 100*(1-D[..., new]/D[..., old]); x = f(W@A); o = np.argsort(x); q = np.cumsum(p[o])
    pt = f(A.mean(0)); hi = x[o][np.searchsorted(q, .975)]; above0 = p[x >= 0].sum()
    near = [(round(float(a), 2), round(float(b), 4)) for a, b in zip(x[o], q) if b > .9]
    print(f'{name}: point {pt:.1f}, exact upper {hi:.2f}; P(draw >= 0) = {above0:.4f}; top of the distribution (value, cumulative): {near}')


def main(argc: int, *argv: str) -> int:
    np.seterr(all='ignore'); pub = argv[1]
    T = P2.table(pub, 'K', [P.UK, P.UD, P.M2], P2.THREE)['FIORD']; A = np.array([np.abs(p).mean(0) for p in T])
    show('UniDepthV2-L over MoGe-2, K, FIORD', A, 1, 2); show('UniK3D-L over MoGe-2, K, FIORD', A, 0, 2)
    Tn, v = P2.network(); A = np.array([np.abs(p).mean(0) for p in Tn['FIORD']]); A = np.c_[A[:, :2], A[:, 2:].mean(1)]
    show('network over MoGe-2, FIORD', A, 2, 0); show('network over MoGe-2 plus constant, FIORD', A, 2, 1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
