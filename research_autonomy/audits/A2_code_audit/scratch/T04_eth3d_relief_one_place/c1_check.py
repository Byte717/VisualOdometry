"""Section 5.4 network test (c1) on the seven benchmarks, ETH3D sites from c1_score.site, relief_2 merged or not. Read-only."""
import sys, numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path[:0] = [RA+'/code']
import c1_score as c1, paper_numbers_2 as P2


def main(argc: int, *argv: str) -> int:
    oc = c1.site
    for merge in (0, 1):
        c1.site = (lambda f, r: (lambda v: 'relief' if merge and f == 'ETH3D' and v == 'relief_2' else v)(oc(f, r)))
        T, v = P2.network.__wrapped__(); print('merge', merge, 'ETH3D sites', len(T['ETH3D']))
        g = np.random.default_rng(20261223); E = {s: np.c_[e[:, :2], e[:, 2:].mean(1)] for s, e in P2.errors({s: T[s] for s in P2.SEVEN}, g, 100000).items()}
        for n, a, b in (('network over MoGe-2', 2, 0), ('constant alone', 1, 0), ('network over MoGe-2+const', 2, 1)):
            print('  seven', n, P2.ci(P2.cut(E, a, b)), '| six w/o KITTI', P2.ci(P2.cut(E, a, b, [s for s in P2.SEVEN if s != 'KITTI'])))
    print('stored: macro', np.round(v['macro']['gain'], 1), 'over_shift', np.round(v['over_shift']['gain'], 1), 'shift_alone', np.round(v['shift_alone']['gain'], 1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
