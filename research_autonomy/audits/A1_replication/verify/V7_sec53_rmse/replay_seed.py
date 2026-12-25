"""Replay the source's single draw set (seed 20261223, sets in source order, 10,000 multinomial draws per set)
with my own place-line errors, to see whether the printed 18.9 is that one draw set of the same method."""
import gzip
import json

import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'
TEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER', 'ZEDD', 'RELLIS-3D', 'FIORD']


def lines(d, s, order):
    m = d['models']; e = np.array(d['sets'][s]['e'], float); pl = [str(x) for x in d['sets'][s]['place']]
    keys = sorted(set(pl)) if order == 'sorted' else list(dict.fromkeys(pl))
    idx = {k: i for i, k in enumerate(keys)}; inv = np.array([idx[x] for x in pl]); P = len(keys)
    pm = lambda v: np.bincount(inv, weights=v, minlength=P) / np.bincount(inv, minlength=P)
    a = (pm(e[m.index('moge2')]) + pm(e[m.index('metricanything_pointmap')])) / 2
    b = (pm(e[m.index('unidepth_v2')]) + pm(e[m.index('unik3d')])) / 2
    return np.c_[a, b]


def main(argc: int, *argv: str) -> int:
    d = json.load(gzip.open(ROOT + 'experiments/X6_claim1/odds_exposed_errors.json.gz'))
    for order in ('first-seen', 'sorted'):
        g = np.random.default_rng(20261223); R = {}
        for s in TEN:
            X = lines(d, s, order); n = len(X)
            W = np.vstack([np.full(n, 1 / n), g.multinomial(n, np.full(n, 1 / n), size=10000) / n])
            R[s] = np.sqrt(np.c_[W @ X ** 2, W @ X.mean(1) ** 2])
        def lead(S):
            M = np.mean([R[s] for s in S], 0); x = 100 * (1 - M[:, 2] / M[:, 0])
            return x[0], *np.percentile(x[1:], [2.5, 97.5])
        print(order, 'all ten: %.2f [%.2f, %.2f]' % lead(TEN))
        print('   ' + '; '.join('without %s %.1f [%.1f, %.1f]' % ((s,) + tuple(lead([q for q in TEN if q != s]))) for s in TEN))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
