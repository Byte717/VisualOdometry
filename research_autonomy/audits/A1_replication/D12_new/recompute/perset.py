"""Side check for the over-claim list: per-set harm of the constant, true camera, cut and whole (10 seeds x B=1000)."""
import numpy as np


def main(argc: int, *argv: str) -> int:
    d = np.load('data.npz')
    for feed, x in (('cut', 'E_pub|moge2_withK'), ('whole', 'E_W|moge2|K')):
        for s in ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']:
            up, inv = np.unique(d['pl_' + s], return_inverse=True)
            cnt = np.bincount(inv)
            e = d[f'{x}_{s}']
            a = np.bincount(inv, weights=np.abs(e + .0407)) / cnt
            b = np.bincount(inv, weights=np.abs(e)) / cnt
            P = len(up)
            ends = []
            for sd in range(10):
                idx = np.random.default_rng(300 + sd).integers(0, P, (1000, P))
                h = 100 * (a[idx].mean(1) / b[idx].mean(1) - 1)
                ends.append(np.percentile(h, [2.5, 97.5]))
            ends = np.mean(ends, 0)
            print(feed, s, round(100 * (a.mean() / b.mean() - 1), 1), ends.round(1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
