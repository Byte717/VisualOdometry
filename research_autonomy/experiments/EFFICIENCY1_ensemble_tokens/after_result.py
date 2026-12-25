"""EFFICIENCY-1, after the result (labelled): the most-token ensemble against MetricAnything at most, in this counting, to set beside R2.A's 12.3.
usage: python after_result.py <repo root>"""
import sys

import numpy as np

import eff1


def main(argc: int, *argv: str) -> int:
    e28 = eff1.setup(argv[1]); S = e28.SEVEN
    rows, pub, x25, x22, nl = eff1.load(argv[1], e28)
    for frame in ('L', 'W'):
        few, most, keep = eff1.frame_arrays(frame, rows, pub, x25, x22)
        ds, block = rows['ds'][keep], rows['block'][keep]
        M = e28.means(np.abs(np.c_[eff1.ens(most), most[eff1.MA], most[eff1.M2]]), ds, block, sets=S); m = e28.mean(M, S)
        g = e28.gain(M, 0, 1, S)
        print(f'[{frame}] A: ensemble most {m[0, 0]:.4f}, MetricAnything most {m[0, 1]:.4f}, MoGe-2 most {m[0, 2]:.4f}; ensemble most over MetricAnything most {g[0]:.2f} [{g[1]:.2f}, {g[2]:.2f}]')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
