"""A1 diagnosis G03_lines: the regression as the paper's words describe it (pair gain on error correlation
plus the label only, no accuracy terms), with the source's data choices (19 checkpoints, photos equal within
a set, source labels). Points only, plus intervals from 1,500 model draws (rng 1).
usage: python verify_corr_label_only.py <errors_44runs.npz>"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_g03 import SETS, SCEN, load, pair_tables, label_vec, boot, ols_std


def main(argc, *argv):
    E, runs, ds, pl, fn = load(argv[1])
    eq = {s: np.full((ds == s).sum(), 1 / (ds == s).sum()) for s in SETS}
    pairs, gain, Xs, Xr, rho = pair_tables(E, runs, ds, eq)
    empty = np.zeros((len(pairs), 0))
    for key in list(SCEN)[:3]:
        same = label_vec(SCEN[key], pairs)
        pt = ols_std(np.c_[same, rho], gain)[0]
        # reuse boot() with no accuracy columns: coef() puts the label first, then label/rho with rho
        q = boot(np.random.default_rng(1), 1500, pairs, gain, empty, same, rho)
        print(key, '| corr + label only: label %.2f [%.2f, %.2f]' % (pt, q[0, 1], q[1, 1]))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
