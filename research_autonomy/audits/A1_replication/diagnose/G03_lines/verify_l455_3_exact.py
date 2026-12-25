"""A1 diagnosis G03_lines: the exact random path of experiments/X6_claim1/lines/C/nums2.py for its last
regression ('table of LINES_SPEC'), re-implemented (not imported) on the stored raw file.

nums2.py uses rng = default_rng(1) in this order: (1) 1,000 draws of places in each of the 7 sets
(trio bootstrap); (2) 5 label tags x 2 measures x 20,000 permutations of 8, 8, 12, 12, 12 labels;
(3) 1,500 model draws for each of the three label tables. Only the lengths matter for (1) and (2).
Its errors were float32 (lines/C/extract.py); the stored file is float64 of the same values.

usage: python verify_l455_3_exact.py <errors_44runs.npz>
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_g03 import SETS, NAMES, BASE, load, pair_tables, coef


def main(argc, *argv):
    E, runs, ds, pl, fn = load(argv[1])
    E = E.astype(np.float32).astype(float)                      # as nums2.py read it
    rng = np.random.default_rng(1)
    npl = {s: len(np.unique(pl[ds == s])) for s in SETS}
    for _ in range(1000):
        for s in SETS:
            rng.integers(0, npl[s], npl[s])
    for n in (8, 8, 12, 12, 12):
        for _ in range(2):
            l = np.arange(n)
            for _ in range(20000):
                rng.permutation(l)
    eq = {s: np.full((ds == s).sum(), 1 / (ds == s).sum()) for s in SETS}
    pairs, gain, Xs, Xr, rho = pair_tables(E, runs, ds, eq)
    ix = {p: k for k, p in enumerate(pairs)}
    for tag, mp in (('FoundationGeo separate', {}), ('FoundationGeo in MoGe', {'foundationgeo': 'moge'}),
                    ('table of LINES_SPEC', {'foundationgeo': 'moge', 'unidepth': 'uni', 'unik3d': 'uni', 'depthpro2': 'depthpro'})):
        f = [mp.get(BASE[m], BASE[m]) for m in NAMES]; y = np.array([float(f[i] == f[j]) for i, j in pairs])
        bs = []
        for _ in range(1500):
            c = rng.integers(0, len(NAMES), len(NAMES)); k = [ix[tuple(sorted(p))] for p in itertools.combinations(c, 2) if p[0] != p[1]]
            if 0 < y[k].mean() < 1:
                bs.append(coef(np.array(k), gain, Xs, y, rho))
        q = np.percentile(bs, [2.5, 97.5], axis=0); pt = coef(np.arange(len(pairs)), gain, Xs, y, rho)
        print(f'{tag}: same-line pairs {int(y.sum())} | label alone %.1f [%.1f, %.1f]; label with rho %.1f [%.1f, %.1f]; rho %.1f [%.1f, %.1f]'
              % sum(((pt[k], q[0, k], q[1, k]) for k in range(3)), ()), '| unrounded label with rho', [round(float(pt[1]), 4), round(float(q[0, 1]), 4), round(float(q[1, 1]), 4)])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
