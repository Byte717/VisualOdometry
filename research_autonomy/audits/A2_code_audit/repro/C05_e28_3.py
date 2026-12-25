"""C05_e28 candidate 3: UniK3D-L over MoGe-2, unknown camera, without DIODE (N389 11.5 [-0.3, 22.0]; Table 5 italic note; S6).
(a) original logic: e28_without_diode.means/gain with SEED 20261223, as in line 113 -> the printed value.
(b) the same code with D.SEED = 20261223 + i, i = 1..11 (only the random draws change).
usage: py.sh C05_e28_3.py"""
import sys

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x12')
import e28_without_diode as D  # noqa: E402


def main(argc: int, *argv: str) -> int:
    E, ds, pl, own, _ = D.read_public(); A = np.abs; base = D.SEED; X = np.stack([A(E[D.M2]), A(E[D.UK])], 1); lows = []
    for i in range(12):
        D.SEED = base+i; q = D.gain(D.means(X, ds, pl), 1, 0, D.SIX); lows.append(q[1])
        print(f'  seed {D.SEED}: {D.t(q)}  (low end {q[1]:+.3f}){"  <- printed in the paper: 11.5 [-0.3, 22.0]" if i == 0 else ""}')
    D.SEED = base; lows = np.array(lows)
    print(f'low end over 12 seeds: min {lows.min():+.2f}, median {np.median(lows):+.2f}, max {lows.max():+.2f}; above 0 in {int((lows > 0).sum())} of 12')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
