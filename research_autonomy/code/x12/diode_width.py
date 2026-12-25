"""How much hangs on the last 1.2% of DIODE's lens? (after the check in experiments/X15_benchmark_check)
Written 2026-12-24 before it was run on any score. Exposed photos, stored per-photo errors only; no model is run, no depth and no photo is opened.
usage: python code/x12/diode_width.py            under a minute, prints to the screen, writes nothing

Why. The photos of DIODE give a focal length of about 1,336 px in width and 1,321 px in height; the runs with the true camera most likely got 1,321 in both. So the width that the models were told is about 1.2% too short.
What a model does with a longer focal length. A model that follows the lens fully moves its depth by ln(1336.3/1321.38) = +.0112 (farther); one that does not listen moves by 0. We do not know the share of each model on DIODE, and we run no model.
So every share between 0 and 1 is allowed, apart for MoGe-2 and for the other side of a comparison: d_old, d_new in [0, .0112], the same for all photos of DIODE. Printed as well for shares up to 1.25, a margin without a vote.
Reading rule, fixed before the run, for "average of five over MoGe-2, true camera" (counting F, 10,000 draws of places, seeds 20261223 and four more):
  STAYS       the lower end is above 0 at every point of the grid [0, 1] x [0, 1] and for every seed;
  FALLS       the lower end is at or below 0 at every point;
  ON THE EDGE anything else. Then the paper must say that the last 1.2% can take the gain away.
In every case the paper keeps the sentence that the gain is not shown without DIODE.
Checked too, seed 20261223, corners of the grid: does any verdict (interval above 0, below 0, holds 0) of the 18 runs and of the constant over MoGe-2 with the true camera change (counting P)?"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e28_without_diode as e28

FULL = float(np.log(1336.3/1321.38)); GRID = np.linspace(0, 1, 5); WIDE = [0, 1.25]; SEEDS = [20261223, 1, 2, 3, 4]


def verdict(q): return 'above 0' if q[1] > 0 else 'below 0' if q[2] < 0 else 'holds 0'


def main(argc: int, *argv: str) -> int:
    E, ds, pl, own, bad = e28.read_public(); A = np.abs; D = (ds == 'DIODE')*FULL; K = lambda m: E[m+'_withK']; five = np.mean([K(m) for m in e28.FIVE], 0); base = K(e28.M2)
    print(f'{len(ds)} photos, {bad} left out, {int((ds == "DIODE").sum())} of DIODE; a full answer to the longer width moves the depth by {FULL:+.4f} in ln units')
    k = ds == 'DIODE'; print(f'DIODE, true camera, median signed error: MoGe-2 {np.median(base[k]):+.3f}, average of five {np.median(five[k]):+.3f}; mean size error {A(base[k]).mean():.4f}, {A(five[k]).mean():.4f}')
    n = len(GRID); X = np.stack([A(base+a*D) for a in GRID]+[A(five+a*D) for a in GRID]+[A(base+a*D) for a in WIDE]+[A(five+a*D) for a in WIDE], 1); low, table = [], {}
    for seed in SEEDS:
        e28.SEED = seed; M = e28.means(X, ds, own, True); g = {(i, j): e28.gain(M, n+j, i, e28.SEVEN) for i in range(n) for j in range(n)}; low += [q[1] for q in g.values()]
        if seed == SEEDS[0]: table = g; wide = {(WIDE[i], WIDE[j]): e28.gain(M, 2*n+2+j, 2*n+i, e28.SEVEN) for i in range(2) for j in range(2)}; alone = {(i, j): e28.gain(M, n+j, i, ['DIODE']) for i in (0, n-1) for j in (0, n-1)}
        print(f'   seed {seed}: as stored {e28.t(g[0, 0])}; lower end over the grid {min(q[1] for q in g.values()):.2f} to {max(q[1] for q in g.values()):.2f}')
    print('\naverage of five models over MoGe-2, true camera, seven sets (counting F). Rows: share of MoGe-2; columns: share of the average\n        '+' | '.join(f'{a:.2f}' for a in GRID))
    for i, a in enumerate(GRID): print(f'{a:.2f} | '+' | '.join(e28.t(table[i, j]) for j in range(n)))
    print('DIODE alone, corners (share of MoGe-2, of the average): '+'; '.join(f'({GRID[i]:.0f}, {GRID[j]:.0f}) {e28.t(q)}' for (i, j), q in alone.items())); print('margin, shares up to 1.25, no vote: '+'; '.join(f'({a}, {b}) {e28.t(q)}' for (a, b), q in wide.items()))
    v = [q[0] for q in table.values()]; print(f'point value over the grid {min(v):.1f} to {max(v):.1f}; lower end over grid and seeds {min(low):.2f} to {max(low):.2f}'); print('READING:', 'STAYS' if min(low) > 0 else 'FALLS' if max(low) <= 0 else 'ON THE EDGE')

    e28.SEED = SEEDS[0]; runs = ['c']+e28.OTHER; val = lambda m: base+e28.CONST if m == 'c' else K(m); C = [(0, 0), (0, 1), (1, 0), (1, 1)]; print('\nverdicts of the 18 runs and of the constant over MoGe-2, true camera, seven sets (counting P)'); changed = 0
    M = e28.means(np.stack([A(base+a*D) for a in (0, 1)]+[A(val(m)+b*D) for m in runs for b in (0, 1)], 1), ds, pl)
    for r, m in enumerate(runs):
        q = {c: e28.gain(M, 2+2*r+c[1], c[0], e28.SEVEN) for c in C if m != 'c' or c[0] == c[1]}; w = {verdict(x) for x in q.values()}; changed += len(w) > 1; print(f'   {"MoGe-2 plus the constant" if m == "c" else m}: as stored {e28.t(q[0, 0])} {verdict(q[0, 0])}; corners {min(x[0] for x in q.values()):.1f} to {max(x[0] for x in q.values()):.1f}; verdicts {sorted(w)}')
    print(f'verdicts that change: {changed} of {len(runs)}'); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
