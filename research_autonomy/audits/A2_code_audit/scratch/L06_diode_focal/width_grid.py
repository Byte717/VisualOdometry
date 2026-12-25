"""L06: verdicts of the 18 runs and the constant over MoGe-2, true camera, seven sets, counting P, on the full 5 x 5 grid of shares
(share a of MoGe-2, share b of the other run) for the last 1.2% of DIODE's width; seed 20261223 as diode_width.py. Read-only."""
import sys
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/x12')
import numpy as np
import e28_without_diode as e28

FULL = float(np.log(1336.3/1321.38)); G = np.linspace(0, 1, 5)


def verdict(q): return 'above 0' if q[1] > 0 else 'below 0' if q[2] < 0 else 'holds 0'


def main(argc: int, *argv: str) -> int:
    E, ds, pl, own, bad = e28.read_public(); A = np.abs; D = (ds == 'DIODE')*FULL; K = lambda m: E[m+'_withK']; base = K(e28.M2)
    e28.SEED = 20261223; runs = ['c']+e28.OTHER; val = lambda m: base+e28.CONST if m == 'c' else K(m)
    cols = [A(base+a*D) for a in G]+[A(val(m)+b*D) for m in runs for b in G]; M = e28.means(np.stack(cols, 1), ds, pl); n = len(G); changed = 0
    for r, m in enumerate(runs):
        cells = [(i, j) for i in range(n) for j in range(n) if m != 'c' or i == j]
        q = {c: e28.gain(M, n+n*r+c[1], c[0], e28.SEVEN) for c in cells}; w = {verdict(x) for x in q.values()}; changed += len(w) > 1
        lo = min(x[1] for x in q.values()); hi = max(x[2] for x in q.values()); lo2 = max(x[1] for x in q.values()); hi2 = min(x[2] for x in q.values())
        print(f'{m:28s} as stored {e28.t(q[0, 0])}; lower end {lo:.2f} to {lo2:.2f}; upper end {hi2:.2f} to {hi:.2f}; verdicts {sorted(w)}')
    print('verdicts that change on the full grid:', changed, 'of', len(runs)); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
