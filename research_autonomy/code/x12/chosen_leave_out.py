"""Section 5.1: the gain of the average of five over the CHOSEN models (for each set the best of eight large models on the other sets), with one set left out of the seven. Stored errors only, no model, camera unknown, cut photos.
Two intervals: the choice made once on all photos, and the choice made again in every draw. Photos equal, places redrawn, sets kept, 10,000 draws (functions of e28_without_diode.py).
usage: python code/x12/chosen_leave_out.py > code/x12/chosen_leave_out.out.txt"""
import os
import sys
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import e28_without_diode as D


def main(argc: int, *argv: str) -> int:
    E, ds, _, own, _ = D.read_public(); X = np.stack([np.abs(E[m]) for m in D.FIXED8], 1); five = np.abs(np.mean([E[m] for m in D.FIVE], 0)); means = lambda x: D.means(x, ds, own, True); Q = means(np.c_[X, five])
    print('left out | choice made once | choice made in every draw | models chosen')
    for o in (None, *D.SEVEN):
        S = [s for s in D.SEVEN if s != o]; P = np.zeros(len(ds)); chosen = {}
        for s in S: j = int(np.argmin([np.mean([X[ds == q, i].mean() for q in S if q != s]) for i in range(X.shape[1])])); P[ds == s] = X[ds == s, j]; chosen[s] = D.FIXED8[j]
        once = D.gain(means(np.stack([P, five], 1)), 1, 0, S)
        pick = sum(np.take_along_axis(Q[s][:, :-1], np.mean([Q[q][:, :-1] for q in S if q != s], 0).argmin(1)[:, None], 1)[:, 0] for s in S); g = 100*(1-sum(Q[s][:, -1] for s in S)/pick)
        print(f'{o or "none"} | {D.t(once)} | {D.t((g[0], *np.percentile(g[1:], [2.5, 97.5])))} | {", ".join(sorted(set(chosen.values())))}')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
