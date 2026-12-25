"""X22, counts after the fact, asked for by the two readers of paper draft 10 (2026-12-24). No model is run.
1. The change of c itself from cut to whole photos (shared.py printed only that of the place part). 2. HAMMER exactly, from all 7^7 draws of its places, as in Table 4 of the paper. 3. How the harm of the constant, true camera, whole photos, grows with its size. 4. The constants that after.py fits on whole photos (its part 4 prints only what they do).
usage: python code/x22/shared_after.py results/x22"""
import itertools
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge as J
import shared as S
D, SEVEN = J.D, J.D.SEVEN


def main(argc: int, *argv: str) -> int:
    P, ds, pl, *_ = D.read_public(); fn = np.load(f'{J.ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R = J.load(argv[1], ds, fn); keys = list(zip(ds.tolist(), fn.tolist())); np.seterr(all='ignore')
    was = {(m, c): P[m+J.KEY[c]] for m in J.FIVE for c in 'UK'}; new = {(m, c): np.array([was[m, c][j] if s == 'DIODE' else R[m, s, i, 'W', c]['e'] for j, (s, i) in enumerate(keys)], float) for m, c in was}
    f = lambda x: f'{x[0]:+.2f} [{np.nanpercentile(x[1:], 2.5):+.2f}, {np.nanpercentile(x[1:], 97.5):+.2f}]'; rng = np.random.default_rng(20261224)
    table = lambda s, c: [np.array([[np.mean([z[m, c][(ds == s) & (pl == g)].mean() for m in L]) for L in S.LINES] for g in np.unique(pl[ds == s])]) for z in (was, new)]
    print('1. c, whole minus cut, the same draws of places for both')
    for c in 'UK':
        for s in SEVEN:
            if s == 'DIODE': continue
            T = table(s, c); n = len(T[0]); I = np.vstack([np.arange(n), rng.integers(0, n, (10000, n))]); a, b = (S.share(t[I]) for t in T); print(f'  {c} {s}: {f(b[:, 0]-a[:, 0])}')
    print('2. HAMMER, all 7^7 draws of its seven places: c | c_place'); I = np.vstack([np.arange(7), np.array(list(itertools.product(range(7), repeat=7)))])
    for c in 'UK':
        for name, t in zip(('cut', 'whole'), table('HAMMER', c)): x = S.share(t[I]); print(f'  {c} {name}: {f(x[:, 0])} | {f(x[:, 1])}')
    print('3. gain of MoGe-2 plus a constant over MoGe-2, true camera, whole photos, seven sets, %')
    for k in (.02, .0407, .06): print(f'  {k}: '+D.t(D.gain(D.means(np.stack([np.abs(new['moge2', 'K']+k), np.abs(new['moge2', 'K'])], 1), ds, pl), 0, 1, SEVEN)))
    print('4. the constants fitted on whole photos of the other six sets, without the camera; the set left out: constant'); print('  '+', '.join(f'{s} {D.best_const(new["moge2", "U"], ds, pl, [q for q in SEVEN if q != s]):.3f}' for s in SEVEN))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
