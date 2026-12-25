"""X22, second reading, by experiments/X22_table5_uncut/SHARED_RULES.md: the error that two lines of models share, and averages, on whole photos beside the loader's cut ones. No model is run.
usage: python code/x22/shared.py results/x22"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge as J
D, SEVEN = J.D, J.D.SEVEN; LINES = ('moge2', 'metricanything_pointmap'), ('unidepth_v2', 'unik3d'); FIRST = ('NYUv2', 'KITTI', 'iBims-1', 'DDAD', 'HAMMER')


def share(X):
    """X: (..., places, 2 lines) -> c, c_place."""
    a, b = X[..., 0], X[..., 1]; c = lambda a, b: 2*np.mean(a*b, -1)/(np.mean(a*a, -1)+np.mean(b*b, -1)); return np.stack([c(a, b), c(a-a.mean(-1, keepdims=True), b-b.mean(-1, keepdims=True))], -1)


def main(argc: int, *argv: str) -> int:
    P, ds, pl, *_ = D.read_public(); fn = np.load(f'{J.ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R = J.load(argv[1], ds, fn); keys = list(zip(ds.tolist(), fn.tolist())); np.seterr(all='ignore')
    was = {(m, c): P[m+J.KEY[c]] for m in J.FIVE for c in 'UK'}; new = {(m, c): np.array([was[m, c][j] if s == 'DIODE' else R[m, s, i, 'W', c]['e'] for j, (s, i) in enumerate(keys)], float) for m, c in was}
    f = lambda x: f'{x[0]:+.2f} [{np.nanpercentile(x[1:], 2.5):+.2f}, {np.nanpercentile(x[1:], 97.5):+.2f}]'; rng = np.random.default_rng(20261224); n = []
    for c in 'UK':
        print({'U': 'camera unknown', 'K': 'true camera (description)'}[c]+': set (places) | c, cut | c, whole | c_place, cut | c_place, whole | c_place, whole minus cut')
        for s in SEVEN:
            k = ds == s; q = np.unique(pl[k]); T = [np.array([[np.mean([z[m, c][k & (pl == g)].mean() for m in L]) for L in LINES] for g in q]) for z in (was, new)]; I = np.vstack([np.arange(len(q)), rng.integers(0, len(q), (10000, len(q)))]); a, b = (share(t[I]) for t in T)
            print(f'  {s} ({len(q)}) | {f(a[:, 0])} | {f(b[:, 0])} | {f(a[:, 1])} | {f(b[:, 1])} | {f(b[:, 1]-a[:, 1])}'+(' (not run again)' if s == 'DIODE' else ''))
            if c == 'U' and s in FIRST: n.append((s, np.nanpercentile(b[1:, 1], 2.5) > 0))
    print('place part shown on whole photos, camera unknown: '+f'{sum(x for _, x in n)} of 5: '+', '.join(s+('' if x else ' NOT') for s, x in n))
    print('\naverages in ln depth, gain in size error in %, seven sets: cut | whole')
    for c in 'UK':
        for name, M in (('four of Table 1', ('metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d')), ('all five run', J.FIVE), ('the four of the two lines', sum(LINES, ()))):
            for o in ('moge2', 'metricanything_pointmap'): print(f'  {c} average of {name} over {o}: '+' | '.join(D.t(D.gain(D.means(np.stack([np.abs(np.mean([z[m, c] for m in M], 0)), np.abs(z[o, c])], 1), ds, pl), 0, 1, SEVEN)) for z in (was, new)))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
