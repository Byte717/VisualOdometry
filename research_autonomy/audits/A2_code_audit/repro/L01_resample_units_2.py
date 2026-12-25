"""L01_resample_units candidate 2: S8 "constants fitted on whole photos of the other sets ... do more harm with it (17.6% [13.0, 22.7])" (N627).
code/x22/after.py part 4 fits each set's constant once (D.best_const on the other six sets, whole photos, unknown camera) and keeps it fixed
while the places are redrawn (D.means). The same kind of number in section 5.4 ("Fitted on the other six benchmarks instead, a constant brings
4.2% [.6, 8.5]", PN2 B4, code/x12/e28_without_diode_2.own_constant) and Table 5's own constants (PN2 B5) fit the constant again in every draw.
(a) ORIGINAL after.py part 4 lines, (b) the constants fitted again in every draw on the same draws (seed [SEED, i] for set i, D.DRAWS).
usage: py.sh L01_resample_units_2.py"""
import sys

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'


def main(argc: int, *argv: str) -> int:
    sys.path[:0] = [f'{RA}/code/x22', f'{RA}/code/x12']; import judge as J
    D = J.D; SEVEN = D.SEVEN
    P, ds, pl, *_ = D.read_public(); fn = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R = J.load(f'{RA}/results/x22', ds, fn); keys = list(zip(ds.tolist(), fn.tolist()))
    was = {(m, c): P[m+J.KEY[c]] for m in J.FIVE for c in 'UK'}; new = {(m, c): np.array([was[m, c][j] if s == 'DIODE' else R[m, s, i, 'W', c]['e'] for j, (s, i) in enumerate(keys)], float) for m, c in was}
    W = np.zeros((D.DRAWS+1, len(ds)))                  # per-photo weight in every draw, the draws of D.means
    for i, s in enumerate(SEVEN):
        k = np.flatnonzero(ds == s); _, j, c = np.unique(pl[k], return_inverse=True, return_counts=True); n = len(c)
        W[:, k] = (np.vstack([np.ones(n), np.random.default_rng([D.SEED, i]).multinomial(n, np.full(n, 1/n), D.DRAWS)])/n)[:, j]/c[j]

    def fit(e, w):                                      # weighted median of -e in every row of w (D.best_const per draw)
        o = np.argsort(-e); q = np.cumsum(w[:, o], 1); return -e[o][(q >= q[:, -1:]/2).argmax(1)]
    print('MoGe-2 on whole photos with a constant fitted on the other six sets, unknown camera; gain % over MoGe-2 (negative = harm)')
    print('source of the constants, camera used | (a) ORIGINAL after.py, fixed | (b) fitted again in every draw')
    for src, z in (('cut photos', was), ('whole photos', new)):
        eU = z['moge2', 'U']; k0 = {s: D.best_const(eU, ds, pl, [q for q in SEVEN if q != s]) for s in SEVEN}
        kk = np.zeros((D.DRAWS+1, len(ds)))
        for s in SEVEN:
            o = ds != s; kk[:, ds == s] = fit(eU[o], W[:, o])[:, None]
        assert all(abs(kk[0, ds == s][0]-k0[s]) < 1e-12 for s in SEVEN)
        for c in 'UK':
            e = new['moge2', c]; a = np.array([k0[s] for s in ds])
            orig = D.t(D.gain(D.means(np.stack([np.abs(e+a), np.abs(e)], 1), ds, pl), 0, 1, SEVEN))
            g = 100*(1-(W*np.abs(e+kk)).sum(1)/(W*np.abs(e)).sum(1)); print(f'  fitted on {src}, camera {c}: {orig} | {D.t((g[0], *np.percentile(g[1:], [2.5, 97.5])))}')
        print(f'  constants ({src}): '+', '.join(f'{s} {k0[s]:.3f}' for s in SEVEN))
    print('stored experiments/X22_table5_uncut/after.out.txt part 4: cut U 4.3 [0.1, 8.7]; cut K -21.2 [-27.0, -16.1]; whole U 5.3 [1.3, 9.5]; whole K -17.6 [-22.7, -13.0] (N627, printed in S8 as 17.6% [13.0, 22.7])')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
