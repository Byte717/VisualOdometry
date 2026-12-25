"""Many-draw limit of X22 seven-set gains, ETH3D relief_2 merged into relief or not. Usage: x22_limit.py <merge 0|1> <nseeds>"""
import sys, numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path[:0] = [RA+'/code/x22', RA+'/code/x12']
import judge as J
D = J.D


def main(argc: int, *argv: str) -> int:
    merge, ns = int(argv[1]), int(argv[2])
    P, ds, pl, *_ = D.read_public(); fn = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str)
    if merge: pl = np.where((ds == 'ETH3D') & (pl == 'relief_2'), 'relief', pl)
    R = J.load(f'{RA}/results/x22', ds, fn); was = {(m, c): P[m+J.KEY[c]] for m in J.FIVE for c in 'UK'}
    new = {q: np.array([was[q][j] if s == 'DIODE' else R[q[0], s, i, 'W', q[1]]['e'] for j, (s, i) in enumerate(zip(ds.tolist(), fn.tolist()))], float) for q in was}
    out = {}
    for seed in range(ns):
        D.SEED = 20261223+seed if seed else 20261223
        for w, E in (('cut', was), ('whole', new)):
            for setname, sets in (('seven', D.SEVEN), ('six', J.SIX)):
                A, _ = J.table(E, ds, pl, sets)
                for k, v in A.items(): out.setdefault((w, setname, k), []).append(v)
    # D.gain returns (g0, lo, hi) from one seed; pool by averaging ends is approximate, so also recompute pooled ends below
    for k in sorted(out):
        if k[2][0] in ('U', 'K') or k[2][0] == 'U+':
            v = np.array(out[k]); print(k, 'first seed %.2f [%.2f, %.2f]' % tuple(v[0]), '| mean of ends over %d seeds [%.2f, %.2f], min/max low %.2f/%.2f' % (len(v), v[:, 1].mean(), v[:, 2].mean(), v[:, 1].min(), v[:, 1].max()))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
