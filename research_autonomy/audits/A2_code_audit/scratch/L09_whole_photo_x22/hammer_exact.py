"""L09: HAMMER, change of c_place from cut to whole over all 7^7 paired draws (shared.py used 10,000 random ones).
usage: python hammer_exact.py <RA root>"""
import itertools, sys
import numpy as np
def main(argc, *argv):
    sys.path.insert(0, f'{argv[1]}/code/x22'); import judge as J, shared as S
    P, ds, pl, *_ = J.D.read_public(); fn = np.load(f'{J.ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R = J.load(f'{argv[1]}/results/x22', ds, fn); keys = list(zip(ds.tolist(), fn.tolist()))
    was = {(m, c): P[m+J.KEY[c]] for m in J.FIVE for c in 'UK'}; new = {(m, c): np.array([was[m, c][j] if s == 'DIODE' else R[m, s, i, 'W', c]['e'] for j, (s, i) in enumerate(keys)], float) for m, c in was}
    I = np.array(list(itertools.product(range(7), repeat=7)))
    for c in 'UK':
        T = [np.array([[np.mean([z[m, c][(ds == 'HAMMER') & (pl == g)].mean() for m in L]) for L in S.LINES] for g in np.unique(pl[ds == 'HAMMER'])]) for z in (was, new)]
        with np.errstate(all='ignore'):
            a, b = (S.share(t[I]) for t in T); d = b[:, 1]-a[:, 1]
        print(c, 'c_place whole minus cut, exact:', f'{(S.share(T[1])[1]-S.share(T[0])[1]):+.3f} [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]', 'nan draws', int(np.isnan(d).sum()))
    return 0
if __name__ == '__main__':
    argv = sys.argv; exit(main(len(argv), *argv))
