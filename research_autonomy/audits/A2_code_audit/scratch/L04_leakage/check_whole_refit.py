"""L04 check 2: X22 after.py part 4 fits the 'other six' constants once (row 0) and keeps them fixed in every draw.
Here the same constants are fitted again in every draw (as paper_numbers_2 B4 and e28_without_diode_2 do), fitted on U errors, scored on U and K errors of the left-out set."""
import os, sys
import numpy as np
RA = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..'))
sys.path.insert(0, RA+'/code/x22'); sys.path.insert(0, RA+'/code/x12')
import judge as J
D = J.D


def refit(efit, escore, ds, pl, sets, draws, chunk=1000):
    place, w = {}, {}
    for i, s in enumerate(D.SEVEN):
        if s in sets:
            _, j, c = np.unique(pl[ds == s], return_inverse=True, return_counts=True); n = len(c)
            place[s] = j, 1/c[j]; w[s] = np.vstack([np.ones(n), np.random.default_rng([D.SEED, i]).multinomial(n, np.full(n, 1/n), D.DRAWS)[:draws]])/n
    v = np.concatenate([-efit[ds == s] for s in sets]); sc = np.concatenate([escore[ds == s] for s in sets]); lab = np.concatenate([np.full((ds == s).sum(), q) for q, s in enumerate(sets)]); o = np.argsort(v, kind='stable'); v, sc, lab = v[o], sc[o], lab[o]; out = np.zeros(draws+1)
    for a in range(0, draws+1, chunk):
        W = np.hstack([w[s][a:a+chunk][:, place[s][0]]*place[s][1] for s in sets])[:, o]
        for q, s in enumerate(sets):
            c = np.cumsum(W*(lab != q), 1); k = v[(c >= c[:, -1:]/2).argmax(1)]; m = lab == q; out[a:a+chunk] += (W[:, m]*np.abs(k[:, None]+sc[m])).sum(1)/len(sets)
    return out


def main(argc: int, *argv: str) -> int:
    P, ds, pl, *_ = D.read_public(); fn = np.load(f'{J.ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R = J.load(argv[1], ds, fn); keys = list(zip(ds.tolist(), fn.tolist()))
    was = {(m, c): P[m+J.KEY[c]] for m in ('moge2',) for c in 'UK'}; new = {(m, c): np.array([was[m, c][j] if s == 'DIODE' else R[m, s, i, 'W', c]['e'] for j, (s, i) in enumerate(keys)], float) for m, c in was}
    for fit, z in (('fitted on cut photos', was), ('fitted on whole photos', new)):
        for c in 'UK':
            x = refit(z['moge2', 'U'], new['moge2', c], ds, pl, D.SEVEN, D.DRAWS); raw = D.mean(D.means(np.abs(new['moge2', c])[:, None], ds, pl), D.SEVEN)[:, 0]; g = 100*(1-x/raw)
            print(f'  {fit}, camera {c}, refitted in every draw: {D.t((g[0], *np.percentile(g[1:], [2.5, 97.5])))}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
