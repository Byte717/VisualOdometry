"""Skeptic check of B05 (after.py part 4, N627): constants fitted on the other six sets held fixed vs fitted again in every draw.
Own implementation of the draws (same rng streams as e28_without_diode.means: rng [SEED, set index], multinomial over places, 10,000 draws).
Read-only use of code/x22/judge.py (loader) and code/x12/e28_without_diode.py (read_public, SEED)."""
import os
import sys
import numpy as np
RA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', '..'))
sys.path.insert(0, f'{RA}/code/x22')
import judge as J
D = J.D
SEVEN = D.SEVEN


def main(argc: int, *argv: str) -> int:
    P, ds, pl, *_ = D.read_public(); fn = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R = J.load(f'{RA}/results/x22', ds, fn); keys = list(zip(ds.tolist(), fn.tolist()))
    was = {c: P['moge2'+J.KEY[c]] for c in 'UK'}
    new = {c: np.array([was[c][j] if s == 'DIODE' else R['moge2', s, i, 'W', c]['e'] for j, (s, i) in enumerate(keys)], float) for c in 'UK'}
    ND = D.DRAWS
    if argc > 1: D.SEED = int(argv[1]); print(f'seed {D.SEED}')
    # per-set place index, place counts, multiplicity matrices (draws+1) x places
    info = {}
    for i, s in enumerate(SEVEN):
        k = np.flatnonzero(ds == s); _, j, c = np.unique(pl[k], return_inverse=True, return_counts=True); n = len(c)
        mult = np.vstack([np.ones(n), np.random.default_rng([D.SEED, i]).multinomial(n, np.full(n, 1/n), ND)])
        info[s] = dict(idx=k, j=j, c=c, n=n, mult=mult)

    def photo_w(s, rows):  # (len(rows), photos of s): place multiplicity / n / photos in place
        f = info[s]; return f['mult'][rows][:, f['j']]/f['n']/f['c'][f['j']]

    def fit(eU, s_out, rows):
        """weighted median of -eU over the other six sets, per draw in rows; sets equal, places equal, photos equal in a place."""
        oth = [q for q in SEVEN if q != s_out]
        x = np.concatenate([-eU[info[q]['idx']] for q in oth]); o = np.argsort(x, kind='stable'); x = x[o]
        W = np.hstack([photo_w(q, rows) for q in oth])[:, o]; cw = np.cumsum(W, 1)
        return x[(cw >= cw[:, -1:]/2).argmax(1)]

    def score(eK, s, k, r0=0):  # mean over places of mean |eK + k| per draw; k: (rows,) for draws r0 .. r0+rows-1
        f = info[s]; e = eK[f['idx']]; rows = len(k)
        a = np.abs(e[None, :]+k[:, None])  # rows x photos
        S = np.zeros((rows, f['n'])); np.add.at(S.T, f['j'], a.T)
        return (f['mult'][r0:r0+rows]*(S/f['c'][None, :])).sum(1)/f['n']

    def base(eK, s):
        f = info[s]; e = np.abs(eK[f['idx']]); S = np.bincount(f['j'], e, f['n']); return f['mult']@(S/f['c'])/f['n']

    T = lambda g: f'{g[0]:.1f} [{np.percentile(g[1:], 2.5):.1f}, {np.percentile(g[1:], 97.5):.1f}]'
    out = []
    for fitname, z in (('cut', was), ('whole', new)):
        k0 = {s: D.best_const(z['U'], ds, pl, [q for q in SEVEN if q != s]) for s in SEVEN}
        mine0 = {s: float(fit(z['U'], s, np.array([0]))[0]) for s in SEVEN}
        assert all(abs(k0[s]-mine0[s]) < 1e-12 for s in SEVEN), (k0, mine0)
        out.append(f'fitted on {fitname} U, constants (row 0): '+', '.join(f'{s} {k0[s]:.4f}' for s in SEVEN))
        # brute-force check of the weighted median on a few draws: no candidate gives a lower weighted mean |e+k|
        for s in ('KITTI', 'HAMMER'):
            rows = np.array([0, 1, 2, 777]); kk = fit(z['U'], s, rows); oth = [q for q in SEVEN if q != s]
            x = np.concatenate([-z['U'][info[q]['idx']] for q in oth]); W = np.hstack([photo_w(q, rows) for q in oth])
            for r in range(len(rows)):
                obj = lambda k: (W[r]*np.abs(x-k)).sum(); cand = np.unique(x); best = min(obj(v) for v in cand)
                assert obj(kk[r]) <= best+1e-12, (s, r)
        for c in 'UK':
            eK = new[c]; fixed = np.zeros(ND+1); refit = np.zeros(ND+1); b = np.zeros(ND+1)
            for s in SEVEN:
                b += base(eK, s)/7
                fixed += score(eK, s, np.full(ND+1, k0[s]))/7
                assert np.allclose(score(eK, s, np.full(ND+1, k0[s])), D.means(np.abs(eK+k0[s])[:, None], ds, pl, sets=SEVEN)[s][:, 0], atol=1e-12)
                ks = np.concatenate([fit(z['U'], s, np.arange(a, min(a+1000, ND+1))) for a in range(0, ND+1, 1000)])
                assert abs(ks[0]-k0[s]) < 1e-12
                refit += np.concatenate([score(eK, s, ks[a:a+1000], a) for a in range(0, ND+1, 1000)])/7
            gf, gr = 100*(1-fixed/b), 100*(1-refit/b)
            out.append(f'  fitted on {fitname} photos, camera {c}: fixed {T(gf)} | refit {T(gr)}' + (f' | share of refit draws with harm <= 6.7: {np.mean(-gr[1:] <= 6.7)*100:.2f}%' if c == 'K' else ''))
    # .0407 on whole photos, camera K, for comparison
    b = np.zeros(ND+1); w = np.zeros(ND+1)
    for s in SEVEN: b += base(new['K'], s)/7; w += score(new['K'], s, np.full(ND+1, J.CONST))/7
    out.append(f'.0407 on whole photos, camera K: {T(100*(1-w/b))}')
    print('\n'.join(out)); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
