"""L01 check: S8 '(constants fitted on whole photos of the other sets) do more harm with it (17.6% [13.0, 22.7])' = code/x22/after.py part 4, which fits the seven constants once on the data and keeps them fixed in every draw.
Here the same with the constants fitted again in every draw (as paper_numbers_2 B4 / e28_without_diode_2.own_constant do for 4.2% [.6, 8.5]), on the same draws of places."""
import sys
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path[:0] = [RA + '/code/x22', RA + '/code/x12']
import numpy as np
import judge as J
D = J.D; SEVEN = D.SEVEN
P, ds, pl, *_ = D.read_public(); fn = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R = J.load(RA + '/results/x22', ds, fn); keys = list(zip(ds.tolist(), fn.tolist()))
was = {(m, c): P[m+J.KEY[c]] for m in J.FIVE for c in 'UK'}; new = {(m, c): np.array([was[m, c][j] if s == 'DIODE' else R[m, s, i, 'W', c]['e'] for j, (s, i) in enumerate(keys)], float) for m, c in was}
DR = D.DRAWS
# per-photo weights per draw, the draws of D.means (seed [SEED, i] for set i of SEVEN)
W = np.zeros((DR+1, len(ds)))
for i, s in enumerate(SEVEN):
    k = np.flatnonzero(ds == s); _, j, c = np.unique(pl[k], return_inverse=True, return_counts=True); n = len(c)
    w = np.vstack([np.ones(n), np.random.default_rng([D.SEED, i]).multinomial(n, np.full(n, 1/n), DR)])/n
    W[:, k] = w[:, j]/c[j]
def fit(e, Wsub):
    o = np.argsort(-e); c = np.cumsum(Wsub[:, o], 1); return -e[o][(c >= c[:, -1:]/2).argmax(1)]
for src, z in (('whole', new), ('cut', was)):
    eU = z['moge2', 'U']
    kk = np.zeros((DR+1, len(ds)))
    for i, s in enumerate(SEVEN):
        o = ds != s; kk[:, ds == s] = fit(eU[o], W[:, o])[:, None]
    for c in 'UK':
        e = new['moge2', c]
        a = (W*np.abs(e+kk)).sum(1)/7; b = (W*np.abs(e)).sum(1)/7; g = 100*(1-a/b)
        k0 = np.array([D.best_const(eU, ds, pl, [q for q in SEVEN if q != s]) for s in ds])
        a0 = D.means(np.stack([np.abs(e+k0), np.abs(e)], 1), ds, pl); g0 = D.gain(a0, 0, 1, SEVEN)
        print(f'fitted on {src} photos, used on whole photos, camera {c}: fixed constants (after.py) {D.t(g0)} | refitted in every draw {D.t((g[0], *np.percentile(g[1:], [2.5, 97.5])))}')
