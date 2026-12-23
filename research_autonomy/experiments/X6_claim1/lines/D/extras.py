"""usage: python extras.py border|leave|pairs|allmodels|marks. My own code apart from final.data and final.matrices. All after the fact, exposed photos."""
import itertools, json, sys, time
sys.dont_write_bytecode = True
import numpy as np
import final as F

S = F.SETS


class Places:
    def __init__(self, sets, places):
        self.i = {s: np.flatnonzero(sets == s) for s in S}; self.p = {s: np.unique(places[self.i[s]], return_inverse=True)[1] for s in S}
        self.n = {s: np.bincount(self.p[s]) for s in S}

    def mean(self, s, X):                                       # photos of set s x q -> places x q
        X = X.reshape(len(X), -1); return np.stack([np.bincount(self.p[s], X[:, j])/self.n[s] for j in range(X.shape[1])], 1)

    def draws(self, s, B, rng):                                 # B x places, multinomial = places drawn with replacement
        G = len(self.n[s]); return rng.multinomial(G, np.full(G, 1/G), B)/G


def by_k(L, prefix=False):
    m = L.shape[1]; o = [[tuple(range(k))] if prefix else list(itertools.combinations(range(m), k)) for k in range(1, m+1)]
    W = np.zeros((m, sum(map(len, o)))); K = np.zeros((W.shape[1], m)); j = 0
    for k, sub in enumerate(o):
        for q in sub:
            W[list(q), j] = 1/len(q); K[j, k] = 1/len(sub); j += 1
    return W, K


def gains(M):
    return 100*(1-M[:, 1:]/M[:, :-1])


def show(x0, x, d=1):
    lo, hi = np.percentile(x, [2.5, 97.5], axis=0); return [f'{a:.{d}f} [{b:.{d}f}, {c:.{d}f}]' for a, b, c in zip(np.atleast_1d(x0), np.atleast_1d(lo), np.atleast_1d(hi))], np.atleast_1d(hi)


def main(argc, *argv):
    t = time.time(); what = argv[1]; E, sets, places, col = F.data(); P = Places(sets, places); out = {}
    if what == 'border':
        for c, n in (('K_main', 'line_average'), ('K_corr_maker', 'line_average'), ('K_corr_own', 'line_average'), ('K_main', 'one_member')):
            L = F.matrices(c, col)[n][0]; W, K = by_k(L); pm = {s: P.mean(s, np.abs(L[P.i[s]]@W)@K) for s in S}; rng = np.random.default_rng(31); G = []
            for _ in range(100):
                G.append(gains(np.mean([P.draws(s, 2000, rng)@pm[s] for s in S], 0)).astype(np.float32))
            hi = np.percentile(np.concatenate(G), 97.5, axis=0); b = np.array([np.percentile(g, 97.5, axis=0) for g in G])
            out[f'{c}:{n}'] = {'draws': 200000, 'upper_end': hi.tolist(), 'share_of_2000_draw_runs_below_3': (b < 3).mean(0).tolist(), 'range_over_100_runs': [b.min(0).tolist(), b.max(0).tolist()]}
            print(c, n, 'upper ends with 200,000 draws', np.round(hi, 3), '| share of 100 runs of 2,000 draws with upper end < 3:', (b < 3).mean(0))
    if what == 'leave':
        for c in ('K_main', 'K_corr_maker', 'K_corr_own', 'U_main', 'U_corr', 'K_models', 'U_models'):
            M = F.matrices(c, col); n = 'line_average' if 'line_average' in M else 'all_subsets'; L = M[n][0]; W, K = by_k(L); m = L.shape[1]
            pm = {s: P.mean(s, np.column_stack([np.abs(L[P.i[s]]@W)@K, (L[P.i[s]]**2).mean(1), (L[P.i[s]].sum(1)**2-(L[P.i[s]]**2).sum(1))/(m*(m-1))])) for s in S}
            rng = np.random.default_rng(32); D = {s: P.draws(s, 4000, rng)@pm[s] for s in S}
            for drop in (None, *S):
                q = [s for s in S if s != drop]; x0, x = np.mean([pm[s].mean(0) for s in q], 0)[None], np.mean([D[s] for s in q], 0); g, hi = show(gains(x0[:, :m])[0], gains(x[:, :m])); sh, _ = show(x0[:, m+1]/x0[:, m], x[:, m+1]/x[:, m], 2)
                fl = next((k+2 for k in range(m-1) if (hi[k:] < 3).all()), None); out[f'{c}: without {drop}'] = {'gain_pct': g, 'flat_from': fl, 'share': sh[0], 'curve': x0[0, :m].round(4).tolist()}
                if drop in (None, 'HAMMER') or 'main' in c or 'corr_maker' in c: print(c, n, 'without', drop, g, 'flat from', fl, 'share', sh[0], 'curve', x0[0, :m].round(3))
    if what == 'pairs':                                          # does the second model help less when it is a relative?
        for c in ('K_main', 'K_corr_maker', 'K_corr_own', 'U_main', 'U_corr'):
            lab = {r: n for n, v in F.T[c].items() for r in v}; R = list(lab); L = np.stack([col([r]) for r in R], 1); pr = list(itertools.combinations(range(len(R)), 2)); same = np.array([lab[R[a]] == lab[R[b]] for a, b in pr])
            pm = {s: P.mean(s, np.abs(np.column_stack([L[P.i[s]], *[(L[P.i[s]][:, a]+L[P.i[s]][:, b])/2 for a, b in pr]]))) for s in S}; rng = np.random.default_rng(33)
            f = lambda X: np.stack([100*(1-X[:, len(R)+j]/((X[:, a]+X[:, b])/2)) for j, (a, b) in enumerate(pr)], 1)
            x0, x = f(np.mean([pm[s].mean(0) for s in S], 0)[None]), f(np.mean([P.draws(s, 2000, rng)@pm[s] for s in S], 0))
            r = [show(z0, z)[0][0] for z0, z in ((x0[:, same].mean(1), x[:, same].mean(1)), (x0[:, ~same].mean(1), x[:, ~same].mean(1)), (x0[:, ~same].mean(1)-x0[:, same].mean(1), x[:, ~same].mean(1)-x[:, same].mean(1)))]
            out[c] = {'pairs_same': int(same.sum()), 'pairs_other': int((~same).sum()), 'gain_same_line': r[0], 'gain_other_line': r[1], 'difference': r[2]}; print(c, out[c])
    if what == 'allmodels':                                      # models in any order, all of them
        for c in ('K_main', 'U_main'):
            R = [r for v in F.T[c].values() for r in v]; L = np.stack([col([r]) for r in R], 1); W, K = by_k(L); pm = {s: P.mean(s, np.abs(L[P.i[s]]@W)@K) for s in S}; rng = np.random.default_rng(34)
            x0, x = np.mean([pm[s].mean(0) for s in S], 0)[None], np.mean([P.draws(s, 4000, rng)@pm[s] for s in S], 0); g, hi = show(gains(x0)[0], gains(x)); out[c] = {'models': len(R), 'curve': show(x0[0], x, 3)[0], 'gain_pct': g, 'flat_from': next((k+2 for k in range(len(g)) if (hi[k:] < 3).all()), None)}; print(c, out[c])
    if what == 'marks':                                          # A1 and A2 of the claim 1 plan: signed errors averaged in a place first, then two line averages
        rng = np.random.default_rng(35)
        for cond, sfx in (('no camera', ''), ('true camera', '_withK')):
            for name, a, b in (('MoGe line of the plan (MA, FG, MoGe-2) and Uni', ('metricanything_pointmap', 'foundationgeo', 'moge2'), F.UNI), ('MoGe line without FG, and Uni', ('metricanything_pointmap', 'moge2'), F.UNI)):
                L = np.stack([col([m+sfx for m in a]), col([m+sfx for m in b])], 1); print(cond, '|', name)
                for s in S:
                    e = P.mean(s, L[P.i[s]]); q = np.column_stack([e[:, 0]*e[:, 1], e**2]); x0, x = q.mean(0)[None], P.draws(s, 4000, rng)@q
                    cc = lambda z: z[:, 0]/((z[:, 1]+z[:, 2])/2); gg = lambda z: 100*(1-np.sqrt((z[:, 1]+z[:, 2]+2*z[:, 0])/4)/((np.sqrt(z[:, 1])+np.sqrt(z[:, 2]))/2)); co, _ = show(cc(x0), cc(x), 2); ga, _ = show(gg(x0), gg(x)); lc, lg = np.percentile(cc(x), 2.5), np.percentile(gg(x), 2.5)
                    v = {'places': len(e), 'c': co[0], 'gain_rms_pct': ga[0], 'A1 (lower end >= .10, no truth correction)': bool(lc >= .10), 'A2 (gain >= 5%, lower end > 0)': bool(gg(x0)[0] >= 5 and lg > 0), 'lower end >= .25': bool(lc >= .25)}; out[f'{cond} | {name} | {s}'] = v; print('  ', s, *v.values())
    json.dump(out, open(f'extra_{what}.json', 'w'), indent=1); print(what, round(time.time()-t, 1), 's')
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
