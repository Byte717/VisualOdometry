"""Averaging counted in model lines: LINES_SPEC.md, quantities 1 to 6. L = photos x answers (signed log size errors)."""
import itertools
import numpy as np

FLAT = 3.0


class Weights:
    """Photos equal in a place, places equal in a set, sets equal; `draws` resamples of places inside each set."""
    def __init__(self, sets, places, draws, seed, order):
        rng = np.random.default_rng(seed)
        self.order, self.draws, self.idx, self.pid, self.n, self.C = order, draws, {}, {}, {}, {}
        for s in order:
            i = np.flatnonzero(sets == s)
            _, p = np.unique(places[i], return_inverse=True)
            G = p.max()+1
            self.idx[s], self.pid[s], self.n[s] = i, p, np.bincount(p).astype(float)
            c = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(draws)])
            self.C[s] = np.vstack([np.ones(G), c]).astype(np.float64)/G      # row 0 = the data itself

    def place_mean(self, s, X):
        X = X.reshape(len(X), -1)
        return np.stack([np.bincount(self.pid[s], X[:, j])/self.n[s] for j in range(X.shape[1])], 1)

    def mean(self, s, X):
        """rows: data, then draws; X holds the photos of set s only."""
        return self.C[s]@self.place_mean(s, X)


def all_subsets(m):
    return [[c for c in itertools.combinations(range(m), k)] for k in range(1, m+1)]


def prefixes(m):
    return [[tuple(range(k))] for k in range(1, m+1)]


def ci(x):
    x = np.asarray(x)
    lo, hi = np.percentile(x[1:], [2.5, 97.5])
    return {'value': float(x[0]), 'lo': float(lo), 'hi': float(hi)}


def analyse(L, W, by_k):
    """by_k[k-1] = list of subsets of size k. Returns a JSON-ready dict."""
    m, K, S = L.shape[1], len(by_k), W.order
    B = np.zeros((m, sum(map(len, by_k))))
    ks = np.concatenate([[k]*len(b) for k, b in enumerate(by_k)]).astype(int)
    for j, sub in enumerate(itertools.chain(*by_k)):
        B[list(sub), j] = 1/len(sub)
    P = np.zeros((len(ks), K)); P[np.arange(len(ks)), ks] = 1/np.bincount(ks)[ks]     # subset -> mean over subsets of size k
    R = W.draws+1
    raw, sq, eq, eqf, single = ({s: None for s in S} for _ in range(5))
    c, v, c0, v0, mean_line = ({} for _ in range(5))
    for s in S:
        X = L[W.idx[s]]; A = X@B
        raw[s] = W.mean(s, np.abs(A)@P)
        sq[s] = W.mean(s, (A**2)@P)
        single[s] = W.mean(s, np.abs(X))
        mu = W.mean(s, X)                                   # set average of each line, in each draw
        mean_line[s] = mu
        q = (X**2).sum(1)
        v[s] = W.mean(s, q/m)[:, 0]
        c[s] = W.mean(s, (X.sum(1)**2-q)/(m*(m-1)))[:, 0]
        v0[s] = (mu**2).mean(1)
        c0[s] = (mu.sum(1)**2-(mu**2).sum(1))/(m*(m-1))
        # place part only: each line's set average moved to the mean over lines
        shift = (mu.mean(1, keepdims=True)-mu)@B            # draws x subsets
        w = W.C[s][:, W.pid[s]]/W.n[s][W.pid[s]]            # draws x photos
        out = np.empty((R, len(ks)))
        for r in range(R):
            nz = w[r] > 0
            out[r] = w[r][nz]@np.abs(A[nz]+shift[r])
        eq[s] = out@P
        eqf[s] = W.mean(s, np.abs(A+shift[0])@P)            # set averages held at their data value
    avg = lambda d: np.mean([d[s] for s in S], 0)
    ck, cv, cc0, cv0 = avg(c), avg(v), avg(c0), avg(v0)
    k = np.arange(1, K+1)
    ones = lambda x: np.asarray(x)[:, None]
    M, RMS = avg(raw), np.sqrt(avg(sq))
    un, me = np.sqrt(ones(cc0)+ones(cv-cc0)/k), np.sqrt(ones(ck)+ones(cv-ck)/k)
    scale = M[:, :1]/RMS[:, :1]

    def curve(X):
        return [ci(X[:, j]) for j in range(X.shape[1])]

    def gains(X):
        out = {}
        for j in range(1, X.shape[1]):
            g = ci(100*(1-X[:, j]/X[:, j-1])); g['flat'] = bool(g['hi'] < FLAT); out[str(j+1)] = g
        return out

    def block(X):
        return {'curve': curve(X), 'gain_pct': gains(X), 'total_gain_pct_last_vs_first': ci(100*(1-X[:, -1]/X[:, 0]))}
    res = {
        'n_answers': m, 'subsets_per_k': [len(b) for b in by_k],
        '1_with_set_averages': {'all_sets': block(M), 'per_set': {s: block(raw[s]) for s in S}},
        '2_place_part_only': {'all_sets': block(avg(eq)), 'per_set': {s: block(eq[s]) for s in S},
                              'all_sets_with_set_averages_held_fixed_in_draws': block(avg(eqf))},
        '3_shared_share': {
            'all_sets': {'share_c_over_v': ci(ck/cv), 'c': ci(ck), 'v': ci(cv), 'c0': ci(cc0), 'v0': ci(cv0),
                         'share_from_set_averages_c0_over_v': ci(cc0/cv), 'extra_share_inside_sets': ci((ck-cc0)/(cv-cv0)),
                         'mean_of_the_per_set_shares': ci(np.mean([c[s]/v[s] for s in S], 0))},
            'per_set': {s: {'share_c_over_v': ci(c[s]/v[s]), 'c': ci(c[s]), 'v': ci(v[s]), 'c0': ci(c0[s]), 'v0': ci(v0[s]),
                            'share_from_set_averages_c0_over_v': ci(c0[s]/v[s]),
                            'extra_share_inside_sets': ci((c[s]-c0[s])/(v[s]-v0[s])) if np.all(v[s]-v0[s] > 0) else None} for s in S}},
        '4_expected': {
            'rms_measured': block(RMS), 'rms_if_unrelated_beyond_set_averages': block(un), 'rms_with_measured_c': block(me),
            'mean_abs_if_unrelated_beyond_set_averages': block(un*scale), 'mean_abs_with_measured_c': block(me*scale),
            'limit_many_answers_rms_unrelated': ci(np.sqrt(np.maximum(cc0, 0))), 'limit_many_answers_rms_measured_c': ci(np.sqrt(np.maximum(ck, 0))),
            'limit_many_answers_mean_abs_unrelated': ci(np.sqrt(np.maximum(cc0, 0))*scale[:, 0]), 'limit_many_answers_mean_abs_measured_c': ci(np.sqrt(np.maximum(ck, 0))*scale[:, 0]),
            'per_set_point_values': {s: {'rms_measured': np.sqrt(sq[s][0]).tolist(),
                                         'rms_if_unrelated_beyond_set_averages': np.sqrt(np.maximum(c0[s][0]+(v[s][0]-c0[s][0])/k, 0)).tolist(),
                                         'rms_with_measured_c': np.sqrt(np.maximum(c[s][0]+(v[s][0]-c[s][0])/k, 0)).tolist()} for s in S}},
        'each_answer_alone_mean_abs': {'all_sets': curve(avg(single)), 'per_set': {s: curve(single[s]) for s in S}},
        'each_answer_set_average': {s: curve(mean_line[s]) for s in S},
    }
    return res
