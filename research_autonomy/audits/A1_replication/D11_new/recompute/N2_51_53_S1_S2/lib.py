"""Place means, stratified place bootstrap, exact enumeration, percentile helpers."""
import numpy as np, itertools, math
from scipy import stats as sst

SEEDS = list(range(1, 11))
B = 1000

def place_means(vals, labels):
    """vals: dict name->per-photo array; labels: per-photo labels. Returns (labels_sorted, dict name->per-place mean array)."""
    labs = np.asarray(labels)
    u, inv = np.unique(labs, return_inverse=True)
    cnt = np.bincount(inv)
    out = {}
    for k, v in vals.items():
        out[k] = np.bincount(inv, weights=np.asarray(v, float)) / cnt
    return u, out

def boot_weights(n, rng, b=B):
    idx = rng.integers(0, n, size=(b, n))
    W = np.zeros((b, n))
    np.add.at(W, (np.repeat(np.arange(b), n), idx.ravel()), 1.0)
    return W / n

def wmean(W, x):
    # W: (b, n) weights summing to 1; x: (n,)
    return W @ x

# ---------- statistics on place-level arrays with weights (vectorised over draws) ----------
def c_stat(W, a, b):
    mab = W @ (a * b); ma2 = W @ (a * a); mb2 = W @ (b * b)
    with np.errstate(invalid='ignore', divide='ignore'):
        return 2 * mab / (ma2 + mb2)

def cplace_stat(W, a, b):
    ma = W @ a; mb = W @ b
    cov = W @ (a * b) - ma * mb
    va = W @ (a * a) - ma ** 2
    vb = W @ (b * b) - mb ** 2
    with np.errstate(invalid='ignore', divide='ignore'):
        return 2 * cov / (va + vb)

def cov_var(W, a, b):
    ma = W @ a; mb = W @ b
    cov = W @ (a * b) - ma * mb
    va = W @ (a * a) - ma ** 2
    vb = W @ (b * b) - mb ** 2
    return cov, va, vb

def rmse_cut_vs_better(W, a, b):
    ra = np.sqrt(W @ (a * a)); rb = np.sqrt(W @ (b * b))
    m = (a + b) / 2
    rm = np.sqrt(W @ (m * m))
    with np.errstate(invalid='ignore', divide='ignore'):
        return 100 * (1 - rm / np.minimum(ra, rb))

def point_w(n):
    return np.full((1, n), 1.0 / n)

# ---------- exact enumeration ----------
def exact_weights(n):
    """All multisets of size n from n places: returns (W (m,n) normalised weights, counts (m,) int number of ordered draws)."""
    rows = []; cnts = []
    fact = [math.factorial(i) for i in range(n + 1)]
    for comb in itertools.combinations_with_replacement(range(n), n):
        k = np.bincount(comb, minlength=n)
        rows.append(k / n)
        c = fact[n]
        for ki in k:
            c //= fact[ki]
        cnts.append(c)
    return np.array(rows), np.array(cnts, dtype=np.int64)

def weighted_percentiles(vals, cnts, q):
    """numpy percentile methods on the expanded array of ordered draws (equal chance). NaNs dropped."""
    ok = ~np.isnan(vals)
    v = vals[ok]; c = cnts[ok]
    o = np.argsort(v, kind='stable'); v = v[o]; c = c[o]
    C = np.cumsum(c); N = int(C[-1])
    def at(i):
        return v[np.searchsorted(C, i, side='right')]
    h = (N - 1) * q / 100.0
    lo_i = int(math.floor(h)); hi_i = int(math.ceil(h))
    lo = at(lo_i); hi = at(hi_i)
    near_i = int(np.around(h))
    return {'linear': float(lo + (h - lo_i) * (hi - lo)), 'lower': float(lo), 'higher': float(hi),
            'nearest': float(at(near_i)), 'midpoint': float((lo + hi) / 2)}

def exact_interval(vals, cnts):
    lo = weighted_percentiles(vals, cnts, 2.5)
    hi = weighted_percentiles(vals, cnts, 97.5)
    return lo, hi

def seeds_summary(los, his):
    los = np.array(los); his = np.array(his)
    return dict(lo=float(los.mean()), hi=float(his.mean()), lo_sd=float(los.std(ddof=1)), hi_sd=float(his.std(ddof=1)), n_seeds=len(los), B=B)

def t_interval(vals, level=.95):
    v = np.asarray(vals, float); k = len(v)
    m = v.mean(); s = v.std(ddof=1)
    t = sst.t.ppf(1 - (1 - level) / 2, k - 1)
    return m, m - t * s / np.sqrt(k), m + t * s / np.sqrt(k)

def t_prediction(vals, level=.95):
    v = np.asarray(vals, float); k = len(v)
    m = v.mean(); s = v.std(ddof=1)
    t = sst.t.ppf(1 - (1 - level) / 2, k - 1)
    return m - t * s * np.sqrt(1 + 1 / k), m + t * s * np.sqrt(1 + 1 / k)
