"""Shared helpers for the N3_54_56_S3_S5_6 blind recomputation (written from the paper's section 3 only)."""
import gzip, json, math, itertools
import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
T975 = {6: 2.4469118511449692, 5: 2.5705818366147395, 4: 2.7764451051977987}


def place_of(s, pid, diode='scans'):
    """Paper section 3.1: NYUv2 157 blocks of 8 photo numbers, DDAD 50 blocks of 80 frame numbers,
    DIODE 20 scans (or 6 scenes, S5), HAMMER 7 scenes, KITTI drives, ETH3D scenes, iBims-1 single photos."""
    if s == 'NYUv2':
        return str(int(pid) // 8)
    if s == 'DDAD':
        return str(int(pid.split('/')[1]) // 80)
    if s == 'DIODE':
        parts = pid.split('/')
        if parts[0] == 'val':
            parts = parts[1:]
        return '/'.join(parts[:3] if diode == 'scans' else parts[:2])
    if s == 'HAMMER':
        return pid.split('_')[0]
    if s in ('KITTI', 'ETH3D'):
        return pid.split('/')[0]
    return pid


class SetData:
    def __init__(self, ids, places):
        self.ids = list(ids)
        labs = sorted(set(places))
        self.labels = labs
        idx = {l: i for i, l in enumerate(labs)}
        self.pidx = np.array([idx[p] for p in places])
        self.P = len(labs)
        self.npl = np.bincount(self.pidx, minlength=self.P).astype(float)
        # incidence matrix photo -> place, rows normalised so that photos count equally within a place
        self.inc = np.zeros((len(self.ids), self.P))
        self.inc[np.arange(len(self.ids)), self.pidx] = 1.0 / self.npl[self.pidx]

    def place_mean(self, v):
        """v: (..., n_photos) -> (..., P) mean over photos within each place."""
        return v @ self.inc


class Bench:
    """sets: dict name -> SetData ; err: dict model -> dict set -> np.array aligned to SetData.ids"""

    def __init__(self):
        self.sets = {}
        self.err = {}

    def add_set(self, s, ids, places):
        self.sets[s] = SetData(ids, places)

    def add(self, model, s, e):
        self.err.setdefault(model, {})[s] = np.asarray(e, float)

    def subset(self, s, keep_ids):
        """restrict set s to keep_ids (lost photos left out for all)."""
        sd = self.sets[s]
        pos = {p: i for i, p in enumerate(sd.ids)}
        sel = np.array([pos[i] for i in keep_ids])
        places = [sd.labels[sd.pidx[j]] for j in sel]
        self.sets[s] = SetData([sd.ids[j] for j in sel], places)
        for m in self.err:
            if s in self.err[m]:
                self.err[m][s] = self.err[m][s][sel]


def load_npz(diode='scans', weight='places'):
    z = np.load(ROOT + '/results/dimed_errors/errors_44runs.npz')
    E, runs, ds, pl, fn = z['E'], list(z['runs']), z['ds'], z['pl'], z['fn']
    b = Bench()
    for s in SEVEN:
        m = np.where(ds == s)[0]
        ids = [str(x) for x in fn[m]]
        if weight == 'photos' or (weight == 's5_photos' and s in ('NYUv2', 'DDAD')):
            places = ids
        else:
            places = [place_of(s, i, diode) for i in ids]
        b.add_set(s, ids, places)
        for j, r in enumerate(runs):
            b.add(str(r), s, E[m, j])
    return b, z


def draws(bench, sets, B, seed):
    rng = np.random.default_rng(seed)
    W = {}
    for s in sets:
        P = bench.sets[s].P
        W[s] = rng.multinomial(P, np.full(P, 1.0 / P), size=B).astype(float)
    return W


def ones(bench, sets):
    return {s: np.ones((1, bench.sets[s].P)) for s in sets}


def M_set_fixed(bench, model, s, W, c=0.0):
    sd = bench.sets[s]
    pm = sd.place_mean(np.abs(bench.err[model][s] + c))
    return (W[s] @ pm) / sd.P


def M_fixed(bench, model, sets, W, c=0.0):
    return np.mean([M_set_fixed(bench, model, s, W, c) for s in sets], axis=0)


def wmedian_rows(vals, Wt):
    """vals sorted ascending (N,), Wt (B,N) nonneg weights -> minimiser of sum w|x - v| per row."""
    cum = np.cumsum(Wt, axis=1)
    tot = cum[:, -1:]
    half = tot / 2.0
    eps = 1e-12 * tot
    k = (cum < half - eps).sum(1)
    k2 = (cum <= half + eps).sum(1)
    k2 = np.minimum(k2, len(vals) - 1)
    return 0.5 * (vals[k] + vals[k2])


def photo_weights(bench, sets, W, fit_sets):
    """(B, N) weights over concatenated photos of `sets`: photos equal in a place, places in a set, sets equal;
    zero outside fit_sets."""
    cols = []
    for s in sets:
        sd = bench.sets[s]
        if s in fit_sets:
            w = W[s][:, sd.pidx] / (sd.P * sd.npl[sd.pidx])
        else:
            w = np.zeros((next(iter(W.values())).shape[0], len(sd.ids)))
        cols.append(w)
    return np.concatenate(cols, axis=1)


def fit_const(bench, model, sets, W, fit_sets, chunk=1000):
    """constant c minimising the weighted mean |e + c| over fit_sets, per draw."""
    e = np.concatenate([bench.err[model][s] for s in sets])
    order = np.argsort(-e)
    vals = (-e)[order]
    B = next(iter(W.values())).shape[0]
    out = np.empty(B)
    for a in range(0, B, chunk):
        Wc = {s: W[s][a:a + chunk] for s in sets}
        pw = photo_weights(bench, sets, Wc, fit_sets)[:, order]
        out[a:a + chunk] = wmedian_rows(vals, pw)
    return out


def M_set_varc(bench, model, s, W, c, chunk=1000):
    """M for set s with a per-draw constant c (B,)."""
    sd = bench.sets[s]
    e = bench.err[model][s]
    B = W[s].shape[0]
    out = np.empty(B)
    for a in range(0, B, chunk):
        cc = c[a:a + chunk]
        pm = sd.place_mean(np.abs(e[None, :] + cc[:, None]))
        out[a:a + chunk] = (W[s][a:a + chunk] * pm).sum(1) / sd.P
    return out


def own_const_M(bench, model, sets, W):
    """Own constant per target set fitted on the other sets of `sets` (refitted in every draw).
    returns per-set M (dict set -> (B,)) and constants."""
    Ms, cs = {}, {}
    for s in sets:
        others = [t for t in sets if t != s]
        c = fit_const(bench, model, sets, W, others)
        cs[s] = c
        Ms[s] = M_set_varc(bench, model, s, W, c)
    return Ms, cs


def gain(Mx, Mref):
    return 100.0 * (1.0 - Mx / Mref)


def pct(x, q=(2.5, 97.5)):
    return [float(np.percentile(x, qq)) for qq in q]


def tint(g):
    g = np.asarray(g, float)
    n = len(g)
    m = g.mean()
    h = T975[n - 1] * g.std(ddof=1) / math.sqrt(n)
    return float(m), float(m - h), float(m + h)


def word(lo, hi):
    return 'ahead' if lo > 0 else ('behind' if hi < 0 else 'not shown')


# ---------- exact distribution of a redraw of P places ----------
def compositions(P):
    for c in itertools.combinations(range(2 * P - 1), P - 1):
        prev = -1
        out = []
        for x in c:
            out.append(x - prev - 1)
            prev = x
        out.append(2 * P - 1 - prev - 1)
        yield out


def exact_draws(P):
    """all multisets of P places drawn with replacement, as count vectors, with integer numbers of
    ordered draws (sum = P**P)."""
    Cs = np.array(list(compositions(P)), dtype=float)
    fP = math.factorial(P)
    cnt = np.array([fP // math.prod(math.factorial(int(m)) for m in row) for row in Cs], dtype=np.int64)
    return Cs, cnt


def exact_pct(vals, cnt, q):
    """numpy-style percentiles of the N = sum(cnt) equally likely ordered draws."""
    order = np.argsort(vals, kind='stable')
    v = vals[order]
    c = np.cumsum(cnt[order])
    N = int(c[-1])

    def stat(k):  # order statistic k (0-based)
        return float(v[np.searchsorted(c, k + 1)])

    out = {}
    h = (N - 1) * q
    lo, hi = math.floor(h), math.ceil(h)
    vlo, vhi = stat(lo), stat(hi)
    out['linear'] = vlo + (h - lo) * (vhi - vlo)
    out['lower'] = vlo
    out['higher'] = vhi
    out['nearest'] = stat(int(np.round(h)))
    out['midpoint'] = 0.5 * (vlo + vhi)
    return out


def seeds_interval(fn, nseeds=10, B=1000, base=1000):
    """fn(seed, B) -> array of B draws; returns mean/sd over seeds of percentile ends."""
    los, his = [], []
    for k in range(nseeds):
        x = fn(base + k, B)
        lo, hi = pct(x)
        los.append(lo)
        his.append(hi)
    return float(np.mean(los)), float(np.mean(his)), float(np.std(los, ddof=1)), float(np.std(his, ddof=1))


def jload_gz(p):
    with gzip.open(p, 'rt') as f:
        for line in f:
            yield json.loads(line)
