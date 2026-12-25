"""Helpers for the G05 blind recomputation (audit A1). Written from the paper's
section 3 only. Loads raw per-photo errors, builds place errors, computes c,
c_place, truth scatter, RMSE and bootstrap / exact intervals."""
import gzip
import json
import math
import itertools
import functools
from fractions import Fraction

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
NPZ = RA + '/results/dimed_errors/errors_44runs.npz'
REC = RA + '/experiments/R2/gate1_records/'
X22 = RA + '/results/x22/records.jsonl.gz'

SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
THREE = ['ZEDD', 'RELLIS-3D', 'FIORD']
TEN = ['iBims-1', 'DDAD', 'HAMMER', 'FIORD', 'ZEDD', 'NYUv2', 'DIODE', 'ETH3D', 'RELLIS-3D', 'KITTI']
MODELS = ['moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d']
EXACT_MAX = 10   # paper: sets with ten places or fewer get exact intervals


def place_of(ds, p):
    if ds == 'NYUv2':
        return str(int(p) // 8)          # blocks of 8 photo numbers
    if ds == 'DDAD':
        return str(int(p.split('/')[1]) // 80)   # blocks of 80 frame numbers
    return p                              # iBims-1 photo, DIODE scan, scenes, drives


def place_table(photo_rows):
    """photo_rows: list of (place, {model: e}). Returns (places, P) with P[place, model]
    = mean of e over the place's photos (photos equal within a place)."""
    places = sorted(set(p for p, _ in photo_rows))
    idx = {p: i for i, p in enumerate(places)}
    S = np.zeros((len(places), len(MODELS)))
    N = np.zeros(len(places))
    for p, d in photo_rows:
        S[idx[p]] += [d[m] for m in MODELS]
        N[idx[p]] += 1
    return places, S / N[:, None]


def load_published(withK=False):
    z = np.load(NPZ, allow_pickle=False)
    runs = list(z['runs'])
    cols = [runs.index(m + ('_withK' if withK else '')) for m in MODELS]
    E = z['E'][:, cols]
    out = {}
    for d in SEVEN:
        m = z['ds'] == d
        rows = [(place_of(d, p), dict(zip(MODELS, e))) for p, e in zip(z['pl'][m], E[m])]
        out[d] = place_table(rows)
    return out


def load_own(cam='U', rellis_file='rellis'):
    out = {}
    for d, f in [('ZEDD', 'zedd'), ('RELLIS-3D', rellis_file), ('FIORD', 'fiord')]:
        by = {}
        for line in gzip.open(REC + f + '.jsonl.gz', 'rt'):
            r = json.loads(line)
            arm, c = r['arm'].rsplit('/', 1)
            if c != cam or arm not in MODELS:
                continue
            by.setdefault(r['id'], [r['scene'], {}])[1][arm] = r['e_med']
        rows = [(v[0], v[1]) for v in by.values()]
        assert all(len(v[1]) == 4 for v in by.values())
        out[d] = place_table(rows)
    return out


def load_whole(cam='U', frame='W'):
    by = {}
    for line in gzip.open(X22, 'rt'):
        r = json.loads(line)
        if r['frame'] != frame or r['cam'] != cam or r['model'] not in MODELS:
            continue
        by.setdefault((r['set'], r['id']), [r['place'], {}])[1][r['model']] = r['e']
    out = {}
    for (s, i), v in by.items():
        assert len(v[1]) == 4
        out.setdefault(s, []).append((v[0], v[1]))
    return {s: place_table(rows) for s, rows in out.items()}


# ---------- line errors ----------
def lines(P, drop=None):
    """a = MoGe line (MoGe-2, MetricAnything), b = Uni line (UniDepthV2-L, UniK3D-L).
    drop: model name left out of its line."""
    moge = [0, 1]
    uni = [2, 3]
    if drop is not None:
        j = MODELS.index(drop)
        moge = [k for k in moge if k != j]
        uni = [k for k in uni if k != j]
    return P[:, moge].mean(1), P[:, uni].mean(1)


# ---------- statistics with place weights W (rows sum to 1) ----------
def stats(a, b, W):
    """W: (B, n) weights. Returns dict of arrays (B,)."""
    W = np.atleast_2d(W)
    Ma = W @ a
    Mb = W @ b
    Saa = W @ (a * a)
    Sbb = W @ (b * b)
    Sab = W @ (a * b)
    m = (a + b) / 2
    Smm = W @ (m * m)
    va = Saa - Ma ** 2
    vb = Sbb - Mb ** 2
    cov = Sab - Ma * Mb
    # numerical floor for exact zeros (degenerate draws: one distinct place)
    va = np.where(np.abs(va) < 1e-15, 0.0, va)
    vb = np.where(np.abs(vb) < 1e-15, 0.0, vb)
    cov = np.where(np.abs(cov) < 1e-15, 0.0, cov)
    with np.errstate(invalid='ignore', divide='ignore'):
        c = 2 * Sab / (Saa + Sbb)
        cp = 2 * cov / (va + vb)
        Vp = (va + vb) / 2
        smax2 = np.minimum(va, vb)
        part = smax2 / Vp
    degenerate = (va + vb) == 0
    return dict(c=c, cp=cp, cov=cov, va=va, vb=vb, Vp=Vp, smax2=smax2, part=part,
                msa=Saa, msb=Sbb, msm=Smm, degenerate=degenerate)


def full_weights(n):
    return np.full((1, n), 1.0 / n)


def boot_weights(n, B, rng):
    idx = rng.integers(0, n, size=(B, n))
    C = np.zeros((B, n))
    np.add.at(C, (np.repeat(np.arange(B), n), idx.ravel()), 1)
    return C / n


@functools.lru_cache(maxsize=None)
def compositions(n):
    """All count vectors k (len n, sum n) with multinomial multiplicity n!/prod(k!)."""
    out = []
    mult = []
    fact = [math.factorial(i) for i in range(n + 1)]
    for bars in itertools.combinations(range(2 * n - 1), n - 1):
        prev = -1
        k = []
        for b in bars:
            k.append(b - prev - 1)
            prev = b
        k.append(2 * n - 1 - prev - 1)
        out.append(k)
        m = fact[n]
        for x in k:
            m //= fact[x]
        mult.append(m)
    K = np.array(out, dtype=float)
    assert sum(mult) == n ** n
    return K / n, np.array(mult, dtype=object)


def exact_percentiles(values, mult, qs=(2.5, 97.5)):
    """Percentiles of the expanded list in which each value appears mult times,
    under numpy's linear/lower/higher/nearest/midpoint definitions. NaN values
    (degenerate draws) are left out. Returns {q: {method: value}}, n_used, n_nan."""
    values = np.asarray(values, dtype=float)
    ok = ~np.isnan(values)
    v = values[ok]
    w = [int(x) for x, o in zip(mult, ok) if o]
    n_nan = sum(int(x) for x, o in zip(mult, ok) if not o)
    order = np.argsort(v, kind='mergesort')
    v = v[order]
    w = [w[i] for i in order]
    cum = []
    s = 0
    for x in w:
        s += x
        cum.append(s)
    N = s

    def at(k):  # value at expanded sorted index k (0-based)
        lo, hi = 0, len(cum) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cum[mid] > k:
                hi = mid
            else:
                lo = mid + 1
        return v[lo]

    res = {}
    for q in qs:
        h = Fraction(N - 1) * Fraction(q).limit_denominator(1000) / 100
        fl = h.numerator // h.denominator
        ce = fl if h == fl else fl + 1
        g = float(h - fl)
        xl, xh = at(fl), at(ce)
        # numpy 'nearest' rounds half to even
        r = fl if (h - fl) < Fraction(1, 2) else (ce if (h - fl) > Fraction(1, 2) else (fl if fl % 2 == 0 else ce))
        res[q] = {'linear': float(xl + g * (xh - xl)), 'lower': float(xl), 'higher': float(xh),
                  'nearest': float(at(r)), 'midpoint': float((xl + xh) / 2)}
    return res, N, n_nan


def exact_share(flags, mult, nan_mask=None):
    """Share (by multiplicity) of draws where flags is True; nan_mask draws excluded."""
    tot = 0
    yes = 0
    for f, m, bad in zip(flags, mult, nan_mask if nan_mask is not None else [False] * len(flags)):
        if bad:
            continue
        tot += int(m)
        if f:
            yes += int(m)
    return yes / tot, tot
