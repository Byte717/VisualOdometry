"""Shared helpers for the N1_front_methods blind recomputation (D11_new).

Definitions follow paper draft 11, section 3: e per photo is stored; |e| averaged with
photos equal within a place, places equal within a set, sets equal; gain % =
100*(1 - M_model/M_ref); intervals redraw whole places with replacement within each set,
the same draw for every model of a comparison.
"""
import gzip
import json
import math
from itertools import combinations_with_replacement

import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
NPZ = ROOT + '/results/dimed_errors/errors_44runs.npz'
X22 = ROOT + '/results/x22/records.jsonl.gz'
G1 = ROOT + '/experiments/R2/gate1_records/%s.jsonl.gz'
SETS7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
CONST = 0.0407

# 18 published runs without the camera (Table 5 + its note: 4 large + 8 smaller sizes)
RUNS18 = ['depthpro2_h', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2',
          'unidepth_v2', 'moge2_vitl_normal', 'moge3', 'moge3_vitg', 'depth_pro',
          'depthpro2_b', 'depthpro2_s', 'moge2_vitb', 'moge2_vits', 'unidepth_v2_vitb',
          'unidepth_v2_vits', 'unik3d_vitb', 'unik3d_vits']


def place_key(s, fn, pl):
    if s == 'NYUv2':
        return str(int(fn) // 8)
    if s == 'DDAD':
        return str(int(fn.split('/')[1]) // 80)
    return pl


class SetData:
    """Photos of one set with place index."""

    def __init__(self, name, places):
        self.name = name
        keys, inv = np.unique(np.asarray(places), return_inverse=True)
        self.keys = keys
        self.inv = inv
        self.n_pl = len(keys)
        self.n_ph = np.bincount(inv, minlength=self.n_pl).astype(float)
        # photo -> place averaging matrix (n_places x n_photos)
        A = np.zeros((self.n_pl, len(inv)))
        A[inv, np.arange(len(inv))] = 1.0
        self.A = A / self.n_ph[:, None]

    def pm(self, X):
        """place means of photo values X (n_photos x k) -> (n_places x k)"""
        return self.A @ X


def load_npz():
    z = np.load(NPZ)
    E = z['E']
    runs = [str(r) for r in z['runs']]
    ds = z['ds']
    fn = z['fn']
    pl = z['pl']
    sets = {}
    rows = {}
    for s in SETS7:
        m = np.where(ds == s)[0]
        rows[s] = m
        sets[s] = SetData(s, [place_key(s, fn[i], pl[i]) for i in m])
    return E, runs, sets, rows, fn


def draw_counts(rng, n, B):
    idx = rng.integers(0, n, size=(B, n))
    C = np.zeros((B, n))
    np.add.at(C, (np.repeat(np.arange(B), n), idx.ravel()), 1.0)
    return C


def t_interval(v, pred=False):
    from scipy.stats import t as tdist
    v = np.asarray(v, float)
    n = len(v)
    m = v.mean()
    s = v.std(ddof=1)
    q = tdist.ppf(0.975, n - 1)
    half = q * s * (math.sqrt(1 + 1 / n) if pred else 1 / math.sqrt(n))
    return m, m - half, m + half


def c_coef(a, b):
    return 2 * np.mean(a * b) / (np.mean(a * a) + np.mean(b * b))


def c_place(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return c_coef(a, b)


# ---------- exact enumeration of all redraws of n places ----------
def multisets(n):
    """all multisets of size n from n places, as count vectors, with multiplicity n!/prod k!"""
    out = []
    mult = []
    fact = math.factorial
    for comb in combinations_with_replacement(range(n), n):
        k = np.bincount(comb, minlength=n)
        out.append(k)
        mm = fact(n)
        for kk in k:
            mm //= fact(int(kk))
        mult.append(mm)
    return np.array(out, float), np.array(mult, dtype=object)


def exact_percentiles(vals, mult, q):
    """percentiles over the virtual sorted array of all n^n ordered draws, numpy method semantics"""
    vals = np.asarray(vals, float)
    order = np.argsort(vals, kind='stable')
    v = vals[order]
    mlt = [int(mult[i]) for i in order]
    cum = np.cumsum(np.array(mlt, dtype=np.float64))
    N = int(sum(mlt))
    cum_int = []
    c = 0
    for x in mlt:
        c += x
        cum_int.append(c)

    def at(k):  # value at 0-based index k of virtual array
        lo, hi = 0, len(cum_int) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cum_int[mid] > k:
                hi = mid
            else:
                lo = mid + 1
        return v[lo]

    res = {}
    h = (N - 1) * q
    fl = math.floor(h)
    ce = math.ceil(h)
    vf, vc = at(fl), at(ce)
    res['linear'] = vf + (h - fl) * (vc - vf)
    res['lower'] = vf
    res['higher'] = vc
    rn = int(np.around(h))
    res['nearest'] = at(rn)
    res['midpoint'] = (vf + vc) / 2
    return res


def load_gate1(name):
    return [json.loads(l) for l in gzip.open(G1 % name)]


def load_x22():
    return [json.loads(l) for l in gzip.open(X22)]
