"""Recompute the rows of G09_s8_cuts__b from photos.npz (built by build.py from raw records).

Size error per photo: e (published: npz of [1]; ours: E020 log_scale = ln(median pred / median true)).
Average |e|: photos equal within a place, places equal within a set, sets equal.
Gain % = 100 * (1 - M_new / M_ref).
Intervals: redraw whole places with replacement within each set (sets fixed), percentile 2.5 / 97.5
(numpy 'linear'), the same draws for every quantity of one seed; 10 seeds x B = 1000.
"""
import itertools
import json
import math
import os

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
SETS = ['NYUv2', 'KITTI', 'ETH3D', 'DIODE']
C = 0.0407
B = 1000
SEEDS = list(range(10))

z = np.load(f'{OUT}/photos.npz')
SET = z['set']
PLACE = z['place']


def e(way, model, cam):
    """way: 'pub' (cut, published) or 'own' (uncut, our older runs); cam 'U' or 'K'."""
    return np.asarray(z[f'{way}_{model}_{cam}'], float)


# per set: place index of each photo and averaging matrix (places x photos)
GEO = {}
for S in SETS:
    m = np.where(SET == S)[0]
    places = sorted(set(PLACE[m]))
    pi = np.array([places.index(p) for p in PLACE[m]])
    A = np.zeros((len(places), len(m)))
    for j, p in enumerate(pi):
        A[p, j] = 1.0
    A /= A.sum(1, keepdims=True)
    GEO[S] = (m, places, A)


def place_means(x, S):
    m, _, A = GEO[S]
    return A @ x[m]


def draw_weights(seed):
    """For each set, a (B, P) matrix of place weights (counts / P) from one stratified redraw."""
    rng = np.random.default_rng(seed)
    W = {}
    for S in SETS:
        P = len(GEO[S][1])
        idx = rng.integers(0, P, size=(B, P))
        cnt = np.zeros((B, P))
        np.add.at(cnt, (np.repeat(np.arange(B), P), idx.ravel()), 1.0)
        W[S] = cnt / P
    return W


def M_point(x, sets):
    return float(np.mean([place_means(np.abs(x), S).mean() for S in sets]))


def M_draw(x, sets, W):
    return np.mean([W[S] @ place_means(np.abs(x), S) for S in sets], axis=0)


def gain_point(new, ref, sets):
    return 100.0 * (1.0 - M_point(new, sets) / M_point(ref, sets))


def gain_draw(new, ref, sets, W):
    return 100.0 * (1.0 - M_draw(new, sets, W) / M_draw(ref, sets, W))


def interval(stat_fn):
    """stat_fn(W) -> (B,) values; returns per-seed (lo, hi) arrays."""
    los, his = [], []
    for s in SEEDS:
        W = draw_weights(s)
        v = stat_fn(W)
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        los.append(lo)
        his.append(hi)
    return np.array(los), np.array(his)


# ---------- exact enumeration for one set with <= 10 places ----------
def multisets(P):
    """All count vectors of P draws over P places, with their multinomial multiplicities (ints)."""
    out_c, out_w = [], []
    fP = math.factorial(P)
    for comb in itertools.combinations_with_replacement(range(P), P):
        c = np.bincount(comb, minlength=P)
        w = fP
        for k in c:
            w //= math.factorial(int(k))
        out_c.append(c)
        out_w.append(w)
    return np.array(out_c, float) / P, np.array(out_w, dtype=object)


def exact_percentiles(vals, mult, q):
    """numpy percentile methods over the expanded list (each value repeated mult times)."""
    order = np.argsort(vals, kind='stable')
    v = np.asarray(vals)[order]
    w = [int(x) for x in np.asarray(mult)[order]]
    cum = np.cumsum(np.array(w, dtype=object))
    N = int(cum[-1])

    def at(k):  # 0-based k-th element of the expanded sorted list (exact integer search)
        lo, hi = 0, len(cum) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if int(cum[mid]) >= k + 1:
                hi = mid
            else:
                lo = mid + 1
        return float(v[lo])

    res = {}
    h = (N - 1) * q
    f = math.floor(h)
    c = math.ceil(h)
    xf, xc = at(f), at(c)
    res['linear'] = xf + (h - f) * (xc - xf)
    res['lower'] = xf
    res['higher'] = xc
    res['nearest'] = at(int(np.around(h)))
    res['midpoint'] = 0.5 * (xf + xc)
    return res


def exact_interval(stat_on_weights, P):
    Wc, mult = multisets(P)
    vals = stat_on_weights(Wc)
    ok = ~np.isnan(vals)
    vals = vals[ok]
    mult = mult[ok]
    return exact_percentiles(vals, mult, 0.025), exact_percentiles(vals, mult, 0.975)


# ---------- correlations across places of one set ----------
def wcorr(a, b, W):
    """Pearson r of place errors a, b (P,) under weights W (B, P)."""
    ma = W @ a
    mb = W @ b
    cab = W @ (a * b) - ma * mb
    caa = W @ (a * a) - ma ** 2
    cbb = W @ (b * b) - mb ** 2
    with np.errstate(invalid='ignore', divide='ignore'):
        return cab / np.sqrt(caa * cbb)


def wcplace(a, b, W):
    """c_place: c after each line's (set) average is subtracted, under weights W."""
    ma = W @ a
    mb = W @ b
    cab = W @ (a * b) - ma * mb
    caa = W @ (a * a) - ma ** 2
    cbb = W @ (b * b) - mb ** 2
    with np.errstate(invalid='ignore', divide='ignore'):
        return 2 * cab / (caa + cbb)


def wspear(a, b, W):
    """Spearman rank correlation on the redrawn list (ties by average rank)."""
    from scipy.stats import rankdata
    out = np.empty(W.shape[0])
    P = len(a)
    for i in range(W.shape[0]):
        cnt = np.rint(W[i] * P).astype(int)
        aa = np.repeat(a, cnt)
        bb = np.repeat(b, cnt)
        ra, rb = rankdata(aa), rankdata(bb)
        if ra.std() == 0 or rb.std() == 0:
            out[i] = np.nan
        else:
            out[i] = np.corrcoef(ra, rb)[0, 1]
    return out


def line_errors(way, S, cam='U', moge='moge2n'):
    a = place_means(0.5 * (e(way, moge, cam) + e(way, 'ma', cam)), S)
    b = place_means(e(way, 'uni', cam), S)
    return a, b


def summarize(point, los, his, extra=None):
    d = {'point': point, 'lo': float(np.mean(los)), 'hi': float(np.mean(his)),
         'lo_sd': float(np.std(los, ddof=1)), 'hi_sd': float(np.std(his, ddof=1)),
         'n_seeds': len(los), 'B': B}
    if extra:
        d.update(extra)
    return d


R = {}
ALL = SETS
NOK = ['NYUv2', 'ETH3D', 'DIODE']

# ---------- counts ----------
cnt = {S: int((SET == S).sum()) for S in SETS}
R['counts'] = {'photos': int(len(SET)), **cnt, 'benchmarks': len([S for S in SETS if cnt[S] > 0]),
               'places': {S: len(GEO[S][1]) for S in SETS}}

# ---------- Table S6 ----------
def tbl(model_new_fn, way, cam, sets=ALL, ref='moge2n'):
    ref_e = e(way, ref, cam)
    new_e = model_new_fn(way, cam)
    pt = gain_point(new_e, ref_e, sets)
    los, his = interval(lambda W: gain_draw(new_e, ref_e, sets, W))
    return summarize(pt, los, his)


plusC = lambda way, cam: e(way, 'moge2n', cam) + C
mdl = lambda k: (lambda way, cam: e(way, k, cam))

R['L600.2'] = tbl(plusC, 'pub', 'U')
R['L600.3'] = tbl(plusC, 'own', 'U')
R['L600.4'] = tbl(plusC, 'pub', 'K')
R['L600.5'] = tbl(plusC, 'own', 'K')
for rid, k in [('L601', 'ma'), ('L602', 'fg'), ('L603', 'uni')]:
    R[f'{rid}.1'] = tbl(mdl(k), 'pub', 'U')
    R[f'{rid}.2'] = tbl(mdl(k), 'own', 'U')
    R[f'{rid}.3'] = tbl(mdl(k), 'pub', 'K')
    R[f'{rid}.4'] = tbl(mdl(k), 'own', 'K')

# mean signed e of MoGe-2 (normals) on KITTI: primary drives equal; alternative photos equal
for rid, way, cam in [('L604.1', 'pub', 'U'), ('L604.2', 'own', 'U'), ('L604.3', 'pub', 'K'), ('L604.4', 'own', 'K')]:
    x = e(way, 'moge2n', cam)
    R[rid] = {'point': float(place_means(x, 'KITTI').mean()),
              'alt_photos_equal': float(x[SET == 'KITTI'].mean()),
              'alt_median_photo': float(np.median(x[SET == 'KITTI']))}

# ---------- line 607 ----------
# L607.1: uncut gain minus cut gain of the constant, true camera, same draws
def diff_fn(W):
    g_own = gain_draw(plusC('own', 'K'), e('own', 'moge2n', 'K'), ALL, W)
    g_pub = gain_draw(plusC('pub', 'K'), e('pub', 'moge2n', 'K'), ALL, W)
    return g_own - g_pub


pt = gain_point(plusC('own', 'K'), e('own', 'moge2n', 'K'), ALL) - gain_point(plusC('pub', 'K'), e('pub', 'moge2n', 'K'), ALL)
los, his = interval(diff_fn)
R['L607.1'] = summarize(pt, los, his)

# L607.2 KITTI cut true camera; printed as 'worse' -> report as positive 'worse' % (= -gain)
g = tbl(plusC, 'pub', 'K', sets=['KITTI'])
R['L607.2'] = {'point': -g['point'], 'lo': -g['hi'], 'hi': -g['lo'], 'lo_sd': g['hi_sd'], 'hi_sd': g['lo_sd'],
               'n_seeds': g['n_seeds'], 'B': B, 'gain_convention': g}
R['L607.3'] = tbl(plusC, 'own', 'K', sets=['KITTI'])
R['L607.4'] = tbl(plusC, 'pub', 'K', sets=NOK)
R['L607.5'] = tbl(plusC, 'own', 'K', sets=NOK)
R['L607.6'] = tbl(plusC, 'own', 'K', sets=['NYUv2'])
R['L607.7'] = tbl(plusC, 'own', 'K', sets=['ETH3D'])
R['L607.8'] = tbl(plusC, 'own', 'K', sets=['DIODE'])

# exact alternative for ETH3D (10 places)
def exact_gain_one_set(new, ref, S):
    an = place_means(np.abs(new), S)
    ar = place_means(np.abs(ref), S)
    P = len(an)
    return exact_interval(lambda Wc: 100.0 * (1.0 - (Wc @ an) / (Wc @ ar)), P)


lo_e, hi_e = exact_gain_one_set(plusC('own', 'K'), e('own', 'moge2n', 'K'), 'ETH3D')
R['L607.7']['exact_alt'] = {'lo_alts': lo_e, 'hi_alts': hi_e}

# L607.9-14: gain over MoGe-2 + C, unknown camera
for rid, k, way in [('L607.9', 'ma', 'pub'), ('L607.10', 'ma', 'own'), ('L607.11', 'fg', 'pub'),
                    ('L607.12', 'fg', 'own'), ('L607.13', 'uni', 'pub'), ('L607.14', 'uni', 'own')]:
    ref_e = plusC(way, 'U')
    new_e = e(way, k, 'U')
    pt = gain_point(new_e, ref_e, ALL)
    los, his = interval(lambda W, n=new_e, r=ref_e: gain_draw(n, r, ALL, W))
    R[rid] = summarize(pt, los, his)

R['L607.w1'] = {'point': int(R['L607.4']['point'] < 0) + int(R['L607.5']['point'] < 0)}
R['L607.w2'] = {'point': sum(int(R[i]['lo'] > 0) for i in ['L601.3', 'L601.4', 'L602.3', 'L602.4', 'L603.3', 'L603.4'])}
R['L607.w3'] = {'point': sum(int(R[i]['lo'] > 0) for i in ['L607.9', 'L607.10', 'L607.11', 'L607.12', 'L607.13', 'L607.14'])}
R['L607.w4'] = {'point': int(R['L600.2']['point'] > 0) + int(R['L600.3']['point'] > 0),
                'both_intervals_above_0': int(R['L600.2']['lo'] > 0) + int(R['L600.3']['lo'] > 0)}

# ---------- line 617 ----------
def corr_row(way, S, cam='U', moge='moge2n'):
    a, b = line_errors(way, S, cam, moge)
    P = len(a)
    ones = np.full((1, P), 1.0 / P)
    out = {}
    for name, fn in [('pearson', wcorr), ('c_place', wcplace)]:
        pt = float(fn(a, b, ones)[0])
        los, his = interval(lambda W: fn(a, b, W[S]))
        out[name] = summarize(pt, los, his)
    # spearman (fewer seeds, it is slow-ish)
    from scipy.stats import spearmanr
    out['spearman_point'] = float(spearmanr(a, b)[0])
    if P <= 10:
        for name, fn in [('pearson', wcorr), ('c_place', wcplace)]:
            lo_x, hi_x = exact_interval(lambda Wc: fn(a, b, Wc), P)
            out[name]['exact_alt'] = {'lo_alts': lo_x, 'hi_alts': hi_x}
    return out


R['L617.1'] = corr_row('pub', 'NYUv2')
R['L617.2'] = corr_row('own', 'NYUv2')
R['L617.1_alt_plain_moge2_cut'] = corr_row('pub', 'NYUv2', moge='moge2plain')
w1 = {}
for S in ['KITTI', 'ETH3D', 'DIODE']:
    for way in ['pub', 'own']:
        w1[f'{S}_{way}'] = corr_row(way, S)
R['L617.w1_detail'] = w1
R['L617.w1'] = {'point': sum(int(v['pearson']['lo'] > 0) for v in w1.values()),
                'alt_c_place': sum(int(v['c_place']['lo'] > 0) for v in w1.values())}

# averages of MA, FG, Uni (mean of signed per-photo e) over MA
for rid, way, cam in [('L617.3', 'pub', 'U'), ('L617.4', 'own', 'U'), ('L617.5', 'pub', 'K'), ('L617.6', 'own', 'K')]:
    avg = (e(way, 'ma', cam) + e(way, 'fg', cam) + e(way, 'uni', cam)) / 3.0
    ref_e = e(way, 'ma', cam)
    pt = gain_point(avg, ref_e, ALL)
    los, his = interval(lambda W, n=avg, r=ref_e: gain_draw(n, r, ALL, W))
    R[rid] = summarize(pt, los, his)

# ---------- line 594: settings alone on DIODE (unknown camera) ----------
d = SET == 'DIODE'
for rid, k in [('L594.9', 'moge2n'), ('L594.10', 'uni')]:
    dlt = e('own', k, 'U')[d] - e('pub', k, 'U')[d]
    R[rid] = {'point': float(np.median(np.abs(dlt))), 'alt_abs_median_signed': float(abs(np.median(dlt))),
              'alt_median_signed': float(np.median(dlt)), 'alt_mean_abs': float(np.mean(np.abs(dlt))),
              'n': int(d.sum())}

json.dump(R, open(f'{OUT}/raw_results.json', 'w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float)[:200])
