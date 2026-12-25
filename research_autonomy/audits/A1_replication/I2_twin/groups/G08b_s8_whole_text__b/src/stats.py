"""Recompute the R rows of group G08b_s8_whole_text__b from raw per-photo errors.

Definitions (paper section 3): e per photo stored; |e| averaged with photos equal within a place,
places equal within a set, sets equal; gain % = 100*(1 - A_model/A_ref); 95% intervals by redrawing
whole places with replacement within each set (sets fixed), percentile method, same draws for every
quantity of a comparison (and for cut and whole). 10 seeds x B=1000.
Exact intervals (all n^n draws, via compositions with multinomial weights) for c / c_place on sets
with ten places or fewer (Table 4 rule).
"""
import itertools
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import load, SETS7, SETS6, MODELS  # noqa: E402

M, MA, FG, UK, UD = 'moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2'
CONST = .0407
SEEDS = list(range(1, 11))
B = 1000
OUT = os.path.dirname(os.path.abspath(__file__))

data, recs, runs, z = load()


# ---------------------------------------------------------------- place structure
def place_index(s, scheme='blocks'):
    d = data[s]
    if scheme == 'photos' and s in ('NYUv2', 'DDAD'):
        labels = d['fn']
    else:
        labels = d['place']
    uniq = sorted(set(labels))
    idx = np.array([uniq.index(x) for x in labels])
    return idx, len(uniq)


def pmean(v, idx, P):
    s = np.bincount(idx, weights=v, minlength=P)
    n = np.bincount(idx, minlength=P)
    return s / n


def src_e(s, src, model, cam):
    return data[s]['W' if src == 'W' else 'pub'][(model, cam)]


# ---------------------------------------------------------------- constants fitted leave-one-set-out
def fit_constant(fit_sets, rule, src='W', cam='U'):
    """Constant c for MoGe-2 so that e + c is best on fit_sets.
    'median': minimises the paper's average |e + c| (photos equal in place, places in set, sets equal)
              = minus the weighted median of e.
    'mean':   minus the weighted mean of e (same weights).
    'pooled_median': minus the plain median of e over all photos of fit_sets."""
    es, ws = [], []
    for s in fit_sets:
        idx, P = place_index(s)
        e = src_e(s, src, M, cam)
        n = np.bincount(idx, minlength=P)
        w = 1.0 / (len(fit_sets) * P * n[idx])
        es.append(e); ws.append(w)
    e = np.concatenate(es); w = np.concatenate(ws)
    if rule == 'mean':
        return float(-(w * e).sum() / w.sum())
    if rule == 'pooled_median':
        return float(-np.median(e))
    o = np.argsort(e)
    e, w = e[o], w[o]
    cw = np.cumsum(w) / w.sum()
    k = int(np.searchsorted(cw, .5))
    if abs(cw[k] - .5) < 1e-12 and k + 1 < len(e):
        med = .5 * (e[k] + e[k + 1])
    else:
        med = e[k]
    return float(-med)


CONST_RULES = ['median', 'mean', 'pooled_median']
LOO = {rule: {s: fit_constant([t for t in SETS7 if t != s], rule) for s in SETS7} for rule in CONST_RULES}
# alternative: DIODE (not run again) left out of the fitting sets
LOO_NODIODE = {rule: {s: fit_constant([t for t in SETS6 if t != s], rule) for s in SETS7} for rule in CONST_RULES}


# ---------------------------------------------------------------- place-level vectors per set
def build_vectors(scheme='blocks'):
    V = {}
    for s in SETS7:
        idx, P = place_index(s, scheme)
        vec = {}
        for src in ('W', 'pub'):
            for cam in ('U', 'K'):
                E = {m: src_e(s, src, m, cam) for m in MODELS}
                for m in MODELS:
                    vec[('abs', src, cam, m)] = pmean(np.abs(E[m]), idx, P)
                    vec[('sgn', src, cam, m)] = pmean(E[m], idx, P)
                for cst in (CONST, .02, .06):
                    vec[('absc', src, cam, round(cst, 4))] = pmean(np.abs(E[M] + cst), idx, P)
                for rule in CONST_RULES:
                    vec[('absloo', src, cam, rule)] = pmean(np.abs(E[M] + LOO[rule][s]), idx, P)
                    vec[('absloo_nd', src, cam, rule)] = pmean(np.abs(E[M] + LOO_NODIODE[rule][s]), idx, P)
                avg4 = (E[MA] + E[FG] + E[UD] + E[UK]) / 4
                avg5 = (E[M] + E[MA] + E[FG] + E[UD] + E[UK]) / 5
                vec[('avg4', src, cam)] = pmean(np.abs(avg4), idx, P)
                vec[('avg5', src, cam)] = pmean(np.abs(avg5), idx, P)
                a = (pmean(E[M], idx, P) + pmean(E[MA], idx, P)) / 2
                b = (pmean(E[UD], idx, P) + pmean(E[UK], idx, P)) / 2
                vec[('a', src, cam)] = a
                vec[('b', src, cam)] = b
                vec[('aa', src, cam)] = a * a
                vec[('bb', src, cam)] = b * b
                vec[('ab', src, cam)] = a * b
        keys = sorted(vec.keys(), key=str)
        V[s] = (keys, np.stack([vec[k] for k in keys], axis=1), P)
    return V


# ---------------------------------------------------------------- statistics on drawn means
class Drawn:
    """D[s][key] -> array (n_draws,) of drawn set means."""

    def __init__(self, V, counts):
        self.d = {}
        for s in SETS7:
            keys, X, P = V[s]
            C = counts[s]
            Y = C @ X / P
            self.d[s] = {k: Y[:, i] for i, k in enumerate(keys)}

    def __call__(self, s, key):
        return self.d[s][key]


def Abar(D, T, key):
    return sum(D(s, key) for s in T) / len(T)


def gain(D, T, key_model, key_ref):
    return 100 * (1 - Abar(D, T, key_model) / Abar(D, T, key_ref))


def c_stat(D, s, src, cam, place_part):
    a, b = D(s, ('a', src, cam)), D(s, ('b', src, cam))
    aa, bb, ab = D(s, ('aa', src, cam)), D(s, ('bb', src, cam)), D(s, ('ab', src, cam))
    if place_part:
        num = 2 * (ab - a * b)
        den = (aa - a * a) + (bb - b * b)
    else:
        num = 2 * ab
        den = aa + bb
    with np.errstate(invalid='ignore', divide='ignore'):
        # a draw of one place only has no spread around the set mean: c_place undefined (dropped)
        return np.where(np.abs(den) <= 1e-12 * (aa + bb + 1e-300), np.nan, num / den)


def harm(x):
    return -x


# ---------------------------------------------------------------- the row statistics
def stats(D):
    r = {}
    T5 = ['NYUv2', 'KITTI', 'ETH3D', 'DIODE', 'HAMMER']          # without DDAD and iBims-1
    T6noK = [s for s in SETS7 if s != 'KITTI']
    cK = round(CONST, 4)
    # L643.1 harm of the constant, true camera, whole, without DDAD and iBims-1
    r['L643.1'] = harm(gain(D, T5, ('absc', 'W', 'K', cK), ('abs', 'W', 'K', M)))
    # L643.w1 four models over MoGe-2, K, whole, T5 (gain; count lo>0 later)
    for m in (MA, UK, FG, UD):
        r['L643.w1|' + m] = gain(D, T5, ('abs', 'W', 'K', m), ('abs', 'W', 'K', M))
    # L645.1-3 per set harm, K, whole
    for rid, s in (('L645.1', 'NYUv2'), ('L645.2', 'DDAD'), ('L645.3', 'HAMMER')):
        r[rid] = harm(gain(D, [s], ('absc', 'W', 'K', cK), ('abs', 'W', 'K', M)))
    # L647.1 / L647.2 harm without KITTI, K, cut / whole
    r['L647.1'] = harm(gain(D, T6noK, ('absc', 'pub', 'K', cK), ('abs', 'pub', 'K', M)))
    r['L647.2'] = harm(gain(D, T6noK, ('absc', 'W', 'K', cK), ('abs', 'W', 'K', M)))
    # L647.3 change of FG gain over MoGe-2 without KITTI, whole minus cut (unknown camera; true as alt)
    for cam in ('U', 'K'):
        r['L647.3|' + cam] = (gain(D, T6noK, ('abs', 'W', cam, FG), ('abs', 'W', cam, M))
                              - gain(D, T6noK, ('abs', 'pub', cam, FG), ('abs', 'pub', cam, M)))
    # L647.4 MA over MoGe-2, U, whole, each set left out
    for s in SETS7:
        T = [t for t in SETS7 if t != s]
        r['L647.4|' + s] = gain(D, T, ('abs', 'W', 'U', MA), ('abs', 'W', 'U', M))
        r['L647.4cut|' + s] = gain(D, T, ('abs', 'pub', 'U', MA), ('abs', 'pub', 'U', M))
    # L647.5 MA size error, U, seven sets
    r['L647.5|W'] = Abar(D, SETS7, ('abs', 'W', 'U', MA))
    r['L647.5|pub'] = Abar(D, SETS7, ('abs', 'pub', 'U', MA))
    # L647.14 harm with K of MoGe-2 + leave-one-set-out constants fitted on whole U
    for rule in CONST_RULES:
        r['L647.14|' + rule] = harm(gain(D, SETS7, ('absloo', 'W', 'K', rule), ('abs', 'W', 'K', M)))
        r['L647.14_nodiodefit|' + rule] = harm(gain(D, SETS7, ('absloo_nd', 'W', 'K', rule), ('abs', 'W', 'K', M)))
        r['L647.14_sixsets|' + rule] = harm(gain(D, SETS6, ('absloo', 'W', 'K', rule), ('abs', 'W', 'K', M)))
    # L647.15 / .17 harm at .02 / .06, K, whole, seven sets
    r['L647.15'] = harm(gain(D, SETS7, ('absc', 'W', 'K', .02), ('abs', 'W', 'K', M)))
    r['L647.17'] = harm(gain(D, SETS7, ('absc', 'W', 'K', .06), ('abs', 'W', 'K', M)))
    # alternatives for L647.15/17 with unknown camera
    r['L647.15|U'] = harm(gain(D, SETS7, ('absc', 'W', 'U', .02), ('abs', 'W', 'U', M)))
    r['L647.17|U'] = harm(gain(D, SETS7, ('absc', 'W', 'U', .06), ('abs', 'W', 'U', M)))
    # c and c_place
    for s in SETS7:
        for src in ('W', 'pub'):
            for cam in ('U', 'K'):
                r['c|%s|%s|%s' % (s, src, cam)] = c_stat(D, s, src, cam, False)
                r['cp|%s|%s|%s' % (s, src, cam)] = c_stat(D, s, src, cam, True)
        for cam in ('U', 'K'):
            r['dc|%s|%s' % (s, cam)] = r['c|%s|W|%s' % (s, cam)] - r['c|%s|pub|%s' % (s, cam)]
            r['dcp|%s|%s' % (s, cam)] = r['cp|%s|W|%s' % (s, cam)] - r['cp|%s|pub|%s' % (s, cam)]
    # averages of four and five over MetricAnything, seven sets
    for src in ('W', 'pub'):
        for cam in ('U', 'K'):
            r['avg4|%s|%s' % (src, cam)] = gain(D, SETS7, ('avg4', src, cam), ('abs', src, cam, MA))
            r['avg5|%s|%s' % (src, cam)] = gain(D, SETS7, ('avg5', src, cam), ('abs', src, cam, MA))
    return r


def point_counts(V):
    return {s: np.ones((1, V[s][2])) for s in SETS7}


def boot(V, seed, B=B):
    rng = np.random.default_rng(seed)
    counts = {}
    for s in SETS7:
        P = V[s][2]
        counts[s] = rng.multinomial(P, np.full(P, 1.0 / P), size=B).astype(float)
    return counts


def compositions(n):
    """All count vectors of n draws from n places with their multinomial weights (sum n**n)."""
    comps, wts = [], []
    fact = [math.factorial(k) for k in range(n + 1)]
    for combo in itertools.combinations_with_replacement(range(n), n):
        k = np.bincount(combo, minlength=n)
        w = fact[n]
        for kk in k:
            w //= fact[kk]
        comps.append(k)
        wts.append(w)
    return np.array(comps, dtype=float), np.array(wts, dtype=object)


def exact_percentiles(vals, wts, q):
    """numpy percentile methods on the expanded multiset (each value repeated wts times). NaNs dropped."""
    ok = ~np.isnan(vals)
    vals = vals[ok]
    wts = [int(w) for w, o in zip(wts, ok) if o]
    o = np.argsort(vals, kind='stable')
    vals = vals[o]
    wts = [wts[i] for i in o]
    cum = np.cumsum(np.array(wts, dtype=object))
    N = int(cum[-1])

    def at(rank):
        # value at 0-indexed rank in the expanded sorted list
        lo, hi = 0, len(cum) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if int(cum[mid]) > rank:
                hi = mid
            else:
                lo = mid + 1
        return float(vals[lo])

    from fractions import Fraction
    h = Fraction(q).limit_denominator(10 ** 6) * (N - 1)
    fl = math.floor(h)
    ce = math.ceil(h)
    frac = float(h - fl)
    xl, xh = at(fl), at(ce)
    # numpy 'nearest' rounds half to even
    rn = round(h)
    return {'linear': xl + frac * (xh - xl), 'lower': xl, 'higher': xh,
            'nearest': at(int(rn)), 'midpoint': .5 * (xl + xh), 'N_draws': N, 'N_nan_dropped': int(sum(~ok))}


def exact_single_set(V, s, fn):
    """Exact interval for a statistic of one set: all P**P draws."""
    keys, X, P = V[s]
    comps, wts = compositions(P)
    Y = comps @ X / P

    class D1:
        def __call__(self, ss, key):
            assert ss == s
            return Y[:, keys.index(key)]
    vals = np.asarray(fn(D1()), dtype=float)
    return {'lo': exact_percentiles(vals, wts, .025), 'hi': exact_percentiles(vals, wts, .975)}


def run(scheme='blocks', tag='blocks'):
    V = build_vectors(scheme)
    pt = stats(Drawn(V, point_counts(V)))
    pt = {k: float(v[0]) for k, v in pt.items()}
    per_seed = {k: [] for k in pt}
    for seed in SEEDS:
        D = Drawn(V, boot(V, seed))
        st = stats(D)
        for k, v in st.items():
            lo, hi = np.nanpercentile(v, [2.5, 97.5])
            per_seed[k].append((float(lo), float(hi), int(np.isnan(v).sum())))
    res = {}
    for k in pt:
        a = np.array([(x[0], x[1]) for x in per_seed[k]])
        res[k] = {'point': pt[k], 'lo': float(a[:, 0].mean()), 'hi': float(a[:, 1].mean()),
                  'lo_sd': float(a[:, 0].std(ddof=1)), 'hi_sd': float(a[:, 1].std(ddof=1)),
                  'n_nan_draws': int(sum(x[2] for x in per_seed[k])),
                  'lo_seeds': a[:, 0].tolist(), 'hi_seeds': a[:, 1].tolist()}
    return V, res


if __name__ == '__main__':
    V, res = run('blocks')
    out = {'loo_constants': LOO, 'loo_constants_fit_without_diode': LOO_NODIODE, 'random': res}
    # exact intervals on HAMMER and ETH3D for c / c_place (and changes), plus HAMMER harm as alternative
    ex = {}
    for s in ('HAMMER', 'ETH3D'):
        for src in ('W', 'pub'):
            for cam in ('U', 'K'):
                for pp, nm in ((True, 'cp'), (False, 'c')):
                    ex['%s|%s|%s|%s' % (nm, s, src, cam)] = exact_single_set(
                        V, s, lambda D, s=s, src=src, cam=cam, pp=pp: c_stat(D, s, src, cam, pp))
        for cam in ('U', 'K'):
            ex['dcp|%s|%s' % (s, cam)] = exact_single_set(
                V, s, lambda D, s=s, cam=cam: c_stat(D, s, 'W', cam, True) - c_stat(D, s, 'pub', cam, True))
            ex['dc|%s|%s' % (s, cam)] = exact_single_set(
                V, s, lambda D, s=s, cam=cam: c_stat(D, s, 'W', cam, False) - c_stat(D, s, 'pub', cam, False))
    ex['L645.3'] = exact_single_set(
        V, 'HAMMER', lambda D: harm(gain(D, ['HAMMER'], ('absc', 'W', 'K', round(CONST, 4)), ('abs', 'W', 'K', M))))
    out['exact'] = ex
    # photos as places on NYUv2 and DDAD (alternative for the averages of four and five)
    V2, res2 = run('photos')
    out['random_photos_as_places'] = {k: v for k, v in res2.items() if k.startswith('avg')}
    json.dump(out, open(os.path.join(OUT, 'stats.json'), 'w'), indent=1)
    print('done')
