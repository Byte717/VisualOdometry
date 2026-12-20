"""Statistics shared by the pilots: AbsRel oracle scale, partial correlation, scene-cluster bootstrap, ICC, aggregation (session-2 definition).

Pure NumPy/SciPy. `oracle_*` functions read ground truth and are for evaluation / training targets only.
"""
from __future__ import annotations

import numpy as np


def weighted_median(values, weights):
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not ok.any():
        return float('nan')
    v, w = np.asarray(values)[ok], np.asarray(weights)[ok]
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][min(int(np.searchsorted(c, 0.5 * c[-1])), len(v) - 1)])


def oracle_log_scale(logD, gt):
    """ORACLE. y* = log s*, s* = AbsRel-optimal global scalar = weighted median of g/p with weights p/g (p = exp(logD))."""
    p = np.exp(np.asarray(logD, dtype=np.float64))
    g = np.asarray(gt, dtype=np.float64)
    return float(np.log(weighted_median(g / p, p / g)))


def absrel(logD, gt, y=0.0):
    """Per-view AbsRel of exp(logD + y) at the valid pixels (EVALUATION)."""
    logD, gt = np.asarray(logD, dtype=np.float64), np.asarray(gt, dtype=np.float64)
    ok = np.isfinite(logD) & np.isfinite(gt) & (gt > 0)
    if not ok.any():
        return float('nan')
    return float(np.mean(np.abs(np.exp(logD[ok] + y) - gt[ok]) / gt[ok]))


def partial_corr(x, y, Z):
    """Correlation of x and y after linear adjustment for Z (columns) and an intercept."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    Z = np.asarray(Z, float)
    Z = np.column_stack([np.ones(len(x)), Z.reshape(len(x), -1)])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    d = np.sqrt((rx @ rx) * (ry @ ry))
    return float(rx @ ry / d) if d > 0 else float('nan')


def within_group_demean(x, groups):
    x = np.asarray(x, float)
    out = x.copy()
    for g in np.unique(groups):
        m = groups == g
        out[m] = x[m] - x[m].mean()
    return out


def cluster_bootstrap(stat_fn, clusters, n_boot=2000, seed=0):
    """Resample whole clusters (scene groups) with replacement; stat_fn(index_array) -> float. Returns (point, lo, hi, samples)."""
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    idx_of = {c: np.nonzero(clusters == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    point = stat_fn(np.arange(len(clusters)))
    s = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq))
        ii = np.concatenate([idx_of[c] for c in pick])
        v = stat_fn(ii)
        if np.isfinite(v):
            s.append(v)
    s = np.asarray(s)
    if len(s) == 0:
        return point, float('nan'), float('nan'), s
    return point, float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)), s


def icc_oneway(y, g):
    """ICC(1) with unbalanced groups. Returns (icc, m0, n_groups)."""
    y, g = np.asarray(y, float), np.asarray(g)
    ug, inv = np.unique(g, return_inverse=True)
    n_g = np.bincount(inv)
    means = np.bincount(inv, y) / n_g
    N, k = len(y), len(ug)
    grand = y.mean()
    ssb = float((n_g * (means - grand) ** 2).sum())
    ssw = float(((y - means[inv]) ** 2).sum())
    msb, msw = ssb / max(k - 1, 1), ssw / max(N - k, 1)
    m0 = (N - (n_g ** 2).sum() / N) / max(k - 1, 1)
    denom = msb + (m0 - 1) * msw
    return (float((msb - msw) / denom) if denom > 0 else float('nan')), float(m0), int(k)


def min_detectable_r(n_eff, alpha=0.05, power=0.8, n_tests=1):
    from scipy.stats import norm
    z = norm.ppf(1 - alpha / n_tests / 2) + norm.ppf(power)
    return float(np.tanh(z / np.sqrt(max(n_eff - 3, 1.0))))


def geomean_change(rel_changes):
    """Session-2 aggregate: exp(mean log(1 + r)) - 1 over families (each family weight 1)."""
    r = np.asarray(rel_changes, float)
    return float(np.exp(np.mean(np.log1p(r))) - 1.0)


def paired_rel_change(base, new, clusters, n_boot=2000, seed=0):
    """Relative change mean(new)/mean(base) - 1 with scene-cluster bootstrap CI. Returns (r, lo, hi)."""
    base, new = np.asarray(base, float), np.asarray(new, float)
    f = lambda ii: float(np.mean(new[ii]) / np.mean(base[ii]) - 1.0)
    p, lo, hi, _ = cluster_bootstrap(f, clusters, n_boot, seed)
    return p, lo, hi
