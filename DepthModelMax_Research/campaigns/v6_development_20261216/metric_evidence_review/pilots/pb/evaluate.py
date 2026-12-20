"""Pilot PB evaluation (EVALUATION side: reads y*, AbsRel). Pure functions on arrays/records; synthetic-tested.

Tests implemented here: T1 partial correlation by family (cluster bootstrap CI), availability (HB2), cue total error tau_tot (HB3), negative controls
(within-family shuffle; other frame of the same visit), all-view and cue-available-only relative changes, and the per-variant provenance split.
"""
from __future__ import annotations

import numpy as np

from ..common import aggregate as AG, stats


def availability(records):
    fam = {}
    for r in records:
        f = fam.setdefault(r['family'], {'n': 0, 'ge1': 0, 'ge2cat': 0, 'applied': 0})
        f['n'] += 1
        f['ge1'] += int(r['n_inliers'] >= 1)
        f['ge2cat'] += int(r['n_categories'] >= 2)
        f['applied'] += int(r['applied'])
    return {k: {**v, 'ge1_frac': v['ge1'] / v['n'], 'ge2cat_frac': v['ge2cat'] / v['n'], 'applied_frac': v['applied'] / v['n']} for k, v in fam.items()}


def partial_by_family(t_hat, ystar, y_base, family, gkey, avail, n_boot=1000, seed=0, min_groups=20):
    """Within-family partial correlation of the cue with y* given the baseline, on cue-available views, with scene-cluster bootstrap CI."""
    t_hat, ystar, y_base, family, gkey, avail = (np.asarray(x) for x in (t_hat, ystar, y_base, family, gkey, avail))
    out = {}
    for f in np.unique(family):
        m = (family == f) & avail.astype(bool) & np.isfinite(t_hat) & np.isfinite(ystar)
        if m.sum() < 15:
            out[f] = {'n': int(m.sum()), 'partial': float('nan'), 'ci_lo': float('nan'), 'ci_hi': float('nan'), 'adequate': False}
            continue
        x, y, z, g = t_hat[m], ystar[m], y_base[m], gkey[m]
        fn = lambda ii: stats.partial_corr(x[ii], y[ii], z[ii])
        p, lo, hi, _ = stats.cluster_bootstrap(fn, g, n_boot, seed)
        out[f] = {'n': int(m.sum()), 'n_groups': int(len(np.unique(g))), 'partial': p, 'ci_lo': lo, 'ci_hi': hi, 'adequate': len(np.unique(g)) >= min_groups}
    return out


def tau_total(t_hat, ystar, avail, regime_is_K=True):
    """sd of (cue - oracle log scale) over cue-available views: the cue's total error in log units (HB3 budget)."""
    m = np.asarray(avail).astype(bool) & np.isfinite(t_hat) & np.isfinite(ystar)
    return float(np.std(np.asarray(t_hat)[m] - np.asarray(ystar)[m])) if m.sum() > 2 else float('nan')


def shuffled_within_family(t_hat, family, seed=0):
    rng = np.random.default_rng(seed)
    out = np.array(t_hat, float)
    for f in np.unique(family):
        idx = np.flatnonzero(np.asarray(family) == f)
        out[idx] = np.asarray(t_hat)[rng.permutation(idx)]
    return out


def other_frame_same_visit(t_hat, gkey, avail, seed=0):
    """Replace each cue by the cue of a DIFFERENT available frame of the same visit (NaN if none): a visit-level prior survives, frame evidence does not."""
    rng = np.random.default_rng(seed)
    t_hat, gkey, avail = np.asarray(t_hat, float), np.asarray(gkey), np.asarray(avail).astype(bool)
    out = np.full(len(t_hat), np.nan)
    for g in np.unique(gkey):
        idx = np.flatnonzero(gkey == g)
        av = idx[avail[idx]]
        for i in idx:
            others = av[av != i]
            if len(others):
                out[i] = t_hat[rng.choice(others)]
    return out


def corrected_absrel(logD, gt, y):
    return stats.absrel(logD, gt, y)


def relative_changes(absrel_base, absrel_new, family, gkey, available, n_boot=1000, seed=0):
    """All-view change (fallback to baseline where no cue is applied: absrel_new already equals absrel_base there) and the cue-available-only change."""
    allv = AG.aggregate(absrel_base, absrel_new, family, gkey, n_boot, seed)
    m = np.asarray(available).astype(bool)
    sub = AG.aggregate(np.asarray(absrel_base)[m], np.asarray(absrel_new)[m], np.asarray(family)[m], np.asarray(gkey)[m], n_boot, seed) if m.any() else (float('nan'),) * 4
    return {'all_views': allv, 'available_only': sub}
