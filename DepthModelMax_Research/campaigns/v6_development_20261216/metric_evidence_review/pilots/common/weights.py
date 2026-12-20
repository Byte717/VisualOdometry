"""Weights that must stay in their mathematically valid ranges (reliability in [0,1], shrinkage in [0,1], consensus weights >= 0 and sum 1).

Every weight used by the pilots goes through these functions so that an out-of-range or non-finite input cannot silently extrapolate a correction.
"""
from __future__ import annotations

import numpy as np


def clamp01(x):
    """Clamp to [0,1]; NaN -> 0 (no trust)."""
    x = np.asarray(x, dtype=float)
    return np.where(np.isfinite(x), np.clip(x, 0.0, 1.0), 0.0)[()]


def shrinkage_weight(var_cue, var_base, var_min=0.0):
    """Weight w in [0,1] on the cue-based correction: w = (var_base - var_cue) / (var_base - var_min), clamped.

    var_cue >= var_base (no precision gain) -> 0. var_cue <= var_min -> 1. Degenerate var_base <= var_min -> 1 only if var_cue <= var_min else 0.
    Non-finite inputs -> 0.
    """
    vc, vb, vm = float(var_cue), float(var_base), float(var_min)
    if not (np.isfinite(vc) and np.isfinite(vb) and np.isfinite(vm)) or vc < 0 or vb < 0:
        return 0.0
    den = vb - vm
    if den <= 1e-15:
        return 1.0 if vc <= vm else 0.0
    return float(np.clip((vb - vc) / den, 0.0, 1.0))


def nonneg_consensus_weights(cov, ridge=1e-9):
    """Minimum-variance weights w >= 0, sum w = 1 for estimators with error covariance `cov` (active-set solution of min w' S w).

    The unconstrained solution S^-1 1 / (1' S^-1 1) can contain negative weights when errors are strongly correlated; those estimators are dropped
    (weight 0) and the rest re-solved, so the consensus is never an extrapolation. Returns (w, variance w' S w).
    """
    S = np.asarray(cov, dtype=float)
    n = S.shape[0]
    S = 0.5 * (S + S.T) + ridge * np.eye(n) * max(1e-12, float(np.trace(S)) / n)
    active = list(range(n))
    while True:
        Sa = S[np.ix_(active, active)]
        x = np.linalg.solve(Sa, np.ones(len(active)))
        w = x / x.sum()
        if (w >= -1e-12).all() or len(active) == 1:
            break
        active.pop(int(np.argmin(w)))
        # drop the most negative weight and re-solve
    full = np.zeros(n)
    full[active] = np.clip(w, 0.0, None)
    full /= full.sum()
    return full, float(full @ S @ full)
