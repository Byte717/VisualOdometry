"""Focal consensus from several estimators (point-map solvers, GeoCalib, ...) WITHOUT assuming independent errors.

Training units provide the error matrix E (n_views, m): E[:, k] = log f_hat_k - log f_true (EVALUATION data of the TRAINING families only). From it:
  bias b_k          : mean over training families of the family-mean error (equal family weight);
  covariance S      : pooled covariance of (E - b), shrunk toward a CONSTANT-CORRELATION target (never toward independence: shrinking toward zero correlation would
                      overstate the benefit of combining), with fixed shrinkage (not tuned on held-out data);
  weights w         : minimum-variance, constrained to w >= 0, sum w = 1 (common.weights.nonneg_consensus_weights).
Deployment: log f_cons = sum_k w_k (log f_hat_k - b_k) uses only estimator outputs and the training-fitted (b, w). The held-out family never enters `fit`.
Diagnostics report the full correlation matrix, the variance reduction relative to the best single estimator, and the held-out realised error, so an assumed
variance reduction is always compared with the realised one.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..common.weights import nonneg_consensus_weights


@dataclass
class Consensus:
    names: list
    bias: np.ndarray
    cov: np.ndarray
    weights: np.ndarray
    predicted_var: float
    corr: np.ndarray
    n_train_views: int
    n_train_families: int

    def apply(self, log_f_hat):
        """log_f_hat (n, m) estimator log-focals -> consensus log-focal (n,)."""
        X = np.atleast_2d(np.asarray(log_f_hat, float))
        return (X - self.bias) @ self.weights


def constant_correlation_shrink(S, lam):
    d = np.sqrt(np.diag(S))
    R = S / np.outer(d, d)
    m = S.shape[0]
    rbar = (R.sum() - m) / (m * (m - 1)) if m > 1 else 0.0
    T = np.full_like(R, rbar)
    np.fill_diagonal(T, 1.0)
    Rs = (1 - lam) * R + lam * T
    return Rs * np.outer(d, d)


def fit(errors, families, names, shrink=0.1):
    """errors (n, m) of TRAINING views; families (n,) labels. Returns Consensus."""
    E = np.asarray(errors, float)
    fam = np.asarray(families)
    ok = np.isfinite(E).all(1)
    E, fam = E[ok], fam[ok]
    ufam = np.unique(fam)
    bias = np.mean([E[fam == f].mean(0) for f in ufam], axis=0)
    R = E - bias
    S = np.cov(R.T, ddof=1) if E.shape[1] > 1 else np.atleast_2d(R.var(ddof=1))
    S = constant_correlation_shrink(S, shrink) if E.shape[1] > 1 else S
    w, var = nonneg_consensus_weights(S)
    d = np.sqrt(np.diag(S))
    return Consensus(list(names), bias, S, w, var, S / np.outer(d, d), len(E), len(ufam))


def lofo(errors, log_f_hat, families, names, shrink=0.1):
    """Leave-one-family-out. errors/log_f_hat (n, m); returns dict family -> {consensus log-focals for that family's views, held-out RMSEs, Consensus}.
    The held-out family's errors are never used to fit its own consensus."""
    E, X, fam = np.asarray(errors, float), np.asarray(log_f_hat, float), np.asarray(families)
    out = {}
    for f in np.unique(fam):
        tr, te = fam != f, fam == f
        if len(np.unique(fam[tr])) < 2:
            continue
        c = fit(E[tr], fam[tr], names, shrink)
        cons = c.apply(X[te])
        truth_err = cons - (X[te] - E[te])[:, 0]            # error of the consensus: cons - log f_true (log f_true = X - E for any column)
        raw_rmse = np.sqrt(np.nanmean((E[te] - 0) ** 2, axis=0))
        # bias-corrected single-estimator RMSE using the same training-fitted bias (fair comparison)
        bc_rmse = np.sqrt(np.nanmean((E[te] - c.bias) ** 2, axis=0))
        out[f] = {'consensus_log_f': cons, 'consensus_rmse': float(np.sqrt(np.nanmean(truth_err ** 2))), 'single_rmse_raw': raw_rmse, 'single_rmse_bias_corrected': bc_rmse,
                  'fit': c, 'n_views': int(te.sum())}
    return out
