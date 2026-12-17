"""Small learners for V6 camera / scale / distribution experiments on cached features (CPU, float32/64, seeded).

Ridge (closed form, dual for wide inputs) with group-wise cross-validated regularisation; torch models for regional attention pooling and
distributional heads live in scale.py. Nothing here touches ground truth except through the `y` targets the caller passes in.
"""
from __future__ import annotations

import numpy as np


def group_folds(groups, k, seed=0):
    """Deterministic grouped k-fold: whole groups go to one fold. Returns list of (train_idx, val_idx)."""
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ug))
    fold_of = {g: i % k for i, g in zip(range(len(ug)), ug[perm])}
    f = np.array([fold_of[g] for g in groups])
    return [(np.nonzero(f != i)[0], np.nonzero(f == i)[0]) for i in range(k) if (f == i).any()]


class Standardizer:
    def fit(self, X):
        self.mu = X.mean(0)
        self.sd = X.std(0)
        self.sd[self.sd < 1e-8] = 1.0
        return self

    def __call__(self, X):
        return (X - self.mu) / self.sd


class Ridge:
    """y ~ b + X w, minimising ||y - b - X w||^2 + alpha ||w||^2 on standardised X (intercept unpenalised). alpha chosen by grouped CV."""

    def __init__(self, alphas=(1e-2, 1e-1, 1, 10, 100, 1e3, 1e4, 1e5), folds=5, seed=0, sample_weight=None):
        self.alphas, self.folds, self.seed = alphas, folds, seed

    @staticmethod
    def _solve(G, y, alphas):
        """Dual ridge through the eigendecomposition of the (n,n) Gram matrix. Returns dict alpha -> dual coefficients."""
        lam, U = np.linalg.eigh(G)
        lam = np.clip(lam, 0, None)
        Uty = U.T @ y
        return {a: U @ (Uty / (lam + a)) for a in alphas}

    def fit(self, X, y, groups=None):
        X = np.asarray(X, np.float64)
        y = np.asarray(y, np.float64)
        self.std = Standardizer().fit(X)
        Z = self.std(X)
        self.b = float(y.mean())
        yc = y - self.b
        G = Z @ Z.T
        if groups is None or len(self.alphas) == 1:
            self.alpha = self.alphas[0]
        else:
            err = {a: 0.0 for a in self.alphas}
            for tr, va in group_folds(groups, self.folds, self.seed):
                m = yc[tr].mean()
                sol = self._solve(G[np.ix_(tr, tr)], yc[tr] - m, self.alphas)
                for a, c in sol.items():
                    pred = G[np.ix_(va, tr)] @ c + m
                    err[a] += float(((pred - yc[va]) ** 2).sum())
            self.alpha = min(err, key=err.get)
            self.cv_mse = err[self.alpha] / len(y)
        c = self._solve(G, yc, [self.alpha])[self.alpha]
        self.w = Z.T @ c
        return self

    def predict(self, X):
        return self.b + self.std(np.asarray(X, np.float64)) @ self.w


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or a[ok].std() < 1e-12 or b[ok].std() < 1e-12:
        return float('nan')
    return float(np.corrcoef(a[ok], b[ok])[0, 1])
