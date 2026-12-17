import numpy as np

from depthModelMax.v6 import cachedata as cd, heads


def test_ridge_recovers_linear_signal_and_grouped_cv_runs():
    rng = np.random.default_rng(0)
    n, d = 300, 20
    X = rng.normal(size=(n, d))
    w = rng.normal(size=d)
    y = X @ w + 0.1 * rng.normal(size=n)
    groups = np.repeat(np.arange(30), 10)
    m = heads.Ridge().fit(X, y, groups)
    assert heads.corr(m.predict(X), y) > 0.99
    Xt = rng.normal(size=(100, d))
    assert heads.corr(m.predict(Xt), Xt @ w) > 0.98


def test_ridge_wide_matches_primal():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 200)); y = rng.normal(size=40)
    m = heads.Ridge(alphas=(10.0,)).fit(X, y)
    Z = (X - X.mean(0)) / X.std(0)
    w = np.linalg.solve(Z.T @ Z + 10.0 * np.eye(200), Z.T @ (y - y.mean()))
    assert np.allclose(m.predict(X), y.mean() + Z @ w, atol=1e-8)


def test_group_folds_keep_groups_whole():
    groups = np.repeat(np.arange(12), 5)
    for tr, va in heads.group_folds(groups, 4):
        assert not set(groups[tr]) & set(groups[va])


def test_oracle_log_scale_exact_and_absrel_rows():
    rng = np.random.default_rng(2)
    g = rng.uniform(1, 30, (3, 500)).astype(np.float32)
    logD = np.log(g / 1.3)
    y = cd.oracle_log_scale(logD, g)
    assert np.allclose(y, np.log(1.3), atol=1e-5)
    assert np.allclose(cd.absrel_rows(logD, g, y), 0, atol=1e-4)
    assert np.allclose(cd.absrel_rows(logD, g, 0.0), np.abs(1 / 1.3 - 1), atol=1e-4)


def test_weighted_median_rows_ignores_nan():
    v = np.array([[1.0, 2.0, np.nan, 100.0]]); w = np.array([[1.0, 1.0, 5.0, 1.0]])
    assert cd.weighted_median_rows(v, w)[0] == 2.0
