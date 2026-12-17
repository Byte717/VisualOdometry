import numpy as np
import pytest

from depthModelMax.v6 import oracle


def _scene(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(1.0, 20.0, n)


def test_best_scale_exact():
    g = _scene()
    p = g / 1.25
    assert oracle.best_scale(p, g) == pytest.approx(1.25, rel=1e-9)
    assert oracle.absrel(oracle.best_scale(p, g) * p, g) < 1e-12


def test_best_scale_matches_brute_force():
    rng = np.random.default_rng(1)
    g = _scene(); p = g * np.exp(rng.normal(0, 0.2, g.size)) * 0.8
    s = oracle.best_scale(p, g)
    grid = np.linspace(0.5, 2.0, 3001)
    vals = [oracle.absrel(x * p, g) for x in grid]
    assert oracle.absrel(s * p, g) <= min(vals) + 1e-9


def test_scale_shift_recovers_affine():
    g = _scene(); p = g / 1.3 - 0.7 + 0.0
    assert p.min() > 0
    a, s, t = oracle.best_scale_shift(p, g)
    assert a < 1e-3
    assert s == pytest.approx(1.3, rel=2e-2) and t == pytest.approx(0.7, abs=5e-2)


def test_scale_shift_never_worse_than_scale():
    rng = np.random.default_rng(2)
    g = _scene(); p = g * np.exp(rng.normal(0, 0.1, g.size)) * 0.9
    a, _, _ = oracle.best_scale_shift(p, g)
    assert a <= oracle.absrel(oracle.best_scale(p, g) * p, g) + 1e-6


def test_scale_shift_positive_depth():
    g = _scene(); p = 0.5 * g + 0.2
    a, s, t = oracle.best_scale_shift(p, g)
    assert (p + t).min() > 0 and s > 0


def test_inverse_affine_exact():
    g = _scene(); p = 1.0 / (0.8 / g + 0.01)       # 1/p = 0.8/g + 0.01  -> D = 1/(a*(1/p)+b) with a=1.25, b=-0.0125
    a, aa, bb = oracle.best_inverse_affine(p, g)
    assert a < 1e-3


def test_spatial_oracle_recovers_smooth_field_and_rejects_noise():
    rng = np.random.default_rng(3)
    h, w = 96, 128
    ys, xs = np.mgrid[0:h, 0:w]
    ys, xs = ys.ravel().astype(float), xs.ravel().astype(float)
    g = rng.uniform(1.0, 20.0, ys.size)
    field = 0.25 * (xs / (w - 1) - 0.5) + 0.15 * (ys / (h - 1) - 0.5)
    p = g * np.exp(-field)
    r = oracle.spatial_oracle(p, g, ys, xs, (h, w), grid=3, lam=0.1)
    assert r['spatial_support'] < 0.2 * r['global_support'] + 1e-3
    # pure iid noise: the spatial fit must not beat the global control by a meaningful margin on held-out pixels
    p2 = g * np.exp(rng.normal(0, 0.2, g.size))
    r2 = oracle.spatial_oracle(p2, g, ys, xs, (h, w), grid=4, lam=1.0)
    assert r2['spatial_support'] >= 0.98 * r2['global_support']


def test_ladder_monotone_on_support_free_rungs():
    rng = np.random.default_rng(4)
    g = _scene(); p = 0.8 * g * np.exp(rng.normal(0, 0.15, g.size))
    r = oracle.ladder(p, g)
    assert r['absrel_scale'] <= r['absrel_raw']
    assert r['absrel_scale_shift'] <= r['absrel_scale'] + 1e-3
