import math

import numpy as np
import pytest

from pilots.common import focal as F, resolve as R, sampling as S, stats as ST, weights as W
from synth import Scene


# ---------------------------------------------------------------- weights
def test_clamp01_and_nan():
    assert W.clamp01(-3) == 0 and W.clamp01(7) == 1 and W.clamp01(float('nan')) == 0 and W.clamp01(0.3) == 0.3
    assert (np.asarray(W.clamp01(np.array([-1, 0.5, 2]))) == np.array([0, 0.5, 1])).all()


def test_shrinkage_weight_range_and_edges():
    assert W.shrinkage_weight(0.02, 0.01) == 0.0                   # cue worse than base: no weight (negative ratio clamped)
    assert W.shrinkage_weight(0.0, 0.01) == 1.0
    assert W.shrinkage_weight(0.005, 0.01, 0.0) == pytest.approx(0.5)
    assert W.shrinkage_weight(0.004, 0.01, 0.005) == 1.0           # below var_min: clamped to 1, not > 1
    assert W.shrinkage_weight(float('nan'), 0.01) == 0.0 and W.shrinkage_weight(0.01, -1) == 0.0
    assert W.shrinkage_weight(0.001, 0.0) == 0.0                   # degenerate base variance
    for vc in np.linspace(0, 0.05, 11):
        assert 0.0 <= W.shrinkage_weight(vc, 0.02, 0.005) <= 1.0


def test_consensus_weights_nonneg_and_sum1_even_when_unconstrained_solution_is_negative():
    # strongly correlated estimators with very different variances: unconstrained min-variance weights contain a negative entry
    S_ = np.array([[1.0, 0.95], [0.95, 1.0]]) * np.outer([0.05, 0.12], [0.05, 0.12])
    unc = np.linalg.solve(S_, np.ones(2)); unc /= unc.sum()
    assert unc.min() < 0
    w, var = W.nonneg_consensus_weights(S_)
    assert (w >= 0).all() and w.sum() == pytest.approx(1.0) and w[1] == 0 and var == pytest.approx(S_[0, 0], rel=1e-6)
    S3 = np.diag([0.01, 0.02, 0.04])
    w3, v3 = W.nonneg_consensus_weights(S3)
    assert w3.sum() == pytest.approx(1) and (w3 > 0).all() and v3 < 0.01     # independent: combining helps


# ---------------------------------------------------------------- stats
def test_oracle_scale_recovers_known_factor_and_absrel():
    rng = np.random.default_rng(0)
    gt = rng.uniform(1, 8, 500)
    pred = gt * np.exp(-0.2) * np.exp(rng.normal(0, 0.03, 500))
    y = ST.oracle_log_scale(np.log(pred), gt)
    assert y == pytest.approx(0.2, abs=0.01)
    assert ST.absrel(np.log(pred), gt, y) < ST.absrel(np.log(pred), gt, 0.0)


def test_partial_corr_removes_confounder():
    rng = np.random.default_rng(1)
    z = rng.normal(size=2000)
    x, y = z + 0.3 * rng.normal(size=2000), z + 0.3 * rng.normal(size=2000)
    assert np.corrcoef(x, y)[0, 1] > 0.8 and abs(ST.partial_corr(x, y, z)) < 0.1
    y2 = y + 0.8 * x
    assert ST.partial_corr(x, y2, z) > 0.4


def test_icc_and_cluster_bootstrap():
    rng = np.random.default_rng(2)
    g = np.repeat(np.arange(60), 4)
    y = rng.normal(0, 1, 60)[g] * np.sqrt(0.5) + rng.normal(0, 1, 240) * np.sqrt(0.5)
    icc, m0, k = ST.icc_oneway(y, g)
    assert 0.3 < icc < 0.7 and m0 == pytest.approx(4) and k == 60
    p, lo, hi, _ = ST.cluster_bootstrap(lambda ii: float(np.mean(y[ii])), g, 300, 0)
    assert lo < p < hi


def test_geomean_and_mdr():
    assert ST.geomean_change([0.1, -0.1]) == pytest.approx(math.sqrt(1.1 * 0.9) - 1)
    assert ST.min_detectable_r(223) < ST.min_detectable_r(30) < 0.6


# ---------------------------------------------------------------- focal conventions
def test_focal_norm_resolution_independent():
    f_px, h, w = 1605.57, 1440, 1920
    fn = F.norm_from_px(f_px, h, w)
    f_small = F.rescale_px(f_px, (h, w), (360, 480))
    assert F.norm_from_px(f_small, 360, 480) == pytest.approx(fn, rel=1e-9)
    assert F.px_from_norm(fn, h, w) == pytest.approx(f_px)
    assert F.log_focal_error(fn * math.exp(0.07), fn) == pytest.approx(0.07)


# ---------------------------------------------------------------- reference re-solve
def test_resolve_recovers_shift_at_true_focal():
    sc = Scene(ell=0.0)
    d = sc.depth(sc.f)
    assert np.nanmax(np.abs(d - sc.Z_true)) < 5e-3 * sc.Z_true.max()


def test_flat_scene_elasticity_is_one_and_deep_scene_less():
    flat = Scene(obj_w=0.01, obj_h=0.01)               # (nearly) fronto-parallel: depth scales exactly with the assumed focal
    e_flat = R.elasticity(flat.points, flat.valid, flat.f)
    assert e_flat == pytest.approx(1.0, abs=0.05)
    deep = Scene(wall_z=1.0, extra_depth_spread=6.0)   # depths from 1 m to ~10 m
    e_deep = R.elasticity(deep.points, deep.valid, deep.f)
    assert 0.2 < e_deep < 0.6


def test_resolve_uses_only_given_focal():
    sc = Scene()
    d1, t1 = R.planar_depth(sc.points, sc.valid, sc.f * 1.2, scale=sc.s)
    d2, t2 = R.planar_depth(sc.points, sc.valid, sc.f * 1.2, scale=sc.s)
    assert t1 == t2 and np.array_equal(np.nan_to_num(d1), np.nan_to_num(d2))
    assert np.nanmedian(d1) > np.nanmedian(sc.depth(sc.f))     # larger assumed focal -> larger depth


def test_backproject_roundtrip():
    sc = Scene(ell=0.0)
    X = R.backproject(sc.Z_true, sc.f)
    u, v = R.uv_grid(sc.h, sc.w)
    assert np.allclose(sc.f * X[..., 0] / X[..., 2], u) and np.allclose(sc.f * X[..., 1] / X[..., 2], v)


# ---------------------------------------------------------------- sampling
def test_bilinear_exact_on_linear_ramp_and_index_inverse():
    h, w = 20, 30
    ramp = np.add.outer(np.arange(h) * 2.0, np.arange(w) * 3.0)
    pick = np.array([5 * w + 7, 0, h * w - 1, 10 * w + 29])
    yx = np.stack([((pick // w) + .5) / h, ((pick % w) + .5) / w], 1)
    assert (S.pixel_index_from_yx(yx, h, w) == pick).all()
    assert np.allclose(S.bilinear(ramp, yx), ramp.ravel()[pick])
    mid = np.array([[(4.5 + .5) / h, (6.5 + .5) / w]])
    assert S.bilinear(ramp, mid)[0] == pytest.approx(ramp[4, 6] * .25 + ramp[5, 6] * .25 + ramp[4, 7] * .25 + ramp[5, 7] * .25)
