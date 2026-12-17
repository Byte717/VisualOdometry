import numpy as np

from depthModelMax.v6 import dist


def test_tilted_median_minimises_scale_only_absrel():
    c = np.linspace(-0.5, 0.7, 61)
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(61) * 0.3, size=5)
    r = dist.readouts(P, c)['tilted_median']
    for b in range(5):
        s = np.exp(np.linspace(-0.8, 1.0, 4001))
        risk = (P[b][None] * np.abs(s[:, None] * np.exp(-c)[None] - 1)).sum(1)
        assert abs(np.log(s[risk.argmin()]) - r[b]) < 0.03


def test_readouts_point_mass():
    c = np.linspace(-1, 1, 21)
    P = np.zeros((1, 21)); P[0, 14] = 1.0
    out = dist.readouts(P, c)
    assert all(abs(v[0] - c[14]) < 1e-9 for v in out.values())


def test_gaussian_to_bins_sums_to_one_and_centres():
    c = np.linspace(-1, 1, 41)
    P = dist.gaussian_to_bins(np.array([0.2]), np.array([0.1]), c)
    assert abs(P.sum() - 1) < 1e-9 and abs(c[P.argmax()] - 0.2) < 0.06


def test_pixel_risk_decision_reduces_to_median_without_noise():
    c = np.linspace(-0.5, 0.5, 41)
    P = np.exp(-0.5 * ((c - 0.1) / 0.05) ** 2); P = (P / P.sum())[None]
    y = dist.pixel_risk_decision(P, c, np.zeros(10))
    assert abs(y[0] - 0.1) < 0.03


def test_calibration_of_correct_distribution():
    rng = np.random.default_rng(1)
    c = np.linspace(-1, 1, 81)
    mu = rng.normal(0, 0.2, 2000); y = mu + rng.normal(0, 0.1, 2000)
    P = dist.gaussian_to_bins(mu, np.full(2000, 0.1), c)
    cal = dist.calibration(P, c, y)
    assert abs(cal['coverage_80'] - 0.8) < 0.05 and abs(cal['coverage_50'] - 0.5) < 0.05
