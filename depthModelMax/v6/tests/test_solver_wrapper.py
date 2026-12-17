"""V6 geometry adapter: `foundations.solve(solver='lm'|'robust')` on the generative model xy = uv z / f, z_pred = z - t0."""
import math

import numpy as np
import pytest
import torch

from depthModelMax.v5 import backend
from depthModelMax.v6 import campaign as C

backend.add_pinned_moge(C.V5_CAMPAIGN)
from depthModelMax.v6 import foundations as FD  # noqa: E402
from moge.utils.geometry_torch import normalized_view_plane_uv  # noqa: E402


def points(z_true, f0, t0, noise=0.0, seed=0):
    H, W = z_true.shape
    uv = normalized_view_plane_uv(W, H, dtype=torch.float64).numpy()
    xy = uv * z_true[..., None] / f0
    pts = np.concatenate([xy, (z_true - t0)[..., None]], -1)
    if noise:
        pts = pts * (1 + noise * np.random.default_rng(seed).standard_normal(pts.shape))
    return torch.from_numpy(pts).float()[None]


def scene(kind, H=48, W=64):
    v, u = np.mgrid[0:H, 0:W]
    uu, vv = (u / (W - 1) - .5) * 2, (v / (H - 1) - .5) * 2
    if kind == 'tilted':
        return 1.0 + 0.4 * uu + 0.2 * vv
    if kind == 'room':
        return np.where(np.abs(uu) > 0.7, 1.4 - 1.2 * (np.abs(uu) - 0.7), 2.0) * (1 - 0.25 * vv * (vv > 0.3))
    if kind == 'ground':
        return np.where(vv > -0.2, 0.9 / np.maximum(vv + 0.25, 1e-2) * 0.35, 6.0).clip(0.3, 6.0)
    if kind == 'flat':
        return np.full((H, W), 1.0)
    raise ValueError(kind)


@pytest.mark.parametrize('kind', ['tilted', 'room', 'ground'])
@pytest.mark.parametrize('f0,t0', [(1.0, 0.0), (1.3, 0.15), (0.8, -0.1)])
def test_healthy_parity_and_exactness(kind, f0, t0):
    z = scene(kind)
    p = points(z, f0, t0)
    m = torch.ones(1, *z.shape, dtype=torch.bool)
    fl, tl = FD.solve(p, m, None, 'lm')
    fr, tr = FD.solve(p, m, None, 'robust')
    assert fr == pytest.approx(f0, rel=2e-2) and tr == pytest.approx(t0, abs=2e-2)
    assert abs(tl - tr) < 2e-2 and abs(fl - fr) / f0 < 2e-2


def test_known_focal_branch():
    z = scene('room'); p = points(z, 1.2, 0.2); m = torch.ones(1, *z.shape, dtype=torch.bool)
    for sv in ('lm', 'robust'):
        f, t = FD.solve(p, m, 1.2, sv)
        assert f == pytest.approx(1.2) and t == pytest.approx(0.2, abs=1e-2)


def test_large_positive_shift_robust_is_feasible_and_accurate():
    z = scene('ground')
    p = points(z, 1.1, 0.5)
    m = torch.ones(1, *z.shape, dtype=torch.bool)
    f, t = FD.solve(p, m, None, 'robust')
    assert math.isfinite(f) and math.isfinite(t)
    assert f == pytest.approx(1.1, rel=0.05) and t == pytest.approx(0.5, abs=0.05)
    assert float((p[0, ..., 2] + t).min()) > 0


def test_positive_depth_after_shift_under_noise():
    z = scene('room')
    for seed in range(5):
        p = points(z, 1.0, 0.1, noise=0.03, seed=seed)
        m = torch.ones(1, *z.shape, dtype=torch.bool)
        f, t = FD.solve(p, m, None, 'robust')
        if math.isfinite(t):
            assert 0.2 < f < 5.0
            assert float(((p[0, ..., 2] + t)[m[0]] > 0).float().mean()) > 0.95


def test_degenerate_fronto_parallel_does_not_crash():
    z = scene('flat'); p = points(z, 1.0, 0.3); m = torch.ones(1, *z.shape, dtype=torch.bool)
    f, t = FD.solve(p, m, None, 'robust')
    assert (not math.isfinite(t)) or (math.isfinite(f) and f > 0)


def test_empty_mask_does_not_crash():
    z = scene('room'); p = points(z, 1.0, 0.0); m = torch.zeros(1, *z.shape, dtype=torch.bool)
    f, t = FD.solve(p, m, None, 'robust')
    assert math.isfinite(f) or math.isnan(f)
