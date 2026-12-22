"""Regression for the calibrated skew reported by Hypersim scene ai_043_005."""

import numpy as np
import pytest

from research_reset.training.real_adapters import hypersim_pinhole


def test_induced_hypersim_skew_can_be_rectified_without_changing_rays():
    width, height = 1024, 768
    skewed = np.array([[880., -2.7319, 500.], [0., 882., 390.], [0., 0., 1.]])
    gl_axes = np.diag([1., -1., -1.])
    raster_to_uv = np.array([[2. / width, 0., -1.], [0., -2. / height, 1.], [0., 0., 1.]])
    camera_matrix = gl_axes @ np.linalg.inv(skewed) @ np.linalg.inv(raster_to_uv)

    with pytest.raises(ValueError, match='skew'):
        hypersim_pinhole(camera_matrix, width, height)
    k, rotation, _ = hypersim_pinhole(camera_matrix, width, height, allow_skew=True)
    assert k[0, 1] == pytest.approx(-2.7319, abs=1e-10)
    np.testing.assert_allclose(rotation, np.eye(3), atol=1e-12)
    pinhole = k.copy()
    pinhole[0, 1] = 0.
    pixels = np.array([[0., 0., 1.], [430., 248., 1.], [width - 1., height - 1., 1.]]).T
    original_rays = np.linalg.solve(k, pixels)
    fixed_pixels = (pinhole @ np.linalg.inv(k)) @ pixels
    np.testing.assert_allclose(np.linalg.solve(pinhole, fixed_pixels), original_rays, atol=1e-12)
