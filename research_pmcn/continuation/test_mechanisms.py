import numpy as np

from .geometry import aligned_log, align_gauge, floor_plane, solve_plane
from .occlusion import occluded


def test_inverse_depth_gauge_recovers_scale_and_origin():
    p = np.linspace(.8, 10., 96).reshape(8, 12)
    q = 1.5 / (1 / p - .03)
    gauge = align_gauge(p, q, 'inverse')
    np.testing.assert_allclose(aligned_log(q, gauge), np.log(p), atol=1e-10)


def test_noisy_affine_reconstruction():
    x, y = np.mgrid[-2:3, -2:3]
    design = np.c_[np.ones(x.size), x.ravel(), y.ravel()]
    truth = np.array([1., .08, .03])
    values = (design @ truth)[None, :]
    output = solve_plane(values, design, np.ones_like(values))[0]
    np.testing.assert_allclose(output, truth, atol=5e-5)


def test_horizontal_plane_offset_scales_with_depth():
    K = np.array([[125., 0, 63.5], [0, 125., 39.5], [0, 0, 1.]])
    yy, _ = np.mgrid[:80, :128]
    depth = np.where(yy > 40, 125. * 1.55 / (yy - 39.5), 0)
    height, _, _ = floor_plane(depth, K)
    height_twice, _, _ = floor_plane(2. * depth, K)
    np.testing.assert_allclose([height, height_twice], [1.55, 3.10], atol=1e-9)


def test_virtual_occlusion_direction_and_plane_null():
    depth = np.full((32, 64), 4., dtype=np.float32)
    value, _ = occluded(depth, 100., .2)
    assert value.sum() == 0
    depth[8:24, 28:36] = 1.
    value, valid = occluded(depth, 100., .2)
    flipped, flipped_valid = occluded(depth[:, ::-1].copy(), 100., -.2)
    assert value.sum() > 0
    assert not value[depth < 2].any()
    np.testing.assert_array_equal(value, flipped[:, ::-1])
    np.testing.assert_array_equal(valid, flipped_valid[:, ::-1])
