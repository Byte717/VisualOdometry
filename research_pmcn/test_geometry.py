import numpy as np
import pytest

from .geometry import (
    frequency, inverse_depth_plane, jacobian, metric, metric_factors, plane_depth,
    plane_metric, resize_camera, unproject,
)


@pytest.mark.parametrize('scale', [0.01, 0.5, 2.0, 71.0])
def test_scale(scale):
    k = np.array([[0.04, 0.10], [0.07, -0.033]])
    j = np.array([[0.01, 0.002], [0.002, 0.02], [-0.004, 0.003]])
    g, gs = metric(j), metric(j * scale)
    m, h, _ = metric_factors(g)
    ms, hs, _ = metric_factors(gs)
    np.testing.assert_allclose(gs, scale ** 2 * g)
    np.testing.assert_allclose(h, hs)
    np.testing.assert_allclose(ms, scale * m)
    np.testing.assert_allclose(frequency(k, gs) * scale, frequency(k, g))


def test_affine_and_plane():
    camera = np.array([[520, 9, 180], [0, 420, 130], [0, 0, 1.]])
    p = np.array([275.3, 89.6])
    normal = np.array([.28, -.49, .83])
    a = np.array([[1.42, .33, 11], [-.15, .64, -9], [0, 0, 1]])
    k = np.array([.03, -.17])
    changed = (a @ np.r_[p, 1])[:2]
    inverse = inverse_depth_plane(p, camera, normal, 2.1)
    q = inverse @ np.r_[p, 1]
    g = plane_metric(p, np.r_[q, inverse[:2]], camera)
    cp = a @ camera
    new_inverse = inverse_depth_plane(changed, cp, normal, 2.1)
    g_new = plane_metric(changed, np.r_[q, new_inverse[:2]], cp)
    ai = np.linalg.inv(a[:2, :2])
    np.testing.assert_allclose(g_new, ai.T @ g @ ai, atol=1e-15)
    np.testing.assert_allclose(frequency(ai.T @ k, g_new), frequency(k, g), rtol=1e-12)

    eps = 1e-3 * np.eye(2)
    xyz = lambda px: unproject(px, plane_depth(px, camera, normal, 2.1), camera)
    finite_diff = ((xyz(p + eps) - xyz(p - eps)) / 0.002).T
    np.testing.assert_allclose(finite_diff, jacobian(p, 1 / q, -inverse[:2] / q ** 2, camera), atol=1e-11)


def test_rectified_frequency_and_resize():
    g = np.array([[1e-4, 0], [0, 4e-4]])
    assert frequency(np.array([0.05, 0]), g) == pytest.approx(5)
    with pytest.raises(ValueError):
        metric_factors(np.diag([0., 1.]))
    camera = np.array([[400, 0, 31], [0, 300, 27], [0, 0, 1.]])
    p = np.array([59., 10.])
    scale = np.array([0.7, 1.4])
    offset = np.array([13, 8])
    resized = (p - offset + .5) * scale - .5
    np.testing.assert_allclose(
        unproject(resized, 2.1, resize_camera(camera, scale, offset)), unproject(p, 2.1, camera))
