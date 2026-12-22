import numpy as np

from .camera import metric_camera_response, panorama_view


def test_panorama_flat_plane_preserves_axial_metres_and_invalidity():
    rows, cols = 1024, 2048
    longitude = ((np.arange(cols) + .5)/cols - .5) * 2*np.pi
    latitude = ((np.arange(rows) + .5)/rows - .5) * np.pi
    camera_cos = np.cos(latitude[:, None]) * np.cos(longitude[None, :])
    dist = np.divide(4., camera_cos, where=camera_cos > 0, out=np.full_like(camera_cos, np.nan))
    rgb = np.full((rows, cols, 3), 70, np.uint8)
    view, depth, k = panorama_view(rgb, dist, 100., (49, 65), 84.)
    assert view.shape == (49, 65, 3) and (view == 70).all()
    assert np.allclose(depth, 4.0, atol=.008, rtol=0)
    assert k[0, 2] == 32 and k[1, 2] == 24
    _, behind, _ = panorama_view(rgb, dist, 100., (49, 65), 84., yaw=180.)
    assert np.isnan(behind).all()


def test_metric_response_ignores_invalid_predictions_and_preserves_ratios():
    u = np.array([1., 3., 6., 2.], np.float32)
    k = np.array([2., 3., 3., 1e20], np.float32)
    mask = np.array([True, True, True, False])
    y, log_change = metric_camera_response(u, k, mask, mask)
    assert np.allclose(y[:3] / u[:3], 1.) and abs(log_change) < 1e-12
    assert y[3] == 0
