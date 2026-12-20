import numpy as np
import pandas as pd
import pytest

from depthModelMax.v6.mv import av2, eth3d


def fake_log():
    lg = av2.Log.__new__(av2.Log)
    ts = np.array([0, 100, 200], dtype=np.int64)
    yaw = np.deg2rad([0, 10, 20])
    q = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], 1)           # rotation about z (Hamilton, w first)
    t = np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0]], float)
    lg._T = ts
    lg._p = np.c_[q, t]
    lg.ego_T_sensor = {'cam': av2.T_of([1, 0, 0, 0], [1.5, 0, 1.4])}
    lg.ann = None
    return lg


def test_pose_interpolation_and_composition():
    lg = fake_log()
    T = lg.city_T_ego(50)
    assert np.allclose(T[:3, 3], [5, 0, 0], atol=1e-9)
    yaw = np.arctan2(T[1, 0], T[0, 0])
    assert abs(np.rad2deg(yaw) - 5.0) < 1e-3                                      # nlerp is exact enough for small steps
    Twc = lg.T_wc('cam', 100)
    # camera centre in the world = ego position + R_ego (1.5, 0, 1.4)
    R = av2.quat_to_R(np.array([np.cos(np.deg2rad(5)), 0, 0, np.sin(np.deg2rad(5))]))
    assert np.allclose(Twc[:3, 3], np.array([10, 0, 0]) + R @ np.array([1.5, 0, 1.4]), atol=1e-9)
    assert lg.ego_displacement(0, 200) == pytest.approx(20.0)


def test_thin_prism_fisheye_identity_and_center():
    p = [1000.0, 1000.0, 500.0, 400.0, 0, 0, 0, 0, 0, 0, 0, 0]
    u, v = eth3d.thin_prism_fisheye_project(np.array([0.0]), np.array([0.0]), p)
    assert abs(u[0] - 500) < 1e-9 and abs(v[0] - 400) < 1e-9
    # equidistant model with no distortion terms: r_d = theta
    x = np.array([0.3]); u, _ = eth3d.thin_prism_fisheye_project(x, np.array([0.0]), p)
    assert abs((u[0] - 500) / 1000 - np.arctan(0.3)) < 1e-12


def test_colmap_pose_parsing(tmp_path):
    (tmp_path / 'images.txt').write_text('# c\n1 1 0 0 0 1 2 3 0 dslr_images/A.JPG\n\n')
    im = eth3d.read_images(tmp_path / 'images.txt')['A.JPG']
    assert np.allclose(im['T_cw'][:3, 3], [1, 2, 3]) and np.allclose(im['T_wc'][:3, 3], [-1, -2, -3])
    assert np.allclose(im['T_wc'] @ im['T_cw'], np.eye(4))


def test_epipolar_matrix_zero_on_true_correspondences():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'DepthModelMax_Research/campaigns/v6_development_20261216/session5/src'))
    import s5tri
    rng = np.random.default_rng(0)
    R = av2.quat_to_R(np.array([0.99, 0.05, -0.08, 0.03])); t = np.array([0.4, -0.1, 0.3])
    K = (500.0, 500.0, 320.0, 240.0)
    X = rng.uniform([-1, -1, 2], [1, 1, 6], (50, 3))
    Xb = X @ R.T + t
    pa = np.c_[K[0] * X[:, 0] / X[:, 2] + K[2], K[1] * X[:, 1] / X[:, 2] + K[3]]
    pb = np.c_[K[0] * Xb[:, 0] / Xb[:, 2] + K[2], K[1] * Xb[:, 1] / Xb[:, 2] + K[3]]
    good, la, ang, rep = s5tri.triangulate(pa, pb, K, K, R, t, epi_px=0.01, min_deg=0.0)
    assert good.all() and np.allclose(la, X[:, 2], atol=1e-6)               # metric depth recovered exactly from noise-free correspondences
