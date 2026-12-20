"""Hypersim / TartanAir real-file readers (session 3): synthetic-geometry unit tests always run; real-file tests run only if the
campaign scratch samples exist (they are deleted at closeout and re-fetchable with scripts/s3_fetch_samples.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.data.remote_zip import Budget, BudgetExceeded  # noqa: E402
from research_reset.training import real_adapters as RA  # noqa: E402

REAL = ROOT / 'DepthModelMax_Research/.scratch/research_reset_s3_20261219/real'


def M_from_K(K, R, W, H):
    """Build the OpenGL-convention M_cam_from_uv that corresponds to pinhole K (0-based centre convention) seen through virtual rotation R."""
    Kc = K.copy(); Kc[0, 2] += 0.5; Kc[1, 2] += 0.5
    B = np.array([[2.0 / W, 0, -1.0], [0, -2.0 / H, 1.0], [0, 0, 1.0]])
    N = R.T @ np.linalg.inv(Kc)                       # ray_cv ∝ N p
    F = np.diag([1.0, -1.0, -1.0])
    return F @ N @ np.linalg.inv(B) @ np.eye(3) * 1.0  # F^-1 = F


def test_standard_hypersim_camera_gives_the_known_focal_length():
    M = np.array([[0.5773502886169104, 0, 0], [0, 0.4330127164626828, 0], [0, 0, -1.0]])
    K, R, _ = RA.hypersim_pinhole(M, 1024, 768)
    assert abs(K[0, 0] - 886.81) < 0.01 and abs(K[1, 1] - 886.81) < 0.01
    assert abs(K[0, 2] - 511.5) < 1e-6 and abs(K[1, 2] - 383.5) < 1e-6 and np.allclose(R, np.eye(3), atol=1e-9)


def test_tilt_shift_matrix_is_recovered_as_pinhole_plus_virtual_rotation():
    from scipy.spatial.transform import Rotation
    K = np.array([[887.5, 0, 573.0], [0, 887.5, 457.0], [0, 0, 1.0]])
    Rq = Rotation.from_euler('xyz', [0.4, -0.2, 0.1], degrees=True).as_matrix()
    M = M_from_K(K, Rq, 1024, 768)
    K2, R2, N = RA.hypersim_pinhole(M, 1024, 768)
    assert np.allclose(K2, K, atol=1e-6) and np.allclose(R2, Rq, atol=1e-9)


def test_budget_refuses_to_exceed_the_cap(tmp_path):
    b = Budget(tmp_path / 'b.json', 100)
    b.charge('u', 60)
    with pytest.raises(BudgetExceeded):
        b.charge('u', 41)
    b.charge('u', 40)
    assert Budget(tmp_path / 'b.json', 100).state['bytes'] == 100        # persistent across processes


def test_plane_test_prefers_the_correct_depth_convention():
    h, w, f = 120, 160, 100.0
    K = np.array([[f, 0, w / 2 - .5], [0, f, h / 2 - .5], [0, 0, 1.0]])
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    ray = np.stack([(u - K[0, 2]) / f, (v - K[1, 2]) / f, np.ones_like(u, dtype=float)], -1)
    z = 4.0 / (ray @ np.array([0.1, -0.3, 1.0]))               # a plane
    valid = np.ones((h, w), bool)
    planar = RA.planar_vs_range_test(z, valid, K)
    rng = RA.planar_vs_range_test(z * np.linalg.norm(ray, axis=-1), valid, K)
    assert planar['planar_inliers'] > 0.95 and planar['range_inliers'] < planar['planar_inliers']
    assert rng['range_inliers'] > 0.95 and rng['planar_inliers'] < rng['range_inliers']


@pytest.mark.skipif(not (REAL / 'hypersim' / 'metadata_camera_parameters.csv').exists(), reason='real samples not present (deleted at closeout)')
def test_real_hypersim_frames():
    pytest.importorskip('h5py')
    for scene, f in (('ai_001_001', 0), ('ai_037_002', 0), ('ai_023_005', 30)):
        s, ex = RA.load_hypersim(REAL / 'hypersim', scene, f)
        assert s.depth_type == 'planar' and s.units == 'm' and s.rgb.shape[:2] == s.depth.shape == (768, 1024)
        assert (s.depth[s.valid] <= ex['range'][s.valid] * 1.0001).all()          # planar <= range
        assert ((ex['entity'] == -1) == ~s.valid).all()                          # invalid == no-hit
    s, _ = RA.load_hypersim(REAL / 'hypersim', 'ai_037_002', 0)
    assert abs(s.K[0, 2] - 511.5) > 50 and s.meta['virtual_rotation_deg'] > 0.3      # the tilt-shift scene is not a centred pinhole


@pytest.mark.skipif(not (REAL / 'tartanair').exists(), reason='real samples not present (deleted at closeout)')
def test_real_tartanair_frames():
    s, ex = RA.load_tartanair(REAL / 'tartanair', 'neighborhood', 'Easy', 'P000', 300)
    assert s.hw == (480, 640) and ex['sky'].mean() > 0.05 and not s.valid[ex['sky']].any()
    pl = RA.planar_vs_range_test(s.depth, s.valid, s.K)
    assert pl['planar_inliers'] > pl['range_inliers']                          # the stored values are planar z-depth
