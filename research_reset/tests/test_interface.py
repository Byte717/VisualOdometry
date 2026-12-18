import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.data import interface as DI  # noqa: E402


def synthetic(h=48, w=64, seed=0):
    rng = np.random.default_rng(seed)
    depth = rng.uniform(1.0, 10.0, (h, w)).astype(np.float32)
    valid = rng.random((h, w)) > 0.2
    depth = np.where(valid, depth, 0).astype(np.float32)
    K = DI.K_from_vector([50.0, 52.0, 31.0, 22.5])
    return DI.DepthSample(rgb=rng.integers(0, 255, (h, w, 3), dtype=np.uint8), depth=depth, valid=valid, K=K,
                          dataset='syn', scene='syn/0', sample_id='syn_0', split='test', exposure='synthetic', gt_source='synthetic')


def backproject(s, v, u):
    K = s.K
    z = s.depth[v, u]
    return np.array([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])


def test_planar_range_roundtrip():
    s = synthetic()
    r = DI.to_range(s)
    assert r.depth_type == 'range'
    assert (r.depth[s.valid] >= s.depth[s.valid]).all()          # range >= planar depth
    back = DI.to_planar(r)
    np.testing.assert_allclose(back.depth[s.valid], s.depth[s.valid], rtol=1e-6)
    # the principal point pixel has range == planar depth
    s2 = synthetic(); s2.K = DI.K_from_vector([50, 50, 10, 10]); s2.valid[10, 10] = True; s2.depth[10, 10] = 3.0
    assert abs(DI.to_range(s2).depth[10, 10] - 3.0) < 1e-6


def test_crop_preserves_3d_points():
    s = synthetic()
    c = DI.crop(s, 5, 7, 40, 30)
    for (v, u) in [(0, 0), (10, 20), (29, 39)]:
        if c.valid[v, u]:
            np.testing.assert_allclose(backproject(c, v, u), backproject(s, v + 7, u + 5), rtol=1e-9)


def test_hflip_preserves_3d_points_up_to_mirror():
    s = synthetic()
    f = DI.hflip(s)
    w = s.hw[1]
    for (v, u) in [(3, 4), (20, 50)]:
        if s.valid[v, u]:
            p, q = backproject(s, v, u), backproject(f, v, w - 1 - u)
            np.testing.assert_allclose([-p[0], p[1], p[2]], q, rtol=1e-9, atol=1e-12)


def test_resize_and_zoom_keep_depth_and_scale_focal():
    s = synthetic(64, 96)
    r = DI.resize(s, 32, 48)
    assert r.K[0, 0] == pytest.approx(s.K[0, 0] / 2) and r.K[1, 1] == pytest.approx(s.K[1, 1] / 2)
    # nearest sampling: every resized valid depth value exists in the source (no interpolation across pixels)
    assert np.isin(r.depth[r.valid], s.depth[s.valid]).all()
    z = DI.zoom(s, 2.0)
    assert z.hw == s.hw
    assert z.K[0, 0] == pytest.approx(s.K[0, 0] * 2, rel=1e-6)
    assert np.isin(z.depth[z.valid], s.depth[s.valid]).all()     # zoom never rescales depth values
    assert not DI.validate(z)


def test_validate_catches_contract_violations():
    s = synthetic()
    assert DI.validate(s) == []
    bad = DI.DepthSample(**{**s.__dict__, 'depth': np.where(s.valid, s.depth, 5.0).astype(np.float32)})
    assert any('invalid pixels' in p for p in DI.validate(bad))
    bad2 = DI.DepthSample(**{**s.__dict__, 'scene': ''})
    assert any('scene' in p for p in DI.validate(bad2))
    bad3 = DI.DepthSample(**{**s.__dict__, 'gt_max_range_m': 2.0})
    assert any('max range' in p for p in DI.validate(bad3))


def test_group_kfold_never_splits_a_group_and_is_balanced():
    groups = [f'g{i // 3}' for i in range(60)]
    strata = ['a' if i < 30 else 'b' for i in range(60)]
    folds = DI.group_kfold(groups, 5, 'salt', strata)
    for g in set(groups):
        assert len({f for f, gg in zip(folds, groups) if gg == g}) == 1
    for st in 'ab':
        counts = np.bincount([f for f, s in zip(folds, strata) if s == st], minlength=5)
        assert counts.max() - counts.min() <= 3
    assert folds == DI.group_kfold(groups, 5, 'salt', strata)       # deterministic


@pytest.mark.skipif(not DI.V5_COHORT.exists(), reason='local cohort not present')
def test_v5_cohort_samples_satisfy_contract():
    c = DI.V5Cohort()
    idx = c.index()
    assert len(idx) == 191                                     # 9 ETH3D images in V6-locked scenes are excluded
    assert not any(s in ('delivery_area', 'pipes', 'terrace') for _, _, s in idx)
    assert len(DI.V5Cohort(exclude_locked=False).index()) == 200
    for domain in ('nyu', 'kitti', 'eth3d', 'diode_indoor', 'diode_outdoor'):
        d, i, _ = next(x for x in idx if x[0] == domain)
        s = c.load(d, i)
        assert DI.validate(s) == [], (domain, DI.validate(s))
        f = DI.resize_short_side(s, 384)
        assert min(f.hw) == 384 and DI.validate(f) == []
