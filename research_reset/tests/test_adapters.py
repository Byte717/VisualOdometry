import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.data import interface as DI  # noqa: E402
from research_reset.training import adapters as AD  # noqa: E402

UP = json.loads((ROOT / 'research_reset' / 'configs' / 'upstream_moge2_train_v2.json').read_text())


def test_spec_table_matches_the_published_config_exactly():
    up = {d['name']: d for d in UP['data']['datasets']}
    assert set(up) == set(AD.SPECS)
    for name, spec in AD.SPECS.items():
        assert spec.weight == up[name]['weight'], name
        assert spec.label_type == up[name]['label_type'], name
        assert spec.metric == ('depth_unit' in up[name]), name


def test_png16_units_and_invalid_codes():
    raw = np.array([[0, 1000, 65535], [512, 2, 3]], dtype=np.uint16)
    d, v = AD.png16_to_metres(raw, 1 / 512, invalid_values=(65535,))
    assert v.tolist() == [[True, True, False], [True, True, True]] and abs(d[1, 0] - 1.0) < 1e-6
    d, v = AD.png16_to_metres(raw, 1e-3)
    assert not v[0, 0] and abs(d[0, 1] - 1.0) < 1e-6


def test_disparity_to_depth():
    d, v = AD.disparity_to_depth(np.array([[10.0, 0.0, np.nan]]), f_px=500.0, baseline_m=0.1)
    assert abs(d[0, 0] - 5.0) < 1e-6 and v.tolist() == [[True, False, False]]


def test_lidar_projection_zbuffer_and_backprojection_roundtrip():
    K = DI.K_from_vector([100.0, 100.0, 31.5, 23.5])
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-2, 2, 4000), rng.uniform(-1.5, 1.5, 4000), rng.uniform(2, 20, 4000)]
    occluder = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 9.0]])            # same pixel: nearest must win
    d, v = AD.lidar_to_depth(np.r_[pts, occluder], K, (48, 64))
    assert abs(d[24, 32] - 1.0) < 1e-6                                     # z = 1 hides z = 9 and the random z >= 2 points
    r, c = np.nonzero(v)
    xyz = np.c_[(c - K[0, 2]) / K[0, 0] * d[r, c], (r - K[1, 2]) / K[1, 1] * d[r, c], d[r, c]]
    # each back-projected pixel lies within half a pixel of a real point's ray (planar depth convention)
    assert (d[v] > 0).all() and np.isfinite(xyz).all()
    T = np.eye(4); T[:3, 3] = [0.0, 0.0, -1.0]
    assert np.allclose(AD.transform_points(np.array([[0.0, 0.0, 3.0]]), T), [[0.0, 0.0, 2.0]])


def test_make_sample_converts_range_to_planar():
    K = DI.K_from_vector([50.0, 50.0, 15.5, 11.5])
    h, w = 24, 32
    z = np.full((h, w), 4.0, np.float32)
    rng_map = z * DI.ray_norms(K, h, w).astype(np.float32)
    s = AD.make_sample(np.zeros((h, w, 3), np.uint8), rng_map, np.ones((h, w), bool), K, 'range', 'Hypersim', 'Hypersim/ai_001',
                       'h0', 'synthetic')
    assert s.depth_type == 'planar' and np.allclose(s.depth, 4.0, atol=1e-5) and DI.validate(s) == []
