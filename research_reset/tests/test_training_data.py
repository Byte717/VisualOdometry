"""Upstream MoGe data path on synthetic fixtures written through the research_reset interface (no real datasets)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.data import interface as DI  # noqa: E402
from research_reset.training import moge_format as MF  # noqa: E402
from research_reset.training.data import UpstreamBatches  # noqa: E402

N = np.array([0.2, -0.4, 1.0]); N = N / np.linalg.norm(N)
C_PLANE = 3.0                                     # plane {p : n.p = 3 m}


def plane_sample(i, h=120, w=160, f=140.0, depth_type='planar', sky_rows=0, dataset='synth_plane'):
    K = DI.K_from_vector([f, f * 1.02, w / 2 - 0.5 + 3, h / 2 - 0.5 - 2])
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    z = C_PLANE / (rays @ N)
    valid = np.ones((h, w), bool); valid[:sky_rows] = False
    depth = z if depth_type == 'planar' else z * np.linalg.norm(rays, axis=-1)
    rng = np.random.default_rng(i)
    rgb = (rng.random((h, w, 3)) * 255).astype(np.uint8)
    return DI.DepthSample(rgb=rgb, depth=np.where(valid, depth, 0).astype(np.float32), valid=valid, K=K, depth_type=depth_type,
                          dataset=dataset, scene=f'{dataset}/s{i % 3}', sample_id=f'{dataset}_{i}', split='fixture', exposure='synthetic',
                          gt_source='synthetic'), (np.arange(h)[:, None] < sky_rows) & np.ones((1, w), bool)


@pytest.fixture(scope='module')
def fixture_root(tmp_path_factory):
    root = tmp_path_factory.mktemp('moge_fmt')
    for name, dtype in (('metric_planar', 'planar'), ('metric_range', 'range'), ('relative', 'planar')):
        rels = []
        for i in range(6):
            s, sky = plane_sample(i, depth_type=dtype, sky_rows=10, dataset=name)
            rels.append(f'inst{i}')
            MF.write_instance(root / name, f'inst{i}', s, sky=sky)
        MF.write_index(root / name, rels)
    return root


def data_config(root, datasets, fov_rel=(0.5, 1.0)):
    return {'aspect_ratio_range': [0.75, 1.33], 'area_range': [9000, 12000], 'clamp_max_depth': 1000.0, 'center_augmentation': 0.5,
            'fov_range_absolute': [1, 179], 'fov_range_relative': list(fov_rel), 'image_augmentation': [],
            'datasets': [{'name': n, 'path': str(root / n), 'label_type': 'A', 'weight': 1.0, **({'depth_unit': 1} if metric else {})}
                         for n, metric in datasets]}


def points_from_batch(depth, Kn):
    h, w = depth.shape
    u, v = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
    rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(Kn).T
    return rays * depth[..., None]


def test_upstream_warp_preserves_plane_distance_for_planar_and_range_inputs(fixture_root):
    src = UpstreamBatches(data_config(fixture_root, [('metric_planar', True), ('metric_range', True)]), batch_size=2, seed=0)
    for _ in range(4):
        b = src.get()
        assert b['image'].shape[1] == 3 and b['depth'].shape == b['image'].shape[:1] + b['image'].shape[2:]
        for i in range(2):
            d = b['depth'][i].numpy(); Kn = b['intrinsics'][i].numpy(); fin = b['depth_mask_fin'][i].numpy() & np.isfinite(d)
            P = points_from_batch(d, Kn)[fin]
            ctr = P.mean(0); _, _, vt = np.linalg.svd(P - ctr, full_matrices=False); n = vt[-1]
            n = n if n @ ctr > 0 else -n
            assert abs(float(n @ ctr) - C_PLANE) < 0.03 * C_PLANE            # camera-to-plane distance preserved
            assert np.abs((P - ctr) @ n).mean() < 0.01 * C_PLANE              # still a plane (no range/planar confusion)
            gn = b['normal'][i].numpy()[fin]; gn = gn[np.isfinite(gn).all(-1)]
            assert abs(abs(float(np.median(gn @ n)))) > 0.99                  # upstream GT normals agree with the geometry


def test_sky_and_metric_flags_follow_upstream_semantics(fixture_root):
    src = UpstreamBatches(data_config(fixture_root, [('metric_planar', True), ('relative', False)], fov_rel=(1.0, 1.0)), batch_size=1, seed=3)
    seen = {}
    for _ in range(12):
        b = src.get()
        seen[b['info'][0]['dataset'] if 'info' in b and isinstance(b['info'][0], dict) else str(b.get('dataset', ['?'])[0])] = bool(b['is_metric'][0])
        assert b['depth_mask_inf'].any()                                       # sky rows -> infinite-depth mask
    assert True in seen.values() and False in seen.values()


def test_resume_reproduces_the_same_batches(fixture_root):
    cfg = data_config(fixture_root, [('metric_planar', True), ('metric_range', True), ('relative', False)])
    a = UpstreamBatches(cfg, 2, seed=7)
    first = [a.get() for _ in range(2)]
    state = a.state_dict()
    rest_a = [a.get() for _ in range(2)]
    b = UpstreamBatches(cfg, 2, seed=123)
    b.load_state_dict(state)
    rest_b = [b.get() for _ in range(2)]
    for x, y in zip(rest_a, rest_b):
        assert torch.equal(x['image'], y['image']) and torch.allclose(x['depth'].nan_to_num(-1), y['depth'].nan_to_num(-1))


def test_split_indices_keep_scenes_together_and_exclude_locked(tmp_path):
    rels = [f'sc{i % 7}/frame{i}' for i in range(70)]
    counts = MF.write_split_indices(tmp_path, rels, lambda r: r.split('/')[0], 'salt', 'ds', excluded_scenes=['sc3'])
    assert counts['excluded'] == 10 and sum(counts.values()) == 70
    for name in ('train', 'dev', 'held'):
        lines = [l for l in (tmp_path / f'.index.{name}.txt').read_text().splitlines() if l]
        for other in ('train', 'dev', 'held'):
            if other != name:
                olines = (tmp_path / f'.index.{other}.txt').read_text().splitlines()
                assert not {l.split('/')[0] for l in lines} & {l.split('/')[0] for l in olines if l}
