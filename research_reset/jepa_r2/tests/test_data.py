"""Data conventions on synthetic photos; no download needed."""
import json

import cv2
import numpy as np
import pytest
import torch

from research_reset.jepa_r2 import config, data
from research_reset.jepa_r2.geometry import reproject

K_RAW = np.array([[212.0, 0, 127.3], [0, 213.0, 95.1], [0, 0, 1]])


def pose(rx, t):
    return np.hstack([cv2.Rodrigues(np.float64(rx))[0], np.float64(t)[:, None]])


def blob_at(img):
    """Centre of mass in continuous pixels."""
    v, u = np.mgrid[:img.shape[0], :img.shape[1]] + 0.5
    return np.array([(u * img).sum(), (v * img).sum()]) / img.sum()


def draw(uv, h=192, w=256):
    v, u = np.mgrid[:h, :w] + 0.5
    return np.exp(-((u - uv[0]) ** 2 + (v - uv[1]) ** 2) / 8).astype(np.float32)


def project(K, E, X):
    p = K @ (E[:, :3] @ X + E[:, 3])
    return p[:2] / p[2]


@pytest.mark.parametrize('sky', ['Up', 'Left', 'Down', 'Right'])
def test_photo_K_and_pose_rotate_together(sky):
    E, X = pose([0.1, -0.2, 0.05], [0.1, 0.05, 0.2]), np.array([0.15, -0.1, 2.0])
    img = draw(project(K_RAW, E, X))
    im, _, K, E2 = data.upright(np.repeat(img[..., None], 3, 2), np.ones_like(img), K_RAW, E, sky)
    im, K = data.fit(im, K, cv2.INTER_LINEAR)
    assert im.shape == (config.H, config.W, 3)
    assert np.allclose(blob_at(im[..., 0]), project(K, E2, X), atol=0.05)
    assert np.isclose(np.linalg.det(E2[:, :3]), 1)


@pytest.mark.parametrize('sky', ['Up', 'Left', 'Down', 'Right'])
def test_sky_is_up_after_rotation(sky):
    img = np.zeros((192, 256), np.float32)
    {'Up': img[:40], 'Down': img[-40:], 'Left': img[:, :40], 'Right': img[:, -40:]}[sky][:] = 1
    im = data.upright(np.repeat(img[..., None], 3, 2), img, K_RAW, None, sky)[0]
    assert im[:40].min() == 1 and im[40:].max() == 0


@pytest.mark.parametrize('sky', ['Up', 'Left', 'Down', 'Right'])
def test_relative_pose_matches_reproject(sky):
    E1, E2, X = pose([0.1, 0.0, 0.0], [0, 0, 0.3]), pose([0.0, 0.15, 0.1], [0.2, 0.1, 0.1]), np.array([0.1, 0.05, 2.5])
    dummy = np.ones((192, 256, 3), np.float32)
    _, _, K, A = data.upright(dummy, dummy[..., 0], K_RAW, E1, sky)
    _, _, _, B = data.upright(dummy, dummy[..., 0], K_RAW, E2, sky)
    _, K = data.fit(np.ones((256, 192, 3) if sky in ('Left', 'Right') else (192, 256, 3)), K)
    R, t = data.relative_pose(A, B)
    x1 = A[:, :3] @ X + A[:, 3]
    assert np.allclose(R @ x1 + t, B[:, :3] @ X + B[:, 3])
    # plane of depth x1_z: the pixel nearest to the point must land next to the point's projection in photo 2
    f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)[None]
    grid, valid, _ = reproject(torch.full((1, config.H, config.W), float(x1[2])), f(K), f(K), f(R), f(t))
    u, v = project(K, A, X)
    g = grid[0, int(v), int(u)].numpy()
    assert valid[0, int(v), int(u)]
    assert np.allclose([(g[0] + 1) * config.W / 2, (g[1] + 1) * config.H / 2], project(K, B, X), atol=1.2)


@pytest.mark.parametrize('z,ax,ay,flip', [(1.25, 0.2, 0.9, False), (0.8, 0.7, 0.1, True), (1.0, 0.5, 0.5, True)])
def test_augmentation_keeps_K_true(z, ax, ay, flip):
    K, X = np.array([[230.0, 0, 141], [0, 231, 104], [0, 0, 1]]), np.array([0.1, -0.08, 2.0])
    uv = project(K, np.eye(3, 4), X)
    img = draw(uv, config.H, config.W)
    im, d, K2 = data.zoom_flip(np.repeat(img[..., None], 3, 2) - data.MEAN * 0, np.full_like(img, 2.0), K, z, ax, ay, flip)
    X2 = X * [-1, 1, 1] if flip else X
    im = im[..., 0] * (d > 0)                                              # the border is filled with the mean colour
    want = project(K2, np.eye(3, 4), X2)
    v, u = np.unravel_index(im.argmax(), im.shape)
    assert np.allclose([u + 0.5, v + 0.5], want, atol=0.8)
    assert set(np.unique(d)) <= {0.0, 2.0} and ((d == 0).any() == (z < 1))


def test_log_depth_matches_moge(tmp_path):
    from research_reset.training import compat
    compat.install()
    from moge.utils.io import read_depth, write_depth
    d = np.random.default_rng(0).uniform(0.5, 9, (20, 30)).astype(np.float32)
    d[0, 0], d[1, 1] = np.nan, np.inf
    write_depth(tmp_path / 'd.png', d)
    ours, theirs = data.decode_log_depth((tmp_path / 'd.png').read_bytes()), read_depth(tmp_path / 'd.png')
    assert np.isnan(ours[0, 0]) and np.isinf(ours[1, 1])
    m = np.isfinite(d)
    assert np.allclose(ours[m], theirs[m], rtol=1e-5) and np.allclose(ours[m], d[m], rtol=1e-3)


def test_visit_rule():
    from research_reset.prep.common import v6_locked
    from research_reset.vodepth.cohort import bucket_of
    seen = 0
    for v in range(400000, 401000):
        if data.allowed_visit(str(v), '12345678'):
            seen += 1
            assert 80 <= bucket_of('ARKitScenes', str(v)) <= 89 and not v6_locked('ARKitScenes', str(v), '12345678')
    assert seen > 0 and not data.allowed_visit('NA', '40753679')


@pytest.fixture
def fake(tmp_path, monkeypatch):
    rng, rows = np.random.default_rng(0), []
    for visit in range(3):
        (tmp_path / f'frames/{visit}').mkdir(parents=True)
        for i in range(12):
            fid = f'{visit}/{i}'
            cv2.imwrite(str(tmp_path / f'frames/{fid}_rgb.png'), rng.integers(0, 255, (config.H, config.W, 3), np.uint8))
            cv2.imwrite(str(tmp_path / f'frames/{fid}_d.png'), rng.integers(0, 5000, (config.H, config.W)).astype(np.uint16))
            rows.append({'id': fid, 'split': 'train' if visit < 2 else 'dev', 'group': str(visit), 'video': str(visit), 'sky': 'Up', 'scarce': visit == 0,
                         'gt': 'lidar', 'K': [[230, 0, 140], [0, 230, 105], [0, 0, 1]], 'E': pose([0, 0.03 * i, 0], [0.07 * i, 0, 0]).tolist()})
    monkeypatch.setattr(config, 'DATA', tmp_path)
    monkeypatch.setattr(data, 'FRAMES', tmp_path / 'frames.jsonl')
    monkeypatch.setattr(data, 'MANIFEST', tmp_path / 'manifest.json')
    data.freeze(rows)
    return rows


def test_samplers(fake):
    a, b = data.LabelledSampler('train', 8, 3), data.LabelledSampler('train', 8, 3)
    a.batch(0)                                                            # history must not matter
    x, y = a.batch(5), b.batch(5)
    assert all(torch.equal(x[k], y[k]) for k in x) and not torch.equal(x['image'], a.batch(6)['image'])
    assert x['image'].shape == (8, 3, config.H, config.W) and x['depth'].dtype == torch.float32 and x['valid'].dtype == torch.bool
    assert ((x['depth'] > 0) == x['valid']).all() and x['depth'][x['valid']].min() >= config.MIN_DEPTH
    assert {r['group'] for r in data.LabelledSampler('train_scarce', 8, 3).rows} == {'0'}

    p = data.PairSampler(4, 3)
    assert all(p.rows[i]['video'] == p.rows[j]['video'] and i != j for i, j in p.pairs)
    q = p.batch(2)
    assert all(torch.equal(q[k], data.PairSampler(4, 3).batch(2)[k]) for k in q)
    assert set(q) == {'image1', 'image2', 'clean1', 'clean2', 'K1', 'K2', 'R', 't'}
    chosen, rng = p.choose(2)                                             # clean: the same photos, unjittered; the jittered draw is as before
    seeds = rng.integers(2 ** 62, size=8)
    for n, i in enumerate(i for pair in chosen for i in pair):
        k, im = n % 2 + 1, data.read_rgb(p.rows[i])
        assert torch.equal(q[f'clean{k}'][n // 2], data.normalise(im))
        assert torch.equal(q[f'image{k}'][n // 2], data.normalise(data.jitter(im, np.random.default_rng(seeds[n]))))
    d = q['t'].norm(dim=1)
    assert (d >= 0.0999).all() and (d <= 1.0001).all() and torch.allclose(q['R'] @ q['R'].transpose(1, 2), torch.eye(3).expand(4, 3, 3), atol=1e-5)

    e = list(data.eval_batches('dev', 5))
    assert [len(x['id']) for x in e] == [5, 5, 2] and set(e[0]) == {'image', 'depth', 'valid', 'K', 'id', 'group'}


def test_bursts_give_pairs():
    E = np.stack([pose([0, 0.002 * i, 0], [0.03 * i, 0, 0]) for i in range(600)])
    pick = data.pick_bursts(E, 60)
    assert len(pick) == 60 == len(set(pick)) and pick == data.pick_bursts(E, 60)
    rows = [{'video': 'v', 'E': E[i].tolist()} for i in pick]
    assert len(data.pose_pairs(rows)) > 200


def test_still_camera_still_fills_the_quota():
    E = np.repeat(pose([0, 0, 0], [0, 0, 0])[None], 60, 0)
    assert data.pick_bursts(E, 60) == list(range(60)) and len(set(data.pick_bursts(E, 31))) == 31
    with pytest.raises(data.Unusable):
        data.pick_bursts(E, 61)


def test_frozen_set_rejects_changes(fake):
    first = data.manifest_digest()
    assert len(data.rows_of('dev')) == 12
    data.freeze([r for r in fake if r['id'] != '2/0'])                    # another freeze: new digest, no stale rows
    assert data.manifest_digest() != first and len(data.rows_of('dev')) == 11
    data.FRAMES.write_text(data.FRAMES.read_text().replace('"dev"', '"nyu"'))
    with pytest.raises(data.DataError):
        data.rows_of('dev')


@pytest.mark.parametrize('change', [{'scarce': True}, {'group': '0'}, {'video': '1'}, {'split': 'test'}, {'id': '0/0'}])
def test_validate_refuses_unsound_sets(fake, change):
    rows = [dict(r) for r in fake]
    rows[-1].update(change)
    with pytest.raises(data.DataError):
        data.validate(rows)


def test_cache_is_bound_to_the_job(fake, tmp_path):
    rows, done = [r for r in fake if r['video'] == '2'], tmp_path / 'done.json'
    done.write_text(json.dumps({'key': {'split': 'dev', 'n': 12}, 'rows': rows}))
    assert data.cached(done, {'split': 'dev', 'n': 12}) == rows
    assert data.cached(done, {'split': 'train', 'n': 12}) is None
    (tmp_path / 'frames/2/3_d.png').unlink()
    assert data.cached(done, {'split': 'dev', 'n': 12}) is None
    done.write_text(json.dumps(rows))                                     # format before the key existed
    assert data.cached(done, {'split': 'dev', 'n': 12}) is None


def test_visit_quota_is_backfilled_only_for_unusable_videos(monkeypatch):
    jobs = [{'split': 'train', 'visit': 'v', 'video': x, 'n': 10} for x in 'abcd']

    def fetch(store, job):
        if job['video'] == 'b':
            raise error
        return [{'id': f"{job['video']}/{i}"} for i in range(job['n'])]
    monkeypatch.setattr(data, 'fetch_video', fetch)
    error = data.Unusable('gone')
    rows, rejected = data.fetch_visit(None, jobs)
    assert len(rows) == 10 and {r['id'][0] for r in rows} == set('acd') and rejected == ['gone']
    error = OSError('timed out')
    with pytest.raises(OSError):
        data.fetch_visit(None, jobs)


def test_gate_fails_on_thin_support():
    assert data.compare([])['passed'] is False
    assert data.compare([{'ours': 0.1, 'x': 0.2, 'pixels': 5000}] * 60)['passed'] is True
