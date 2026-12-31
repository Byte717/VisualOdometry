"""Tests of the models added to models.py on 2026-12-28 (EXTRA_MODELS.md), with made-up networks and weights files: no real weights, no GPU."""
import hashlib
import math
import os
import sys
import types

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import depth_guard  # noqa: E402
import models  # noqa: E402

NEW = ('unik3d_s', 'unik3d_b', 'unidepth_v2_s', 'unidepth_v2_b', 'da3metric_l')


def test_tables():
    assert set(NEW) <= set(models.NAMES) and set(models.PINNED) == set(NEW) | {'moge3'}
    for n, (rev, file, sha) in models.PINNED.items():
        assert n in models.REPOS and len(rev) == 40 and len(sha) == 64 and '*' not in file


def fake_hub(tmp_path, monkeypatch, name, content=b'weights'):
    repo = models.REPOS[name][0]; rev, file, _ = models.PINNED[name]; d = tmp_path/f"models--{repo.replace('/', '--')}"/'snapshots'/rev; d.mkdir(parents=True)
    (d/file).write_bytes(content); monkeypatch.setattr(models, 'HUB', str(tmp_path)); return str(d/file)


def test_pinned_file_and_its_sha(tmp_path, monkeypatch):
    monkeypatch.setattr(models, 'HUB', str(tmp_path))
    with pytest.raises(FileNotFoundError, match='unik3d_b'):
        models.weights('unik3d_b')
    with pytest.raises(FileNotFoundError, match='unik3d_b'):
        models.build('unik3d_b', 'cpu')
    p = fake_hub(tmp_path, monkeypatch, 'unik3d_b')
    assert models.weights('unik3d_b') == [p]
    with pytest.raises(RuntimeError, match='another sha256'):
        models.pinned('unik3d_b')
    rev, file, _ = models.PINNED['unik3d_b']
    monkeypatch.setitem(models.PINNED, 'unik3d_b', (rev, file, hashlib.sha256(b'weights').hexdigest()))
    assert models.pinned('unik3d_b') == p


def test_moge3_wants_cuda():
    with pytest.raises(RuntimeError, match='CUDA'):
        models.build('moge3', 'cpu')


def test_same_keys():
    net = torch.nn.Linear(2, 3)
    assert models.same_keys(net, ['weight', 'bias'], 'x') is net
    with pytest.raises(RuntimeError, match='1 network tensors not in the file'):
        models.same_keys(net, ['weight'], 'x')
    with pytest.raises(RuntimeError, match='1 file tensors unused'):
        models.same_keys(net, ['weight', 'bias', 'extra'], 'x')


def test_unidepth_sizes_are_repaired_unik3d_sizes_not():
    BOUNDS = (.5, 2.5)
    def get_paddings(shape, rng):
        return ((0, 1, 0, 0), (shape[0], shape[1]-1))
    build = models.build
    try:
        for n, repaired in (('unik3d_s', False), ('unik3d_b', False), ('unidepth_v2_s', True), ('unidepth_v2_b', True)):
            u = types.ModuleType('fake_uni'); u.get_paddings = get_paddings; sys.modules['fake_uni'] = u
            models.build = lambda name, dev: types.SimpleNamespace(m=type('Net', (), dict(__module__='fake_uni'))())
            m = models.load(n); assert m.name == n
            assert (u.get_paddings is not get_paddings) == repaired
            if repaired:
                assert u.get_paddings((765, 1024), BOUNDS) == ((0, 0, 0, 0), (765, 1024))
    finally:
        models.build = build; sys.modules.pop('fake_uni', None)


def test_da3_input_size_follows_the_makers():
    s = models.DA3Metric.input_size
    assert s(480, 640) == ((378, 504), (378, 504))
    assert s(1080, 1920) == ((284, 504), (280, 504))          # 283.5 rounds to 284, the nearer multiple of 14 is 280
    assert s(100, 100) == ((504, 504), (504, 504))
    assert s(504, 300) == ((504, 300), (504, 294))
    for h, w in ((375, 1242), (1365, 2048), (2048, 1365), (61, 900)):
        (h1, w1), (h2, w2) = s(h, w); assert max(h1, w1) == 504 and h2 % 14 == 0 and w2 % 14 == 0 and abs(h2-h1) <= 7 and abs(w2-w1) <= 7


def da3(out_hw=None, sky=None):
    seen = []
    def net(x, *a):
        seen.append(tuple(x.shape)); h, w = out_hw or x.shape[-2:]
        o = dict(depth=torch.full((1, 1, h, w), 3.))
        if sky is not None:
            s = torch.zeros(1, 1, h, w); s[..., :h//4, :] = sky; o['sky'] = s
        return o
    m = models.DA3Metric.__new__(models.DA3Metric); m.m, m.dev, m.name = net, 'cpu', 'da3metric_l'; return m, seen


def test_da3_metres_from_the_focal_of_the_network_input():
    m, seen = da3(sky=.9); rgb = np.full((480, 640, 3), 128, np.uint8); K = np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1]])
    o = m.predict(rgb, K, where='p', return_mask=True)
    assert seen == [(1, 1, 3, 378, 504)]
    f = .5*(500*504/640+500*378/480); assert np.allclose(o['depth'], 3*f/300) and o['depth'].shape == (480, 640) and o['depth'].dtype == np.float32
    assert math.isclose(o['fov_x'], models.fov_from_K(K, 640))
    assert o['mask'].shape == (480, 640) and not o['mask'][:100].any() and o['mask'][130:].all()
    K2 = K.copy(); K2[0, 0] = 1000.
    assert np.allclose(m.predict(rgb, K2)['depth'], 3*.5*(1000*504/640+500*378/480)/300)                  # fx and fy both count, half each
    assert 'mask' not in m.predict(rgb, K) and da3()[0].predict(rgb, K, return_mask=True)['mask'] is None


def test_da3_needs_the_camera_and_its_own_size():
    m, _ = da3(); rgb = np.zeros((480, 640, 3), np.uint8)
    with pytest.raises(ValueError, match='needs the camera'):
        m.predict(rgb, None)
    with pytest.raises(depth_guard.BadDepth):
        da3(out_hw=(377, 504))[0].predict(rgb, np.eye(3)*500)
