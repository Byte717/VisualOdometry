"""CPU tests of the X38 student trainer (targets.py, augment.py, train_student.py). No weights, no data: synthetic shards and a tiny
random MoGe-2 (or a pinhole stub with MoGe-2's output contract). Review R1 findings F1-F9 each have a test here (named in the docstring).

  OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q research_autonomy/code/nextgen/test_train.py
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import augment  # noqa: E402
import targets  # noqa: E402
import train_student as T  # noqa: E402

T.add_third_party()
FAST = ['probe.n=0', 'checkpoint_every=0']
pytestmark = pytest.mark.filterwarnings('ignore:In CPU autocast')


def _labels():
    nan = 0.0
    return {'A_U': {'logd': np.array([[0.0, 1.0]]), 'valid': np.array([[1, 1]], bool), 'fov_x': 60.0, 'own_mask': 1},
            'B_U': {'logd': np.array([[0.2, 1.4]]), 'valid': np.array([[1, 1]], bool), 'fov_x': 50.0, 'own_mask': 1},
            'C_U': {'logd': np.array([[-0.1, nan]]), 'valid': np.array([[1, 0]], bool), 'fov_x': 70.0, 'own_mask': 1}}


# ------------------------------------------------------------------------------------------------ targets
def test_worked_example_consensus():
    r = targets.build_target(_labels(), 'consensus', ['A', 'B', 'C'], k=2, min_common=1)
    assert r['teacher_log_scales'] == pytest.approx({'A': 0.0, 'B': 0.2, 'C': -0.1})
    assert r['log_scale'] == pytest.approx(0.1 / 3)
    assert r['logd'][0] == pytest.approx([0.1 / 3, 1.1 + 0.1 / 3], abs=1e-6)
    assert r['valid'].tolist() == [[True, True]] and r['neg'].tolist() == [[False, False]]
    assert r['fov_x'] == pytest.approx(59.658614, abs=1e-5) and r['focal_src'] == 'teachers_U'
    r3 = targets.build_target(_labels(), 'consensus', ['A', 'B', 'C'], k=3, min_common=1)
    assert r3['valid'].tolist() == [[True, False]]


def test_worked_example_factorised_single_random_exif():
    lab = _labels()
    picks = set()
    for epoch in range(12):
        r = targets.build_target(lab, 'factorised', ['A', 'B', 'C'], k=2, min_common=1, epoch=epoch, key='k1', seed=5)
        again = targets.build_target(lab, 'factorised', ['A', 'B', 'C'], k=2, min_common=1, epoch=epoch, key='k1', seed=5)
        assert r['picked'] == again['picked']                       # seeded by (seed, epoch, key)
        picks.add(r['picked'])
        if r['picked'] == 'B_U':
            assert r['logd'][0] == pytest.approx([0.1 / 3, 1.2 + 0.1 / 3], abs=1e-6)
            assert r['valid'].tolist() == [[True, True]]
        assert r['fov_x'] == pytest.approx(59.658614, abs=1e-5)       # factorised: consensus focal
    assert len(picks) >= 2
    s = targets.build_target(lab, 'single:C', ['A', 'B', 'C'])
    assert s['logd'][0, 0] == pytest.approx(-0.1) and s['valid'].tolist() == [[True, False]] and s['neg'].tolist() == [[False, True]]
    assert s['fov_x'] == pytest.approx(70.0) and s['focal_src'] == 'teacher:C_U'
    rr = targets.build_target(lab, 'random', ['A', 'B', 'C'], epoch=3, key='k9')
    t = rr['picked'][0]
    assert rr['logd'][0, 0] == pytest.approx(lab[f'{t}_U']['logd'][0, 0]) and rr['fov_x'] == pytest.approx(lab[f'{t}_U']['fov_x'])
    e = targets.build_target(lab, 'consensus', ['A', 'B', 'C'], min_common=1, fov_x_exif=65.0, use_exif=True)
    assert e['fov_x'] == pytest.approx(65.0) and e['focal_src'] == 'exif'
    assert targets.build_target(lab, 'consensus', ['A', 'B', 'C'], min_common=1, fov_x_exif=65.0, use_exif=False)['focal_src'] == 'teachers_U'


def test_privileged_depth_keeps_the_u_focal():
    """R1 F7: on an EXIF photo, privileged=True and use_exif=False with focal_from='U' give the K depth but the U-label focal mean,
    not the EXIF value that the K labels carry; focal_from='selected' would carry it in."""
    lab = _labels()
    for t in 'ABC':
        lab[f'{t}_K'] = {'logd': lab[f'{t}_U']['logd'] + 0.5, 'valid': lab[f'{t}_U']['valid'], 'fov_x': 65.0, 'own_mask': 1}   # EXIF FOV 65
    u_mean = targets.fov_from_log_tan_half(np.mean([targets.log_tan_half(f) for f in (60.0, 50.0, 70.0)]))
    p = targets.build_target(lab, 'consensus', ['A', 'B', 'C'], privileged=True, min_common=1, fov_x_exif=65.0, use_exif=False, focal_from='U')
    assert p['teachers_used'] == ['A_K', 'B_K', 'C_K'] and p['logd'][0, 0] == pytest.approx(0.1 / 3 + 0.5, abs=1e-6)
    assert p['fov_x'] == pytest.approx(u_mean, abs=1e-6) and p['fov_x'] != pytest.approx(65.0, abs=0.1) and p['focal_src'] == 'teachers_U'
    sel = targets.build_target(lab, 'consensus', ['A', 'B', 'C'], privileged=True, min_common=1, focal_from='selected')
    assert sel['fov_x'] == pytest.approx(65.0) and sel['focal_src'] == 'teachers_K'
    both = targets.build_target(lab, 'consensus', ['A', 'B', 'C'], privileged=True, min_common=1, fov_x_exif=65.0, use_exif=True)
    assert both['fov_x'] == pytest.approx(65.0) and both['focal_src'] == 'exif'
    s = targets.build_target(lab, 'single:A', [], privileged=True)
    assert s['teachers_used'] == ['A_K'] and s['logd'][0, 0] == pytest.approx(0.5) and s['fov_x'] == pytest.approx(60.0)
    u = targets.build_target(lab, 'single:A', [], privileged=False)
    assert u['teachers_used'] == ['A_U'] and u['logd'][0, 0] == pytest.approx(0.0)
    mixed = {k: v for k, v in lab.items() if k not in ('B_K', 'C_K')}
    assert targets.build_target(mixed, 'consensus', ['A', 'B', 'C'], privileged=True, min_common=1)['teachers_used'] == ['A_K', 'B_U', 'C_U']


def test_sky_needs_a_teacher_with_its_own_mask():
    """R1 F4: three masked teachers reject the top rows, two teachers without masks call them valid at 300 m: in every mode the top rows
    are not valid and are negatives; teachers without masks alone validate nothing."""
    H, W = 6, 5
    sky = np.zeros((H, W), bool); sky[:2] = True
    lab = {}
    for j, t in enumerate(('M1', 'M2', 'M3')):
        lab[f'{t}_U'] = {'logd': np.where(sky, 0, 1.0 + 0.1 * j), 'valid': ~sky, 'fov_x': 60.0, 'own_mask': 1}
    for t in ('U1', 'U2'):
        lab[f'{t}_U'] = {'logd': np.where(sky, math.log(300.0), 1.05), 'valid': np.ones((H, W), bool), 'fov_x': 60.0, 'own_mask': 0}
    names = ['M1', 'M2', 'M3', 'U1', 'U2']
    for mode in ('consensus', 'random', 'factorised', 'single:U1'):
        for epoch in range(6):
            kw = dict(mask_teachers=['M1', 'M2', 'M3']) if mode == 'single:U1' else {}
            r = targets.build_target(lab, mode, names, k=2, min_common=1, epoch=epoch, key='p', **kw)
            assert not r['valid'][sky].any() and r['neg'][sky].all(), (mode, epoch)
            assert r['valid'][~sky].all() and not r['neg'][~sky].any(), (mode, epoch)
    only_uni = {k: v for k, v in lab.items() if k.startswith('U')}
    assert targets.build_target(only_uni, 'consensus', ['U1', 'U2'], min_common=1) is None
    assert targets.build_target(lab, 'single:U1', names) is None            # no mask-bearing teacher in the set
    with pytest.raises(KeyError):
        targets.build_target({'A_U': {k: v for k, v in lab['M1_U'].items() if k != 'own_mask'}}, 'single:A', [])


# ------------------------------------------------------------------------------------------------ augmentation geometry
def _plane_target(W0, H0, fov, lw, lh, n=(0.15, 1.0, 0.1), d=1.5):
    """Log axial depth of the plane n . P = d seen by the photo camera (OpenCV axes, y down), at label resolution; sky invalid."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    fx = 1 / (2 * math.tan(math.radians(fov) / 2)); fy = fx * W0 / H0
    vv, uu = np.meshgrid((np.arange(lh) + .5) / lh, (np.arange(lw) + .5) / lw, indexing='ij')
    ray = np.stack([(uu - .5) / fx, (vv - .5) / fy, np.ones_like(uu)], -1)
    den = ray @ n
    z = np.where(den > 1e-3, d / np.where(den > 1e-3, den, 1), np.inf)
    valid = np.isfinite(z) & (z < 200)
    return {'logd': np.where(valid, np.log(np.where(valid, z, 1)), 0).astype(np.float32), 'valid': valid, 'neg': ~valid, 'fov_x': fov}, n, d


def _view_points(v):
    Hb, Wb = v['logd'].shape
    K = v['intrinsics']
    vv, uu = np.meshgrid((np.arange(Hb) + .5) / Hb, (np.arange(Wb) + .5) / Wb, indexing='ij')
    z = np.exp(v['logd'].astype(np.float64))
    return np.stack([(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z], -1)


@pytest.mark.parametrize('W0, H0', [(1024, 768), (1024, 576)])
def test_view_targets_are_the_rotated_photo_geometry(W0, H0):
    """R1 F3: 200 default draws (zoom, aspect, re-centring rotation; no flip, no jitter) of a ground plane at 60 deg: the plane refit to the
    target points built with the view's intrinsics has the true normal in the view camera, R n, within 0.5 deg (was p90 ~10 deg with
    sheared crops); the view FOV obeys tan(fov'/2) = tan(fov/2) w'/w."""
    fov = 60.0
    lw, lh = 512, round(512 * H0 / W0)
    tgt, n, d = _plane_target(W0, H0, fov, lw, lh)
    img = np.zeros((H0, W0, 3), np.uint8)
    errs, off, used = [], [], 0
    for s in range(200):
        a, _ = augment.view_aspect(0, s, 0, [W0 / H0], {})
        h, w = augment.view_shape(augment.step_params(0, s, {})['area'], a, {})
        hw = (h // 4, w // 4)                             # a quarter of the resolution keeps the test fast; the geometry is the same
        v = augment.apply(img, tgt, hw, np.random.default_rng(s), {'flip': 0.0, 'jitter': False})
        u0, v0, u1, v1 = v['box']
        assert math.tan(math.radians(v['fov_x']) / 2) == pytest.approx(math.tan(math.radians(fov) / 2) * (u1 - u0), rel=1e-9)
        off.append(abs((u0 + u1) / 2 - .5) + abs((v0 + v1) / 2 - .5))
        P = _view_points(v)[v['valid']]
        if len(P) < 200:
            continue
        used += 1
        c = P.mean(0)
        nn = np.linalg.svd(P - c, full_matrices=False)[2][-1]
        true = v['R'] @ n
        errs.append(math.degrees(math.acos(min(1.0, abs(float(nn @ true))))))
        assert abs(float(c @ true) - d) < 1e-3 * d                        # the plane is also at the right distance
    assert used >= 150 and max(off) > 0.1                              # most draws see ground; some views are far off-centre
    assert max(errs) < 0.5, (np.percentile(errs, [50, 90, 100]))


def test_view_image_matches_its_targets():
    """The image is warped by the same rotation as the labels: a photo whose colour encodes its own (u, v) decodes, in the view, to the
    photo point that the view ray R^T r' hits; centred crops (crop 'centred') have R = I and keep depth values unchanged."""
    W0, H0, fov = 400, 300, 70.0
    uu, vv = np.meshgrid((np.arange(W0) + .5) / W0, (np.arange(H0) + .5) / H0)
    img = np.stack([uu * 255, vv * 255, np.zeros_like(uu)], -1).round().astype(np.uint8)
    tgt, _, _ = _plane_target(W0, H0, fov, 200, 150, n=(0, 1, 0.3))
    fx = 1 / (2 * math.tan(math.radians(fov) / 2)); fy = fx * W0 / H0
    for s in range(20):
        v = augment.apply(img, tgt, (60, 80), np.random.default_rng(s), {'flip': 0.0, 'jitter': False, 'area_frac': [0.35, 0.5]})
        K = v['intrinsics']
        x = ((np.arange(80) + .5) / 80 - K[0, 2]) / K[0, 0]
        y = ((np.arange(60) + .5) / 60 - K[1, 2]) / K[1, 1]
        yy, xx = np.meshgrid(y, x, indexing='ij')
        r = np.stack([xx, yy, np.ones_like(xx)], -1) @ v['R']
        u_exp, v_exp = .5 + fx * r[..., 0] / r[..., 2], .5 + fy * r[..., 1] / r[..., 2]
        dec = v['image'][..., :2].astype(float) / 255
        assert np.abs(dec[..., 0] - u_exp).max() < 3 / 255 and np.abs(dec[..., 1] - v_exp).max() < 3 / 255, s
    lin = {'logd': (1.0 + 0.5 * np.meshgrid(np.linspace(0, 1, 200), np.ones(150))[0]).astype(np.float32), 'valid': np.ones((150, 200), bool),
           'neg': np.zeros((150, 200), bool), 'fov_x': fov}
    for s in range(10):
        v = augment.apply(img, lin, (60, 80), np.random.default_rng(s), {'flip': 0.5, 'jitter': False, 'crop': 'centred'})
        assert np.array_equal(v['R'], np.eye(3)) and v['box'][0] + v['box'][2] == pytest.approx(1.0)
        u0, _, u1, _ = v['box']
        uo = u0 + (np.arange(80) + .5) / 80 * (u1 - u0)
        uo = uo[::-1] if v['flip'] else uo
        ex = 1.0 + 0.5 * (uo * 200 - .5) / 199                         # the label's linspace in photo coordinates
        assert np.abs(v['logd'][v['valid']] - np.broadcast_to(ex, (60, 80))[v['valid']]).max() < 1e-4


MIX = (4 / 3, 3 / 4, 16 / 9, 9 / 16, 3 / 2, 1.0)


def _label_target(aspect):
    lw, lh = (512, round(512 / aspect)) if aspect >= 1 else (round(512 * aspect), 512)
    return {'logd': np.zeros((lh, lw), np.float32), 'valid': np.ones((lh, lw), bool), 'neg': np.zeros((lh, lw), bool), 'fov_x': 60.0}


def test_view_shape_aspect_and_label_stretch(monkeypatch):
    """Lead R1 (3), (7) / F9: area 150k-450k px and tokens per step; long side <= 768 (1.5 x the 512-px labels); a chunk's view aspect is
    within x/÷1.33 of every photo's aspect (clipped to 0.5-2) when its photos allow it. Through the real sampler on a uniform mix of six
    photo aspects (4:3, 3:4, 16:9, 9:16, 3:2, 1:1; 4 steps x 32 views at full size): no accepted view stretches its labels beyond 4x in
    area unless it is the fallback (centred, R = I, largest box of the aspect). Measured fallback share: printed (-s) and asserted < 10%."""
    seen = []
    for s in range(300):
        sp = augment.step_params(0, s, {})
        assert 150000 <= sp['area'] <= 450000 and 1200 <= sp['tokens'] <= 3600
        seen.append(sp['tokens'])
        for photo in MIX + (2.5, 0.3):
            a, matched = augment.view_aspect(0, s, 0, [photo], {})
            assert matched and max(photo / 1.33, 0.5) - 1e-9 <= a <= min(photo * 1.33, 2.0) + 1e-9 or (photo == 0.3 and a == pytest.approx(0.5))
            h, w = augment.view_shape(sp['area'], a, {})
            assert max(h, w) <= 768 and h * w <= 450000
    assert max(seen) - min(seen) > 1500 and augment.step_params(0, 7, {}) == augment.step_params(0, 7, {})
    a, matched = augment.view_aspect(0, 1, 0, [9 / 16, 16 / 9], {})
    assert not matched and 1 / 1.33 - 1e-9 <= a <= 1.33 + 1e-9                      # a mixed chunk: around its median aspect
    assert max(augment.view_shape(1e6, 1.5, {'max_long_side': 1200})) > 768
    photo_aspect = lambda p: MIX[int(np.random.default_rng([5, p]).integers(len(MIX)))]  # noqa: E731
    mb = T.MicroBatches(0, 4, 4, 2, 0, 4, 0, {}, 0, photo_aspect)
    n = fb = mism = 0
    for s in range(4):
        for ps, h, w, tokens, matched in mb.chunks(s):
            mism += 0 if matched else len(ps)
            for p in ps:
                pa = photo_aspect(p)
                if matched:
                    assert 1 / 1.33 - 1e-6 <= (w / h) / pa <= 1.33 + 1e-6 or not 0.5 * 1.33 <= pa <= 2 / 1.33
                v = augment.apply(np.zeros((round(64 / pa), 64, 3), np.uint8), _label_target(pa), (h, w), np.random.default_rng([s, p]), {'jitter': False})
                n += 1
                if v['fallback']:
                    fb += 1
                    assert np.array_equal(v['R'], np.eye(3)) and (v['box'][0] + v['box'][2]) / 2 == pytest.approx(.5) and max(v['box'][2] - v['box'][0], v['box'][3] - v['box'][1]) == pytest.approx(1.0)
                else:
                    assert v['label_upsample'] <= 4 * (1 + 1e-6)
    print(f'\nviews {n}: fallback {fb / n:.3f}, aspect-mismatched chunks {mism / n:.3f}')
    assert n == 128 and fb / n < 0.1 and mism / n < 0.3
    small = _label_target(4 / 3)
    monkeypatch.setattr(augment, 'sample_view', lambda *a, **k: ((0.4, 0.4, 0.6, 0.6), np.eye(3), 0.04, False, 0))     # a broken sampler
    with pytest.raises(AssertionError, match='label_upsample'):
        augment.apply(np.zeros((30, 40, 3), np.uint8), small, (600, 800), np.random.default_rng(0), {'jitter': False})


def test_microbatches_group_aspects_and_ignore_gpu_count():
    """Each step's E positions are used once; chunks hold photos of neighbouring aspect; chunks (and so views) are the same for 2 GPUs
    x 1 micro-step as for 1 GPU x 2 micro-steps at the same batch_per_gpu."""
    asp = lambda p: [0.75, 1.78, 1.33, 1.0][p % 4]  # noqa: E731
    two = [T.MicroBatches(0, 3, 1, 2, r, 2, 0, {}, 0, asp) for r in (0, 1)]
    one = T.MicroBatches(0, 3, 2, 1, 0, 2, 0, {}, 0, asp)
    for s in range(3):
        assert two[0].chunks(s) == one.chunks(s)
        assert sorted(p for ch in one.chunks(s) for p in ch[0]) == list(range(4 * s, 4 * s + 4))
    strip_i = lambda batch: [sp[:5] + sp[6:] for sp in batch]  # noqa: E731  (the micro-step index differs by construction)
    assert [strip_i(b) for pair in zip(*[list(m) for m in two]) for b in pair] == [strip_i(b) for b in one]
    ch = T.MicroBatches(0, 1, 2, 2, 0, 4, 0, {}, 0, asp).chunks(0)
    assert [sorted({asp(p) for p in c[0]}) for c in ch] == [[0.75], [1.0], [1.33], [1.78]]


def test_mixture_positions():
    m = T.Mixture([10, 7], [0.75, 0.25], seed=3, block=8)
    got = [m.locate(p) for p in range(8 * 40)]
    assert sum(1 for s, _, _ in got[:8] if s == 0) == 6
    first = [(i, e) for s, i, e in got if s == 0][:10]
    assert sorted(i for i, _ in first) == list(range(10)) and all(e == 0 for _, e in first)   # one epoch = one permutation
    assert [m.locate(p) for p in (5, 77, 301)] == [T.Mixture([10, 7], [0.75, 0.25], 3, 8).locate(p) for p in (5, 77, 301)]


# ------------------------------------------------------------------------------------------------ objective pieces
def test_focal_newton_gives_value_and_implicit_gradient():
    """Reference: an independent numpy solve of the same least squares (f eliminated in closed form, dE/dt = 0 by bracketing root
    search to machine precision), differentiated by central differences."""
    from scipy.optimize import brentq
    from moge.utils.geometry_torch import normalized_view_plane_uv
    torch.manual_seed(0)
    H = W = 64                                    # = the solver grid, so the nearest downsampling is the identity
    uv = normalized_view_plane_uv(W, H, dtype=torch.float64)
    z = torch.exp(0.3 * torch.randn(H, W, dtype=torch.float64) + 1)
    pts = torch.cat([uv * z[..., None] / 1.3 + 0.02 * torch.randn(H, W, 2, dtype=torch.float64), (z - 0.4)[..., None]], -1)[None]
    mask = torch.ones(1, H, W, dtype=torch.bool)

    def exact(p):
        xy, zz, uvn = p[0, ..., :2].reshape(-1, 2).numpy(), p[0, ..., 2].reshape(-1).numpy(), uv.reshape(-1, 2).numpy()

        def f_of(t):
            q = xy / (zz + t)[:, None]
            return (q * uvn).sum() / (q * q).sum(), q

        def dE_dt(t):
            f, q = f_of(t)
            return ((f * q - uvn) * f * (-q / (zz + t)[:, None])).sum()
        t = brentq(dE_dt, 0.2, 0.6, xtol=1e-16, rtol=1e-15, maxiter=500)
        a = W / H
        return math.log(a / math.sqrt(1 + a * a)) - math.log(f_of(t)[0])
    p = pts.clone().requires_grad_(True)
    lt, ok = T.predicted_log_tan_half_fov(p, mask)
    assert bool(ok[0]) and float(lt[0].detach()) == pytest.approx(exact(pts), abs=1e-9)
    lt.sum().backward()
    eps = 1e-4
    for (i, j, c) in [(3, 5, 0), (40, 20, 1), (10, 60, 2), (33, 33, 2)]:
        e = torch.zeros_like(pts); e[0, i, j, c] = eps
        fd = (exact(pts + e) - exact(pts - e)) / (2 * eps)
        assert float(p.grad[0, i, j, c]) == pytest.approx(fd, rel=1e-4, abs=1e-10)


def test_loss_port_matches_research_reset():
    try:
        sys.path.insert(0, str(HERE.parents[2]))
        from research_reset.training import compat
        compat.install()
        from research_reset.training.trainer import compute_loss
    except Exception as e:  # noqa: BLE001
        pytest.skip(f'research_reset not importable: {e!r}')
    model, _ = T.load_student('tiny', 0)
    batch, img = _self_batch(_stub(), 0)
    cfg = {'pseudo': T.small_loss()['pseudo']}
    out = model(img, num_tokens=30)
    torch.manual_seed(7); a, la = T.moge_loss(out, batch, cfg, 'cpu', seeds=None)
    torch.manual_seed(7); b, lb = compute_loss(out, batch, cfg, 'cpu')
    assert float(a.detach()) == float(b.detach()) and la == lb


# ------------------------------------------------------------------------------------------------ self-distillation (pinhole stub)
class _Stub(torch.nn.Module):
    """MoGe-2 output contract with an exact pinhole geometry: points = (uv z / f, z), z = exp(conv), mask = sigmoid(8 conv), normals
    = the normals of its own point map, metric scale from pooled features. The shared trunk sits at encoder.backbone.blocks[0], so
    train_student.param_groups applies (encoder LR to the trunk, head LR to the rest)."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        g = torch.Generator().manual_seed(0)
        self.encoder = torch.nn.Module()
        self.encoder.backbone = torch.nn.Module()
        self.encoder.backbone.blocks = torch.nn.ModuleList([torch.nn.Conv2d(3, 8, 3, padding=1, padding_mode='replicate')])
        self.z, self.m, self.s = torch.nn.Conv2d(8, 1, 1), torch.nn.Conv2d(8, 1, 1), torch.nn.Linear(8, 1)
        for mod in (self.encoder.backbone.blocks[0], self.z, self.m, self.s):
            torch.nn.init.normal_(mod.weight, std=0.5, generator=g)
        self.log_f = torch.nn.Parameter(torch.tensor(math.log(1.1)))

    def forward(self, image, num_tokens=None):
        import utils3d_moge as utils3d
        from moge.utils.geometry_torch import normalized_view_plane_uv
        B, _, H, W = image.shape
        h = torch.tanh(self.encoder.backbone.blocks[0](image * 4 - 2))
        z = torch.exp(0.3 * self.z(h)[:, 0] + 1.5)
        uv = normalized_view_plane_uv(W, H, dtype=image.dtype, device=image.device)
        pts = torch.cat([uv[None] * z[..., None] / self.log_f.exp(), z[..., None]], -1)
        mask = torch.sigmoid(8 * self.m(h)[:, 0] + 2)
        normal, _ = utils3d.pt.point_map_to_normal_map(pts, mask=mask > 0.5)
        return {'points': pts, 'mask': mask, 'normal': normal, 'metric_scale': torch.exp(self.s(h.mean((2, 3)))[:, 0] + math.log(3))}


def _stub():
    return _Stub()


def _self_batch(model, seed, perturb=False):
    """The stub's own output as a teacher label ('self_U'), through build_target -> augment.apply (identity view) -> to_sample."""
    from moge.utils.geometry_torch import recover_focal_shift
    rng = np.random.default_rng(seed)
    H, W = 48, 64
    yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing='ij')
    img_u8 = (np.stack([xx, yy, 0.5 + 0.5 * np.sin(6 * xx * yy + seed)], -1) * 255).astype(np.uint8)
    img = torch.from_numpy(img_u8).permute(2, 0, 1).float()[None] / 255
    with torch.no_grad():
        o = model(img)
        f, t = recover_focal_shift(o['points'], o['mask'] > 0.5)
        logd = torch.log(o['metric_scale'][:, None, None] * (o['points'][..., 2] + t[:, None, None]))[0].numpy()
        valid = (o['mask'] > 0.5)[0].numpy()
        a = W / H
        fov = math.degrees(2 * math.atan(a / math.sqrt(1 + a * a) / float(f[0])))
    if perturb:
        logd = logd + 0.3 * np.sin(5 * xx) + math.log(2.0)
        fov = fov * 1.3
    tgt = targets.build_target({'self_U': {'logd': logd, 'valid': valid, 'fov_x': fov, 'own_mask': 1}}, 'single:self', [])
    v = augment.apply(img_u8, tgt, (H, W), rng, {'jitter': False, 'flip': 0.0, 'area_frac': [1.0, 1.0]})
    assert v['box'] == pytest.approx((0, 0, 1, 1), abs=1e-9)
    s = T.to_sample(v, tgt, 'pseudo', 'k', normals=True)
    s.update(tokens=30, step=0, i_acc=0, loss_seed=seed, substituted=0, pos=seed)
    return T.collate([s]), s['image'][None]


def test_self_distillation_is_at_the_minimum():
    """Student = teacher, target = the teacher's own depth and focal: the geometric, scale and focal terms are ~0. Gradients: with the
    default smoothed point and focal terms (loss.beta = 0.03) the gradient vanishes at the teacher; with MoGe's plain L1 (beta = 0) it
    does not (sign of rounding-level residuals), the mechanism X32b suspected. The mask BCE is never at its minimum (soft probabilities
    against the thresholded mask), so it is excluded from the gradient checks."""
    model = _stub()
    full = T.small_loss()
    geom = {**full, 'pseudo': {k: v for k, v in full['pseudo'].items() if k != 'mask'}}
    l1 = {**geom, 'beta': 0.0}
    res = {}
    for name, cfg in (('full', full), ('geom', geom), ('l1', l1)):
        for tag, pert in (('self', False), ('perturbed', True)):
            model.zero_grad()
            batch, img = _self_batch(model, 1, perturb=pert)
            loss, logs = T.objective(model(img), batch, cfg, 'cpu')
            loss.backward()
            gn = math.sqrt(sum(float(p.grad.norm() ** 2) for p in model.parameters() if p.grad is not None))
            res[name, tag] = (float(loss.detach()), gn, logs)
    lg = res['full', 'self'][2]
    for k in ('loss/global', 'loss/patch_4', 'loss/metric_scale', 'loss/focal', 'loss/normal_map'):
        assert lg[k] < 1e-4, (k, lg[k])
    assert res['full', 'self'][0] < 0.05 * res['full', 'perturbed'][0], res
    assert res['geom', 'self'][1] < 0.02 * res['geom', 'perturbed'][1], res      # default (smoothed): ~0 gradient at the teacher
    assert res['l1', 'self'][1] > 0.1 * res['l1', 'perturbed'][1], res          # plain L1: no vanishing gradient at the optimum


def _drift_after_adam(loss_cfg, steps=20, **optim):
    """RMS change of the stub's metric log depth (the probe's drift_rms_log) after `steps` AdamW steps on its own labels, with the real
    param_groups at lr 1e-4 (constant) and the P2(a) optimiser settings (overridden by **optim)."""
    cfg = T.load_config(str(HERE / 'configs' / 'p2a_selfdistill_vitb.json'))
    model = _stub()
    o = {**cfg['optim'], 'lr_head': 1e-4, 'lr_encoder': 1e-4, **optim}
    opt = torch.optim.AdamW(T.param_groups(model, o), betas=tuple(o['betas']), eps=float(o['eps']))
    batches = [_self_batch(model, s) for s in range(2)]
    with torch.no_grad():
        ref = [T.metric_log_depth(model(img)) for _, img in batches]
    for _ in range(steps):
        opt.zero_grad()
        for b, img in batches:
            (T.objective(model(img), b, loss_cfg, 'cpu')[0] / len(batches)).backward()
        opt.step()
    with torch.no_grad():
        new = [T.metric_log_depth(model(img)) for _, img in batches]
    return float(np.mean([float(((n[0] - r[0])[n[1] & r[1]] ** 2).mean().sqrt()) for n, r in zip(new, ref)]))


def _drift_online(loss_cfg, steps=20, **optim):
    """_drift_after_adam with target.online_teacher: each step's targets are a frozen copy's outputs on the same images (online_targets)."""
    import copy as _copy
    cfg = T.load_config(str(HERE / 'configs' / 'p2a_selfdistill_vitb.json'))
    model = _stub()
    teacher = _copy.deepcopy(model).requires_grad_(False)
    o = {**cfg['optim'], 'lr_head': 1e-4, 'lr_encoder': 1e-4, **optim}
    opt = torch.optim.AdamW(T.param_groups(model, o), betas=tuple(o['betas']), eps=float(o['eps']))
    batches = [_self_batch(model, s) for s in range(2)]
    with torch.no_grad():
        ref = [T.metric_log_depth(model(img)) for _, img in batches]
    gmax = 0.0
    for _ in range(steps):
        opt.zero_grad()
        for b, img in batches:
            with torch.no_grad():
                ob, _, _ = T.online_targets(teacher(img), b)
            (T.objective(model(img), ob, loss_cfg, 'cpu')[0] / len(batches)).backward()
        gmax = max(gmax, max(float(p.grad.abs().max()) for p in model.parameters() if p.grad is not None))
        opt.step()
    with torch.no_grad():
        new = [T.metric_log_depth(model(img)) for _, img in batches]
    return float(np.mean([float(((n[0] - r[0])[n[1] & r[1]] ** 2).mean().sqrt()) for n, r in zip(new, ref)])), gmax


def test_online_teacher_is_an_exact_fixed_point():
    """target.online_teacher (the P2(a) control): targets = the frozen initial model's own outputs on the same view (online_targets). At
    the start every loss term is exactly at its minimum (0; the edge term at its clamped floor) and every gradient is 0 (exactly, except
    the normal-map term's ~1e-17 from the eps in utils3d's angle_between, far below AdamW's eps 1e-8), which the stored self-labels do
    not achieve (their depth went through the focal/shift recovery and the pinhole reprojection). Without weight decay AdamW therefore
    does not move at all (drift exactly 0; stored self-labels drift). With the P2(a) weight decay (0.01) the first step shrinks the
    weights by lr * 0.01, the restoring gradient is tiny but AdamW normalises it to steps of about lr per weight, so the weights jitter
    around the teacher at the scale of lr: measured 2026-12-28 on this stub after 20 steps at lr 1e-4: online 2.6e-4, stored self-labels
    2.5e-4 (no decay: online 0, stored see the assert). The fixed point is exact; what P2(a) then measures is the recipe's own floor."""
    import copy as _copy
    model = _stub()
    teacher = _copy.deepcopy(model).requires_grad_(False)
    cfg = T.load_config(str(HERE / 'configs' / 'p2a_selfdistill_vitb.json'))
    assert cfg['target']['online_teacher'] is True
    L = T.small_grids(cfg['loss'])
    for seed in range(2):
        batch, img = _self_batch(model, seed)
        with torch.no_grad():
            ob, kept, zero_w = T.online_targets(teacher(img), batch)
        assert kept == 0 and zero_w == 0
        model.zero_grad()
        loss, logs = T.objective(model(img), ob, L, 'cpu')
        loss.backward()
        for k in ('loss/global', 'loss/patch_4', 'loss/patch_16', 'loss/metric_scale', 'loss/mask', 'loss/focal'):
            assert logs[k] == 0.0, (k, logs[k])
        assert logs['loss/normal_map'] < 1e-14
        assert max(float(p.grad.abs().max()) for p in model.parameters() if p.grad is not None) < 1e-15
        model.zero_grad()
        sl, slogs = T.objective(model(img), batch, L, 'cpu')       # the stored self-label of the same view: not exactly at the minimum
        sl.backward()
        assert max(float(p.grad.abs().max()) for p in model.parameters() if p.grad is not None) > 0
    gt_batch = dict(batch, label_type=['gt'])                     # only pseudo-label samples are replaced
    with torch.no_grad():
        ob, kept, zero_w = T.online_targets(teacher(img), gt_batch)
    assert kept == 1 and zero_w == 0 and torch.equal(ob['depth_mask_fin'], gt_batch['depth_mask_fin']) and float(ob['metric_scale_factor'][0]) == 1.0
    # P2 review F1 (lead 2026-12-29): a pseudo-label sample whose teacher mask is too small gets weight 0, not its stored label
    with torch.no_grad():
        ob, kept, zero_w = T.online_targets(teacher(img), batch, min_valid=10 ** 9)
    assert kept == 0 and zero_w == 1 and ob['label_type'] == [T.SKIP] and not ob['depth_mask_fin'].any() and not ob['depth_mask_inf'].any()
    model.zero_grad()
    loss, logs = T.objective(model(img), ob, L, 'cpu')
    loss.backward()
    assert float(loss) == 0.0 and all(not k.startswith('loss/') or k == 'loss/focal' for k in logs) and logs.get('loss/focal', 0.0) == 0.0
    assert max(float(p.grad.abs().max()) for p in model.parameters() if p.grad is not None) == 0.0
    mixed = dict(batch, label_type=['pseudo'])
    sl, _ = T.objective(model(img), mixed, L, 'cpu')
    assert float(sl) > 0                                           # the same stored label would have had a loss
    online0, gmax0 = _drift_online(L, weight_decay=0.0)
    stored0 = _drift_after_adam(L, weight_decay=0.0)
    online, gmax = _drift_online(L)
    stored = _drift_after_adam(L)
    print(f'\ndrift after 20 steps: no weight decay: online {online0:.2e} (max |grad| {gmax0:.1e}), stored {stored0:.2e}; '
          f'weight decay 0.01: online {online:.2e} (max |grad| {gmax:.1e}), stored {stored:.2e}')
    assert online0 == 0.0 and gmax0 < 1e-15 and stored0 > 1e-5, (online0, gmax0, stored0)
    assert online < 2 * stored, (online, stored)


def _align_scene(seed, h, w):
    """A ground-plane-like metric map with a box, a 0.7x scaled / shifted / noisy prediction with 10% gross outliers, 15% invalid."""
    g = torch.Generator().manual_seed(seed)
    v, u = torch.meshgrid(torch.linspace(-0.6, 0.6, h), torch.linspace(-0.9, 0.9, w), indexing='ij')
    z = 2 + 8 * (v + 0.6) ** 2 + 0.5 * torch.sin(5 * u)
    z = z * (1 - 0.5 * ((u.abs() < 0.2) & (v.abs() < 0.3)).float()) + torch.rand(h, w, generator=g) * 0.05
    gt = torch.stack([u * z, v * z, z], -1)
    pred = 0.7 * gt + torch.tensor([0., 0., 0.4]) + 0.03 * torch.randn(h, w, 3, generator=g) * z[..., None]
    pred = torch.where((torch.rand(h, w, generator=g) < 0.1)[..., None], pred * (1 + torch.randn(h, w, 1, generator=g)), pred)
    return pred, gt, torch.rand(h, w, generator=g) > 0.15


def _align_F(src, tgt, w, s, t, trunc=1.0):
    return ((s[..., None, None] * src + t[..., None, :] - tgt).abs() * w[..., None]).clamp_max(trunc).sum((-2, -1))


def test_fast_solvers_match_moge():
    """loss.solver 'fast' (fastloss.py, TRAIN_SPEED.md) against MoGe's exact solvers: the truncated-L1 alignment error F of the solution
    within 1e-3 (relative) of MoGe's minimum, and the global loss term within 1e-3, on outlier-laden maps; the anchor density weights equal
    MoGe's for the same random state. Measured 2026-12-28: F equal (or 7e-8 lower) on every map and patch here; 32 anchors with 1 residual
    round instead of 2 missed by up to 1.4% on 17 of 480 patches (so refine stays 3)."""
    import fastloss as FL
    import moge.train.losses as L
    from moge.utils import alignment as A
    for seed in range(3):
        pred, gt, mask = _align_scene(seed, 32, 32)
        src, tgt = pred.reshape(-1, 3), gt.reshape(-1, 3)
        w = mask.reshape(-1).float() / tgt[:, 2].clamp_min(1e-2)
        fe = float(_align_F(src, tgt, w, *A.align_points_scale_z_shift(src, tgt, w, trunc=1.0)))
        ff = float(_align_F(src, tgt, w, *FL.align_points_scale_z_shift(src, tgt, w, trunc=1.0)))
        assert ff <= fe * (1 + 1e-3), (seed, fe, ff)
        with FL.solvers('exact'):
            le = float(L.affine_invariant_global_loss(pred, gt, mask, align_resolution=32, beta=0.03)[0])
        with FL.solvers('fast'):
            lf = float(L.affine_invariant_global_loss(pred, gt, mask, align_resolution=32, beta=0.03)[0])
        assert lf == pytest.approx(le, rel=1e-3)
    g = torch.Generator().manual_seed(0)
    P, side = 8, 24
    v, u = torch.meshgrid(torch.linspace(-1, 1, side), torch.linspace(-1, 1, side), indexing='ij')
    z = 5 + 0.3 * u + 0.2 * v + 0.05 * torch.randn(P, side, side, generator=g)
    gt = torch.stack([u.expand(P, -1, -1) * 0.2, v.expand(P, -1, -1) * 0.2, z], -1).reshape(P, -1, 3)
    pred = 1.3 * gt + torch.randn(P, 1, 3, generator=g) + 0.01 * torch.randn(P, side * side, 3, generator=g)
    pred = torch.where((torch.rand(P, side * side, generator=g) < 0.1)[..., None], pred + 0.3 * torch.randn(P, side * side, 3, generator=g), pred)
    w = (torch.rand(P, side * side, generator=g) > 0.1).float() / 0.02
    fe = _align_F(pred, gt, w, *A.align_points_scale_xyz_shift(pred, gt, w, trunc=1.0))
    ff = _align_F(pred, gt, w, *FL.align_points_scale_xyz_shift(pred, gt, w, trunc=1.0))
    assert bool((ff <= fe * (1 + 1e-3)).all()), (fe, ff)
    sf, tf = FL.align_points_scale_xyz_shift(pred.requires_grad_(), gt, w, trunc=1.0)
    (sf.sum() + tf.sum()).backward()
    assert pred.grad is not None and int((pred.grad != 0).sum()) > 0                        # MoGe's gradient path: through the chosen points
    pred, gt, mask = _align_scene(5, 60, 80)
    r3 = torch.full((60, 80), 0.3)
    torch.manual_seed(0); we = L.compute_anchor_sampling_weight(gt, mask, 5, r3)
    torch.manual_seed(0); wf = FL.compute_anchor_sampling_weight(gt, mask, 5, r3)
    assert torch.allclose(we, wf, rtol=1e-6, atol=1e-9)


def test_align_evaluates_tied_candidates_once(monkeypatch):
    """fastloss.align = MoGe's exact 1-D solve, but equal candidates a_i = y_i / x_i are evaluated once. Regression: at the P2(a) online
    fixed point (y = x) every candidate ties and every one is an extremum, so MoGe evaluates n residual sums of length n per row (15 s per
    2-view step on the RTX 4060, 2026-12-29). Same a and loss as MoGe (index within a tie may differ), with and without ties."""
    import fastloss as FL
    import moge.train.losses as L
    from moge.utils import alignment as A
    rows = []
    orig = A._compute_residual
    monkeypatch.setattr(A, '_compute_residual', lambda a, xyw, trunc: (rows.append(a.shape[0]), orig(a, xyw, trunc))[1])
    g = torch.Generator().manual_seed(0)
    x = torch.rand(4, 600, generator=g) + 0.1
    w = torch.rand(4, 600, generator=g)
    cases = {'distinct': x * 1.3 + 0.1 * torch.randn(4, 600, generator=g),
             'grouped': x * torch.tensor([0.7, 1.0, 1.4])[torch.randint(0, 3, (4, 600), generator=g)],
             'fixed point': x.clone()}
    for name, y in cases.items():
        for trunc in (None, 1.0, 0.05):
            rows.clear()
            ae, le, ie = A.align(x, y, w, trunc)
            n_moge = sum(rows)
            rows.clear()
            af, lf, i_f = FL.align(x, y, w, trunc)
            assert torch.equal(ae, af) and torch.equal(le, lf), (name, trunc, ae, af, le, lf)
            assert torch.equal(y.gather(-1, ie[:, None]) / x.gather(-1, ie[:, None]), y.gather(-1, i_f[:, None]) / x.gather(-1, i_f[:, None]))
            if name == 'distinct':
                assert torch.equal(ie, i_f)
            if name == 'fixed point' and trunc is not None:
                assert n_moge == 4 * 600 and sum(rows) == 4, (n_moge, sum(rows))
    pred = torch.rand(24, 32, 3, generator=g) + torch.tensor([0., 0., 2.])
    mask = torch.rand(24, 32, generator=g) > 0.1
    evaluated = {}
    for kind in ('exact', 'fast'):
        with FL.solvers(kind):
            assert (A.align is FL.align) == (kind == 'fast')
            rows.clear()
            r = L.affine_invariant_global_loss(pred, pred.clone(), mask, align_resolution=16, beta=0.03)
            assert float(r[0]) == 0.0
            evaluated[kind] = sum(rows)
    assert A.align is not FL.align
    assert evaluated['fast'] * 50 < evaluated['exact'], evaluated


def test_mask_margin_loss():
    """mask_bce_margin_loss: zero where the probability is on the target's side by a logit >= margin, MoGe's BCE elsewhere; margin 0
    (default) = loss only on wrong-side pixels; mask_margin null in the config keeps MoGe's plain BCE."""
    from moge.train.losses import mask_bce_loss
    p = torch.tensor([[0.99, 0.95, 0.6, 0.3, 0.04, 0.2, 0.5]])
    pos = torch.tensor([[1, 1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    neg = ~pos
    neg[0, 6] = False                                                     # an unlabelled pixel
    got, _ = T.mask_bce_margin_loss(p, pos, neg, margin=3.0)
    bce = torch.nn.functional.binary_cross_entropy(p, pos.float(), reduction='none')
    keep = torch.tensor([[0, 0, 1, 1, 0, 1, 0]], dtype=torch.bool)       # .99 and .04 are beyond sigmoid(+-3); .95 is just inside
    keep[0, 1] = True
    assert float(got) == pytest.approx(float((bce * keep).mean()))
    plain, _ = mask_bce_loss(p, pos, neg)
    wrong = torch.tensor([[0, 0, 0, 1, 0, 0, 0]], dtype=torch.bool)       # margin 0: only the positive at .3 is on the wrong side
    m0 = float(T.mask_bce_margin_loss(p, pos, neg, margin=0.0)[0])
    assert m0 == pytest.approx(float((bce * wrong).mean())) and m0 < float(plain)
    r = T.resolve_loss(T.DEFAULTS['loss'])
    assert r['pseudo']['mask']['mask']['function'] == 'mask_bce_margin_loss' and r['pseudo']['mask']['mask']['params']['margin'] == 0.0
    assert T.resolve_loss({**T.DEFAULTS['loss'], 'mask_margin': 3})['gt']['mask']['mask']['params']['margin'] == 3.0
    assert T.resolve_loss({**T.DEFAULTS['loss'], 'mask_margin': None})['gt']['mask']['mask']['function'] == 'mask_bce_loss'


def test_p2a_recipe_holds_still_at_the_teacher():
    """R1 F2 / lead R1 (2): 20 AdamW steps from the teacher on its own labels with the P2(a) loss (alignment grids coarsened for CPU; same
    terms, weights, betas and mask margin), lr 1e-4: probe drift (RMS change of metric log depth). Measured on this stub (2026-12-28):
      20 steps:  P2(a) margin 0 (loss only on wrong-side pixels): 2.5e-4 | margin 1: 3.6e-4 | margin 3: 8.7e-4 | plain BCE 9.7e-4 | no mask 1.6e-4
      150 steps: margin 0: 3.2e-6 | no mask: 3.0e-6 (both decay: a true fixed point) | margin 3: 1.3e-3 (grows) | plain 1.5e-3
    19% of the stub teacher's mask pixels have |logit| < 3, which a margin-3 BCE keeps pushing through the shared trunk. The real
    ViT-B's share is measured in the P2(a) run (probe/*/mask_band_share)."""
    cfg = T.load_config(str(HERE / 'configs' / 'p2a_selfdistill_vitb.json'))
    assert cfg['loss']['beta'] == pytest.approx(0.03) and cfg['loss']['mask_margin'] == 0.0
    L = T.small_grids(cfg['loss'])
    no_mask = {**L, 'pseudo': {k: v for k, v in L['pseudo'].items() if k != 'mask'}}
    p2a, m3, plain = _drift_after_adam(L), _drift_after_adam({**L, 'mask_margin': 3.0}), _drift_after_adam({**L, 'mask_margin': None})
    smooth_nm, plain_nm = _drift_after_adam(no_mask), _drift_after_adam({**no_mask, 'beta': 0.0})
    res = dict(p2a=p2a, margin3=m3, plain_bce=plain, no_mask=smooth_nm, no_mask_l1=plain_nm)
    print('\ndrift after 20 steps', {k: f'{v:.2e}' for k, v in res.items()})
    assert p2a < 3e-4 and p2a < 0.5 * m3 and m3 < plain and smooth_nm < plain_nm, res


def test_decay_to_init_step():
    """optim.decay_to 'init': theta <- theta - lr wd (theta - theta0) on the groups AdamW would decay (their AdamW weight_decay set to 0);
    exactly no move at theta0; bf16 storage of theta0 pulls toward theta0 rounded to bf16."""
    lin = torch.nn.Linear(3, 2)
    groups = [{'name': 'w', 'params': [lin.weight], 'lr': 0.1, 'weight_decay': 0.5}, {'name': 'b', 'params': [lin.bias], 'lr': 0.1, 'weight_decay': 0.0}]
    w0, b0 = lin.weight.detach().clone(), lin.bias.detach().clone()
    d = T.DecayToInit(groups)
    assert groups[0]['weight_decay'] == 0.0 and groups[0]['decay_to_init'] == 0.5 and len(d.sets) == 1 and d.bytes() == 6 * 4
    d.step(groups)
    assert torch.equal(lin.weight, w0)
    with torch.no_grad():
        lin.weight.add_(1.0)
        lin.bias.add_(1.0)
    d.step(groups)
    assert torch.allclose(lin.weight, w0 + 1.0 - 0.1 * 0.5, atol=1e-6) and torch.equal(lin.bias, b0 + 1.0)
    lin2 = torch.nn.Linear(3, 2)
    g2 = [{'name': 'w', 'params': [lin2.weight], 'lr': 0.1, 'weight_decay': 0.5}]
    d2 = T.DecayToInit(g2, 'bf16')
    w2 = lin2.weight.detach().clone()
    d2.step(g2)
    assert torch.allclose(lin2.weight, w2 - 0.05 * (w2 - w2.bfloat16().float()), atol=1e-7) and d2.bytes() == 6 * 2


def _p2a_tiny_trainer(ws, *sets):
    """The dry setup reduced to its pseudo-label source, with P2(a)'s online targets: the real MoGe-2 architecture (tiny), the real
    trainer, loss, optimizer and schedule (dry LRs 5e-4 / 1e-4, 2 warm-up steps), on CPU."""
    cfg = T.dry_config(ws / 'run', ['probe.n=0', 'checkpoint_every=0', 'steps=50', 'effective_batch=2', 'batch_per_gpu=2',
                                    'target.online_teacher=true', *sets], shards=ws / 'shards')
    cfg['data']['sources'] = [s for s in cfg['data']['sources'] if s['kind'] == 'pseudo']
    return T.Trainer(cfg, ws / 'run', 'cpu')


def test_p2a_online_fixed_point_holds_with_decay_to_init(tmp_path):
    """Lead R3 (1): with online targets and decay toward the initial weights, 50 training steps leave the weights within bf16 noise
    (|theta - theta0| <= 2^-8 |theta0|). Measured 2026-12-28 on this fixture: max relative change 1.5e-8 (gradient norm stays ~3e-16,
    the normal-map eps), median 0. With AdamW's decay toward 0 the first decay step (2.5e-6 relative) leaves the fixed point, the
    gradient norm goes 2e-16 -> 4e-4 -> 1.5 within two steps as AdamW normalises the restoring gradient, and the median weight has moved
    by 1.05e-2 (relative) after 50 steps."""
    res = {}
    for mode in ('init', 'zero'):
        tr = _p2a_tiny_trainer(tmp_path / mode, f'optim.decay_to={mode}')
        theta0 = {n: p.detach().clone() for n, p in tr.teacher.named_parameters()}
        kept = 0.0
        for _ in range(50):
            logs, _ = tr.train_step()
            kept += logs['online/stored_frac'] + logs['online/zero_weight_frac']
        assert kept == 0.0, 'every sample must take the online target'
        r = torch.cat([((p.detach() - theta0[n]).abs() / theta0[n].abs().clamp_min(1e-6)).flatten() for n, p in tr.base.named_parameters()])
        res[mode] = (float(r.max()), float(r.median()), logs['grad_norm'])
    print('\n50 steps, relative weight change max / median, last grad norm:', res)
    assert res['init'][0] <= 2 ** -8 and res['zero'][1] > 2 ** -8, res


def test_freeze_bottom_blocks_has_no_backward(tmp_path):
    """optim.freeze_blocks = k: the input side and blocks 0..k-1 get no gradient and keep their weights; autograd records nothing before
    block k (their outputs do not require grad); blocks >= k train."""
    tr = _p2a_tiny_trainer(tmp_path, 'optim.freeze_blocks=2', 'target.online_teacher=false')
    bb = tr.base.encoder.backbone
    names = [n for n, _ in bb.named_parameters()]
    frozen = {f'encoder.backbone.{n}' for n in names if n.startswith(('blocks.0.', 'blocks.1.', 'patch_embed.')) or n in ('cls_token', 'pos_embed', 'mask_token', 'register_tokens')}
    assert frozen <= set(tr.frozen) and not any(n.startswith('encoder.backbone.blocks.2.') for n in tr.frozen)
    in_groups = {id(p) for g in tr.groups for p in g['params']}
    assert not any(id(p) in in_groups for n, p in tr.base.named_parameters() if n in frozen)
    seen = {}
    hooks = [bb.blocks[i].register_forward_hook(lambda m, a, o, i=i: seen.__setitem__(i, bool(o.requires_grad))) for i in range(len(bb.blocks))]
    before = {n: p.detach().clone() for n, p in tr.base.named_parameters()}
    tr.train_step()
    for h in hooks:
        h.remove()
    assert seen == {0: False, 1: False, 2: True, 3: True}, seen
    after = dict(tr.base.named_parameters())
    assert all(torch.equal(after[n].detach(), before[n]) for n in frozen)
    assert not torch.equal(after['encoder.backbone.blocks.2.mlp.fc1.weight'].detach(), before['encoder.backbone.blocks.2.mlp.fc1.weight'])
    with pytest.raises(ValueError):
        T.bottom_block_patterns(tr.base, 4)


def test_ema_warmup():
    """R1 F5: decay_t = min(.999, (1 + t)/(10 + t)). 10 updates with a constant parameter step: the EMA equals the weighted mean of the
    visited weights computed independently, the initial weights' share is <= 1e-3 (prod decay_t = 1.1e-5), and resume state round-trips."""
    lin = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        lin.weight.fill_(0.0)
    ema = T.EMA(lin, 0.999, warmup=True)
    visited, decays = [0.0], []
    for t in range(10):
        with torch.no_grad():
            lin.weight.add_(1.0)
        visited.append(float(lin.weight.detach()))
        decays.append(min(0.999, (1 + t) / (10 + t)))
        ema.update(lin)
    w = [math.prod(decays)] + [(1 - decays[t]) * math.prod(decays[t + 1:]) for t in range(10)]
    assert sum(w) == pytest.approx(1.0) and float(ema.shadow['weight']) == pytest.approx(sum(a * b for a, b in zip(w, visited)), rel=1e-6)
    assert ema.init_share == pytest.approx(w[0]) and ema.init_share <= 1e-3
    old = T.EMA(lin, 0.999, warmup=False)
    for _ in range(10):
        old.update(lin)
    assert old.init_share == pytest.approx(0.999 ** 10)
    again = T.EMA(lin, 0.999)
    again.load_state_dict(ema.state_dict())
    assert again.updates == 10 and again.rate() == pytest.approx(11 / 20) and again.init_share == ema.init_share


# ------------------------------------------------------------------------------------------------ configs
def test_configs_load_and_arms_differ_only_in_target():
    cfgs = {p.stem: T.load_config(str(p)) for p in sorted((HERE / 'configs').glob('*.json'))}
    cells = ['p3x_exif_consensus', 'p3x_exif_priv', 'p3x_exif_focal', 'p3x_exif_priv_focal']
    assert {'p2a_selfdistill_vitb', 'p2b_vitl_to_vitb', 'p3_single_best', 'p3_consensus', 'p3_random', 'p3_factorised',
            'p3_consensus_priv', 'p3_consensus_exif', 'p3_gt_only', *cells} <= set(cfgs)
    for name, c in cfgs.items():
        targets.parse_mode(c['target']['mode'])
        assert c['effective_batch'] >= 32 and c['init'] and c['data']['sources'], name
        assert c['data']['dev_manifest'] == '${NG_DEV_MANIFEST}' and c['init_sha256'], name
        assert c['loss']['beta'] == 0.03 and c['loss']['mask_margin'] == 0.0 and c['augment']['crop'] == 'warp' and c['ema']['warmup'] is True, name
        assert c['augment']['aspect_spread'] == 1.33 and c['augment']['redraws'] == 8 and c['augment']['aspect'] == [0.5, 2.0], name
        assert augment.long_side_cap(c['augment']) == 768 and c['augment']['max_label_upsample'] == 4.0, name
        assert c['target']['focal_from'] == 'U' and 'neg_rule' not in c['target'], name
        for s in c['data']['sources']:
            assert s['kind'] == 'gt' or s['exclude_keys'] == ['{root}/manifests/excluded_after_shard.txt'], name
    base = cfgs['p3_consensus']
    strip = lambda c, keys: {k: v for k, v in c.items() if k not in keys and not k.startswith('_')}  # noqa: E731
    for name in ('p3_single_best', 'p3_random', 'p3_factorised', 'p3_consensus_priv', 'p3_consensus_exif'):
        assert strip(cfgs[name], ('target',)) == strip(base, ('target',)), name          # same pool, recipe, steps, seed
    assert strip(cfgs['p3_gt_only'], ('target', 'data')) == strip(base, ('target', 'data'))
    assert strip(cfgs['p2a_selfdistill_vitb'], ('target', 'steps')) == strip(cfgs['p2b_vitl_to_vitb'], ('target', 'steps'))
    assert cfgs['p2a_selfdistill_vitb']['steps'] == 500 and cfgs['p2b_vitl_to_vitb']['steps'] == 2000     # lead, P2 review F1
    assert strip(cfgs['p2a_stored_vitb'], ('target',)) == strip(cfgs['p2b_vitl_to_vitb'], ('target',))
    for name, c in cfgs.items():                     # lead 2026-12-29: the default (pseudo-label) pool is web photos only; C1 shards only via GT arms
        assert all(s.get('shards') == [0, 98] for s in c['data']['sources'] if s['kind'] != 'gt'), name
    assert {k: v for k, v in cfgs['p2a_selfdistill_vitb']['optim'].items() if k != 'warmup'} == {k: v for k, v in base['optim'].items() if k != 'warmup'}
    assert cfgs['p3_consensus_priv']['target'] == {**base['target'], 'privileged': True}
    assert cfgs['p3_consensus_exif']['target'] == {**base['target'], 'use_exif': True}
    # 2x2 on the EXIF photos: one pool for the four cells, which differ only in (privileged, use_exif)
    flags = set()
    for name in cells:
        c = cfgs[name]
        assert strip(c, ('target',)) == strip(cfgs[cells[0]], ('target',)), name
        assert {k: v for k, v in c['target'].items() if k not in ('privileged', 'use_exif')} == {k: v for k, v in base['target'].items() if k not in ('privileged', 'use_exif')}
        flags.add((c['target']['privileged'], c['target']['use_exif']))
    assert flags == {(False, False), (True, False), (False, True), (True, True)}
    assert cfgs[cells[0]]['data']['require_exif'] is True and cfgs[cells[0]]['data']['pool_teachers_k'] == base['data']['pool_teachers']
    assert strip(cfgs[cells[0]], ('target', 'data')) == strip(base, ('target', 'data'))


def test_init_glob_and_sha(tmp_path, monkeypatch):
    """The iLab ViT-B path as models.py builds it (HUB/models--microsoft--moge-2-vitb-normal/snapshots/<rev>/model.pt, first match in
    sorted order); init_sha256 guards the file."""
    for rev in ('bbb', 'aaa'):
        p = tmp_path / 'weights' / 'hf' / 'hub' / 'models--microsoft--moge-2-vitb-normal' / 'snapshots' / rev / 'model.pt'
        p.parent.mkdir(parents=True)
        p.write_bytes(rev.encode())
    monkeypatch.setenv('VO', str(tmp_path))
    pat = '$VO/weights/hf/hub/models--microsoft--moge-2-vitb-normal/snapshots/*/model.pt'
    path, sha = T.resolve_init(pat)
    assert path.endswith('/snapshots/aaa/model.pt') and sha == T.sha256_file(path)
    assert T.resolve_init(pat, sha)[0] == path
    with pytest.raises(RuntimeError, match='sha256'):
        T.resolve_init(pat, '0' * 64)
    with pytest.raises(FileNotFoundError):
        T.resolve_init('$VO/weights/hf/hub/models--microsoft--moge-2-vits-normal/snapshots/*/model.pt')
    sb = (HERE / 'train.sbatch').read_text()
    assert pat in sb and T.load_config(str(HERE / 'configs' / 'base.json'))['init'] == '${MOGE2_VITB}'


# ------------------------------------------------------------------------------------------------ data: exclusions, indexing
def _pool_cfg(root: Path, **data):
    cfg = T.dry_config(root.parent / 'unused', shards=root)
    cfg['data'].update(data)
    return cfg


def test_training_exclusions(tmp_path):
    """R1 F1 / lead (1): keys in excluded_after_shard.txt and the dev manifest's families and sites never enter the pool (pseudo and GT
    sources); counts and list hashes go to run_info.json; a configured list or manifest that is missing stops the run."""
    root = tmp_path / 'shards'
    T.write_synthetic(root, n=24, gt=True, excluded=['syn_00003', 'not_a_key'], dev_exclude={'families': ['ZEDD'], 'sites': {'SynPart': ['scene_1']}})
    data = T.StudentData(_pool_cfg(root), None)
    scene1 = {f'syn_{i:05d}' for i in range(4, 8)}
    assert 'syn_00003' not in data.items[0] and not scene1 & set(data.items[0]) and len(data.items[0]) == 22 - 1 - 4
    assert 'syn_00003' in data.items[1] and not scene1 & set(data.items[1]) and len(data.items[1]) == 22 - 4
    assert data.report[0]['dropped'] == {'excluded_after_shard': 1, 'dev_site': 4} and data.report[0]['excluded_listed_not_in_shards'] == 1
    assert data.report[1]['dropped'] == {'dev_site': 4}                    # the GT source has no key list by default, sites still apply
    lst = data.report[0]['exclusion_lists'][0]
    assert lst['lines'] == 2 and lst['sha256'] == T.sha256_file(root / 'manifests' / 'excluded_after_shard.txt')
    tr = T.Trainer(T.dry_config(tmp_path / 'run', FAST + ['steps=1'], shards=root), tmp_path / 'run', 'cpu')
    info = json.loads((tmp_path / 'run' / 'run_info.json').read_text())
    assert info['pool'][0]['dropped']['excluded_after_shard'] == 1 and info['dev_manifest']['sha256'] == T.sha256_file(root / 'manifests' / 'dev_manifest.json')
    del tr
    (root / 'manifests' / 'dev_manifest.json').write_text(json.dumps({'x38_dev_manifest': 1, 'sets': {}, 'exclude_from_training': {'families': ['SynFamily'], 'sites': {}}}))
    with pytest.raises(RuntimeError, match='no eligible photo'):
        T.StudentData(_pool_cfg(root), None)                               # a whole excluded family empties both sources
    with pytest.raises(FileNotFoundError):
        T.StudentData(_pool_cfg(root, dev_manifest=str(root / 'nope.json')), None)
    with pytest.raises(ValueError):
        T.StudentData(_pool_cfg(root, dev_manifest=None), None)
    os.remove(root / 'manifests' / 'excluded_after_shard.txt')
    (root / 'manifests' / 'dev_manifest.json').write_text(json.dumps({'x38_dev_manifest': 1, 'sets': {}, 'exclude_from_training': {'families': [], 'sites': {}}}))
    with pytest.raises(FileNotFoundError, match='exclusion list'):
        T.StudentData(_pool_cfg(root), None)


def test_source_shard_span(tmp_path):
    """data.sources[i].shards [first, last] keeps only photos of those image shards (P2: the web shards 0-98, not X38a's C1 shards
    900000+ under the same root); the drop is counted."""
    root = tmp_path / 'shards'
    T.write_synthetic(root, n=12)
    cfg = _pool_cfg(root)
    cfg['data']['sources'] = cfg['data']['sources'][:1]
    full = T.StudentData(cfg, None)
    cfg['data']['sources'][0]['shards'] = [0, 98]
    kept = T.StudentData(cfg, None)
    assert kept.items == full.items and 'outside_shards' not in kept.report[0]['dropped']
    cfg['data']['sources'][0]['shards'] = [1, 98]
    with pytest.raises(RuntimeError, match='outside_shards'):
        T.StudentData(cfg, None)


def test_require_exif_pool(tmp_path):
    root = tmp_path / 'shards'
    T.write_synthetic(root, n=24, exif_every=3)
    cfg = _pool_cfg(root, require_exif=True, pool_teachers_k=['t_a', 't_b', 't_c'])
    cfg['data']['sources'] = cfg['data']['sources'][:1]
    data = T.StudentData(cfg, None)
    assert data.items[0] and all(int(k[4:]) % 3 == 0 for k in data.items[0]) and data.report[0]['dropped']['no_exif'] == 14


def test_index_setup_is_fast(monkeypatch, tmp_path):
    """R1 F8: 2,000 shards x 10 label dirs, 50k photos: pool setup in under 10 s (label members are indexed per shard)."""
    teachers = [f't{j}' for j in range(5)]
    n_sh, per = 2000, 25
    tars = [['images', s, f'/img/{s}', True] for s in range(n_sh)] + [[f'{t}_{c}', s, f'/{t}_{c}/{s}', False] for t in teachers for c in 'UK' for s in range(n_sh)]

    def fake_index(path, cache, with_json, wait_s=None, run=''):
        p = str(path)
        s = int(p.rsplit('/', 1)[1])
        keys = [f'k{s:05d}_{i:02d}' for i in range(per)]
        if p.startswith('/img/'):
            return {'members': {f'{k}.{e}': [i * 2048, 100] for i, k in enumerate(keys) for e in ('jpg', 'json')}, 'meta': {k: {'split': 'train', 'w': 4, 'h': 3} for k in keys}}
        return {'members': {f'{k}.npz': [i * 2048, 100] for i, k in enumerate(keys)}, 'meta': {}}
    monkeypatch.setattr(T, 'list_tars', lambda root, names: tars)
    monkeypatch.setattr(T, '_index_tar', fake_index)
    (tmp_path / 'manifests').mkdir()
    (tmp_path / 'manifests' / 'excluded_after_shard.txt').write_text('')
    (tmp_path / 'manifests' / 'dev_manifest.json').write_text(json.dumps({'x38_dev_manifest': 1, 'exclude_from_training': {'families': [], 'sites': {}}}))
    cfg = T.load_config(None, ['data.sources=' + json.dumps([{'name': 'big', 'root': str(tmp_path), 'kind': 'pseudo'}]),
                               'data.pool_teachers=' + json.dumps(teachers), 'target.teachers=' + json.dumps(teachers),
                               'data.dev_manifest=' + str(tmp_path / 'manifests' / 'dev_manifest.json')])
    t0 = time.time()
    data = T.StudentData(cfg, None)
    dt = time.time() - t0
    assert len(data.items[0]) == n_sh * per and dt < 10, dt


def test_ranks_index_in_parallel(tmp_path):
    """Two ranks (threads) share the tar indexing through the cache: each builds its share and reads the other's; both readers equal the
    single-process reader. No collective is held while waiting."""
    root = T.write_synthetic(tmp_path / 'shards', n=12, gt=True)
    names = ['t_a', 't_b', 't_c', 'gt']
    tars = T.list_tars(root, names)
    assert len(tars) >= 6
    (tmp_path / 'cache').mkdir()
    (tmp_path / 'cache' / 'ERROR.oldrun.rank1').write_text('a failed earlier start')       # stale: ignored by this start
    out, errs = {}, []

    def run(rank, tars, cache, tag):
        try:
            out[rank] = T.ShardReader(root, names, cache, rank, 2, tars, wait_s=60, run=tag)
        except Exception as e:  # noqa: BLE001
            errs.append((rank, e))

    def both(tars, cache, tag):
        th = [threading.Thread(target=run, args=(r, tars, cache, tag)) for r in (0, 1)]
        [t.start() for t in th]
        [t.join(120) for t in th]
    both(tars, tmp_path / 'cache', 'run1')
    assert not errs, errs
    one = T.ShardReader(root, names)
    for r in (0, 1):
        assert out[r].meta == one.meta and {k: one.labels_of(k) for k in one.meta} == {k: out[r].labels_of(k) for k in one.meta}
    rec = out[1].load('syn_00002', ['t_a_U', 't_b_U', 'gt_K'])
    assert set(rec['labels']) == {'t_a_U', 't_b_U', 'gt_K'} and rec['labels']['t_a_U']['own_mask'] == 1
    assert len(list((tmp_path / 'cache').glob('*.json'))) == len(tars)
    bad = root / 'labels' / 't_a_U' / 'shard-000001.tar'
    bad.write_bytes(b'not a tar' * 100)
    errs.clear()
    both([tars[0], ['t_a_U', 1, str(bad), False]], tmp_path / 'cache2', 'run2')                 # rank 1 owns the broken tar
    assert sorted(r for r, _ in errs) == [0, 1] and any(r == 0 and 'another rank' in str(e) for r, e in errs), errs


def test_synthetic_sky_with_unmasked_teachers_stays_invalid(tmp_path):
    """R1 F4 through the reader: own_mask is carried from the shards; teachers without masks calling the sky valid do not make it a target."""
    root = T.write_synthetic(tmp_path / 'shards', n=6, teachers=('m_a', 'm_b', 'u_a', 'u_b'), no_mask=('u_a', 'u_b'))
    r = T.ShardReader(root, ['m_a', 'm_b', 'u_a', 'u_b'])
    rec = r.load('syn_00001', ['m_a_U', 'm_b_U', 'u_a_U', 'u_b_U'])
    assert [rec['labels'][n]['own_mask'] for n in ('m_a_U', 'u_a_U')] == [1, 0]
    sky = ~rec['labels']['m_a_U']['valid'] & ~rec['labels']['m_b_U']['valid'] & rec['labels']['u_a_U']['valid'] & rec['labels']['u_b_U']['valid']
    assert sky.sum() > 20
    t = targets.build_target(rec['labels'], 'consensus', ['m_a', 'm_b', 'u_a', 'u_b'], k=2, min_common=1)
    assert not t['valid'][sky].any() and t['neg'][sky].all()


# ------------------------------------------------------------------------------------------------ trainer: overfit, resume, DDP, export
def _cfg(ws: Path, shards: Path, extra=()):
    return T.dry_config(ws, list(extra), shards=shards)


def test_overfit_two_photos_loss_decreases(tmp_path):
    cfg = _cfg(tmp_path / 'run', tmp_path / 'shards', FAST + [
        'data.max_photos=2', 'data.sources=' + json.dumps([{'name': 'syn', 'root': str(tmp_path / 'shards'), 'kind': 'pseudo'}]),
        'augment.area_frac=[1.0,1.0]', 'augment.flip=0.0', 'augment.jitter=false', 'augment.aspect=[1.3333,1.3334]',
        'augment.image_area=[3000,3000]', 'augment.tokens=[30,30]', 'optim.min_lr_ratio=1.0', 'optim.warmup=3', 'steps=40'])
    tr = T.Trainer(cfg, tmp_path / 'run', 'cpu')
    assert tr.run() == 0
    L = [json.loads(x) for x in open(tmp_path / 'run' / 'metrics.jsonl')]
    first, last = np.mean([d['loss'] for d in L[:5]]), np.mean([d['loss'] for d in L[-5:]])
    assert last < 0.5 * first, (first, last)
    for k in ('loss/global', 'loss/metric_scale', 'loss/focal', 'loss/mask'):
        assert np.mean([d[k] for d in L[-5:]]) < np.mean([d[k] for d in L[:5]]), k
    ev = [json.loads(x) for x in open(tmp_path / 'run' / 'events.jsonl')]
    ep = [e for e in ev if e['event'] == 'epoch']
    assert len(ep) == 40 and all(e['views'] == 4 and e['pool'] == 2 and 0 <= e['fallback_frac'] <= 1 for e in ep)       # 4 views per step, pool 2
    assert 'fallback_frac' in L[-1] and 'aspect_mismatch_frac' in L[-1]


def test_resume_continues_exactly(tmp_path):
    shards = tmp_path / 'shards'
    extra = FAST + ['steps=4', 'probe.n=0']
    a = T.Trainer(_cfg(tmp_path / 'a', shards, extra), tmp_path / 'a', 'cpu')
    assert a.run() == 0
    b = T.Trainer(_cfg(tmp_path / 'b', shards, extra), tmp_path / 'b', 'cpu')
    assert b.run(steps=2) == 0
    del b
    b2 = T.Trainer(_cfg(tmp_path / 'b', shards, extra), tmp_path / 'b', 'cpu')
    assert b2.resumed and b2.step == 2 and b2.ema.updates == 2
    assert b2.run() == 0
    A = [json.loads(x) for x in open(tmp_path / 'a' / 'metrics.jsonl')]
    B = [json.loads(x) for x in open(tmp_path / 'b' / 'metrics.jsonl')]
    assert [d['step'] for d in B] == [1, 2, 3, 4]
    for da, db in zip(A, B):
        for k in da:
            if k.startswith(('loss', 'grad_norm', 'lr/', 'samples', 'tokens', 'hw', 'ema/', 'label_upsample')):
                assert da[k] == db[k], (da['step'], k, da[k], db[k])
    ea = [{k: v for k, v in json.loads(x).items() if k != 'time'} for x in open(tmp_path / 'a' / 'events.jsonl')]
    eb = [{k: v for k, v in json.loads(x).items() if k != 'time'} for x in open(tmp_path / 'b' / 'events.jsonl')]
    assert [e for e in ea if e['event'].startswith('epoch')][-1] == [e for e in eb if e['event'].startswith('epoch')][-1]
    sa = torch.load(tmp_path / 'a' / 'checkpoints' / '00000004.pt', weights_only=True)
    sb = torch.load(tmp_path / 'b' / 'checkpoints' / '00000004.pt', weights_only=True)
    assert all(torch.equal(sa['model'][k], sb['model'][k]) for k in sa['model'])
    assert all(torch.equal(sa['ema']['shadow'][k], sb['ema']['shadow'][k]) for k in sa['ema']['shadow'])
    # the Slurm path: a STOP file (train.sbatch's TERM trap) right after a checkpoint step -> exit 3 without writing that step again
    # (the smoke's desktop run hit a 2 GB /tmp quota on that second write), then the same command resumes and matches
    ws = tmp_path / 'c'
    c = T.Trainer(_cfg(ws, shards, extra + ['checkpoint_every=2']), ws, 'cpu')
    step = c.train_step
    c.train_step = lambda: (step(), (ws / 'STOP').touch() if c.step == 2 else None)[0]
    assert c.run() == 3
    ec = [json.loads(x) for x in open(ws / 'events.jsonl')]
    assert [(e['event'], e['step']) for e in ec if e['event'] in ('checkpoint', 'stopped')] == [('checkpoint', 2), ('stopped', 2)]
    assert sorted(q.name for q in (ws / 'checkpoints').iterdir()) == ['00000002.pt', 'latest.txt']
    (ws / 'STOP').unlink()                                          # train.sbatch removes it before starting
    c2 = T.Trainer(_cfg(ws, shards, extra + ['checkpoint_every=2']), ws, 'cpu')
    assert c2.resumed and c2.step == 2 and c2.run() == 0
    C = [json.loads(x) for x in open(ws / 'metrics.jsonl')]
    assert [d['step'] for d in C] == [1, 2, 3, 4] and all(da['loss'] == dc['loss'] and da['hw'] == dc['hw'] for da, dc in zip(A, C))
    ema = torch.load(tmp_path / 'a' / 'ema_model.pt', weights_only=True)
    from moge.model.v2 import MoGeModel
    T._register_tiny_backbone()
    MoGeModel(**ema['model_config']).load_state_dict(ema['model'], strict=True)


def test_evaluate_reads_the_trainer_outputs(tmp_path):
    """R1 F6: evaluate.weights(--key=ema) on checkpoints/latest and on ema_model.pt returns exactly Trainer.ema.shadow; the export is
    marked 'ema': True; --key=model on the export is refused."""
    import evaluate as EV
    tr = T.Trainer(_cfg(tmp_path / 'run', tmp_path / 'shards', ['checkpoint_every=0', 'steps=2']), tmp_path / 'run', 'cpu')
    assert tr.run() == 0
    M = [json.loads(x) for x in open(tmp_path / 'run' / 'metrics.jsonl')]
    assert M[0]['step'] == 0 and 0 <= M[0]['probe/model/mask_band_share'] <= 1 and 'probe/ema/mask_band_share' in M[-1]   # P2(a): teacher's band share
    ck_path = EV.resolve(str(tmp_path / 'run'))
    assert ck_path.endswith('00000002.pt')
    for path in (ck_path, str(tmp_path / 'run' / 'ema_model.pt')):
        ck = torch.load(path, map_location='cpu', weights_only=True)
        sd, _ = EV.weights(ck, 'ema', path)
        assert sd.keys() == tr.ema.shadow.keys() and all(torch.equal(sd[k], tr.ema.shadow[k]) for k in sd), path
    ex = torch.load(tmp_path / 'run' / 'ema_model.pt', weights_only=True)
    assert ex['ema'] is True and ex['ema_updates'] == 2
    with pytest.raises(ValueError):
        EV.weights(ex, 'model', str(tmp_path / 'run' / 'ema_model.pt'))
    raw, _ = EV.weights(torch.load(ck_path, weights_only=True), 'model', ck_path)
    assert all(torch.equal(raw[k], v) for k, v in tr.base.state_dict().items())


def test_ddp_two_processes_equal_single_process(tmp_path):
    """torchrun, 2 CPU processes (gloo) x 1 micro-step of 2 photos = 1 process x 2 micro-steps of 2: same chunks, views, loss seeds."""
    import socket
    env = {k: v for k, v in os.environ.items() if k != 'PYTORCH_CUDA_ALLOC_CONF'} | {'OMP_NUM_THREADS': '1'}
    if sys.platform == 'darwin':
        env['GLOO_SOCKET_IFNAME'] = 'lo0'                  # gloo on macOS: loopback only (the host name may not resolve)
    with socket.socket() as so:
        so.bind(('127.0.0.1', 0)); port = so.getsockname()[1]
    common = ['--dry', '--device', 'cpu', '--steps', '2', '--set', 'probe.n=0', '--set', 'effective_batch=4']
    single = subprocess.run([sys.executable, str(HERE / 'train_student.py'), '--workspace', str(tmp_path / 's'), '--set', 'batch_per_gpu=2'] + common,
                            env=env, capture_output=True, text=True, timeout=180)
    assert single.returncode == 0, single.stderr[-2000:]
    ddp = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--nnodes', '1', '--nproc_per_node', '2', '--master_addr', '127.0.0.1',
                          '--master_port', str(port), str(HERE / 'train_student.py'), '--workspace', str(tmp_path / 'd'), '--set', 'batch_per_gpu=2'] + common,
                         env=env, capture_output=True, text=True, timeout=180)
    assert ddp.returncode == 0, ddp.stderr[-3000:]
    S = [json.loads(x) for x in open(tmp_path / 's' / 'metrics.jsonl')]
    D = [json.loads(x) for x in open(tmp_path / 'd' / 'metrics.jsonl')]
    info = json.loads((tmp_path / 'd' / 'run_info.json').read_text())
    assert info['world'] == 2 and info['pool_digest'] == json.loads((tmp_path / 's' / 'run_info.json').read_text())['pool_digest']
    assert info['cuda_alloc_conf'] == 'expandable_segments:True'        # smoke: the default allocator fragmented on variable view sizes
    assert [d['step'] for d in D] == [1, 2]
    assert D[0]['loss'] == pytest.approx(S[0]['loss'], rel=1e-5)
    assert D[1]['loss'] == pytest.approx(S[1]['loss'], rel=1e-4)
    assert D[0]['grad_norm'] == pytest.approx(S[0]['grad_norm'], rel=1e-4)
    chk = [json.loads(x) for x in open(tmp_path / 'd' / 'events.jsonl') if '"ddp_check"' in x]
    assert [c['step'] for c in chk] == [2] and chk[0]['equal'] and len(chk[0]['checksums']) == 2        # at the end (rank 0 writes)


# ------------------------------------------------------------------------------------------------ P2 readouts (p2_closure, p2_identity, p2_offset)
P2_SETS = ('SynA', 'SynB', 'SynC')                    # SynC has no camera K (as InSpaceType)


def _p2_photos(places=40, per=5):
    ds = np.repeat(np.array(P2_SETS), places * per)
    pl = np.array([f'{s}_{i // per}' for s in P2_SETS for i in range(places * per)])
    return ds, pl


def _p2_write(folder: Path, cols: dict) -> Path:
    """evaluate.py-format records; cols {(model, cam): {e, rel, al, d1 arrays over _p2_photos()}}; no camera-K record on SynC."""
    ds, pl = _p2_photos()
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / 'records.jsonl', 'w') as fh:
        for (m, cam), v in cols.items():
            for i in range(len(ds)):
                if cam == 'K' and ds[i] == 'SynC':
                    continue
                r = dict(model=m, set=str(ds[i]), id=f'p{i:04d}', frame='W', level='top', cam=cam, place=str(pl[i]), n=100, n_truth=100)
                fh.write(json.dumps(r | {x: float(v[x][i]) for x in ('e', 'rel', 'al', 'd1') if x in v}) + '\n')
    return folder


def _p2_base(seed=0):
    """Signed e of B: place effect + photo noise, mostly positive (B overestimates scale); the other marks follow |e|."""
    ds, pl = _p2_photos()
    g = np.random.default_rng(seed)
    _, j = np.unique(pl, return_inverse=True)
    e = 0.20 + 0.06 * g.standard_normal(j.max() + 1)[j] + 0.10 * g.standard_normal(len(ds))
    return e, g


def _p2_marks(e, g, scale=1.0):
    n = len(e)
    return dict(e=e, rel=scale * (0.10 + 0.5 * np.abs(e) + 0.01 * g.random(n)), al=scale * (0.05 + 0.01 * g.random(n)), d1=np.clip(0.9 - 0.3 * np.abs(e), 0, 1) / scale)


def test_p2_closure_residual_constant_and_unreadable(tmp_path):
    """P2 review F2/F5 (lead 2026-12-29): residual closure against B+k, seeds averaged, UNREADABLE when the denominator's interval reaches 0.
    L = 0.6 (e_B + k) and S_f = (1 - 0.4 f)(e_B + k): the residual closure of S_f is f exactly (|c x| = c |x|). A student that only learnt the
    constant (S = B + k) passes the raw closure here but closes 0 of the residual gap. L = B + k (L's advantage is a constant) and L = B (no gap)
    are UNREADABLE."""
    import p2_closure as P
    import judge as JD
    e, g = _p2_base()
    k = -0.18
    arms = {'B': e, 'L': 0.6 * (e + k), 'S80': 0.68 * (e + k), 'S20': 0.92 * (e + k), 'Sconst': e + k, 'Lconst': e + k + 0.0}
    R = JD.read([str(_p2_write(tmp_path / 'rec', {(m, 'U'): dict(e=v) for m, v in arms.items()}))])
    T = JD.Table(R, 'W', 'top', 'U', list(P2_SETS))
    o = P.closure(T, 'B', 'L', 'S80', k)
    assert o['primary'] == 'residual' and o['residual']['f'][0] == pytest.approx(0.8, abs=1e-9) and o['verdict'] == 'PASS'
    assert o['residual']['denominator'][1] > 0 and o['raw']['verdict'] == 'PASS'
    assert P.closure(T, 'B', 'L', 'S20', k)['verdict'] == 'FAIL'
    c = P.closure(T, 'B', 'L', 'Sconst', k)
    assert c['raw']['f'][0] >= 0.5 and c['raw']['verdict'] == 'PASS'                      # the raw closure is fooled by a global rescale
    assert abs(c['residual']['f'][0]) < 1e-9 and c['verdict'] == 'FAIL'
    u = P.closure(T, 'B', 'Lconst', 'S80', k)                                              # L = B + k: nothing beyond the constant
    assert u['verdict'] == 'UNREADABLE' and u['residual']['denominator'][1] <= 0 and u['raw']['verdict'] != 'UNREADABLE'
    z = P.closure(T, 'B', 'B', 'S80')                                                      # no gap at all
    assert z['primary'] == 'raw' and z['verdict'] == 'UNREADABLE'
    s = P.closure(T, 'B', 'L', 'S80+S20', k)                                               # seeds averaged per photo: f is the mean of the seeds' f
    assert s['residual']['f'][0] == pytest.approx(0.5, abs=1e-9) and s['seeds'] == ['S80', 'S20']
    assert s['residual']['by_seed']['S80']['f'][0] == pytest.approx(0.8, abs=1e-9) and s['residual']['by_seed']['S20']['f'][0] == pytest.approx(0.2, abs=1e-9)
    p = P.plant(T, 'B', 'L', k)
    assert p['reference'] == 'B+k' and p['readable'] and p['design_ok'], p
    pc = P.plant(T, 'B', 'Lconst', k)
    assert not pc['readable'] and not pc['design_ok']
    assert P.read_k(str(k)) == k


def test_p2_guard_and_drift(tmp_path):
    """P2 review F4 (lead; v3.1): harm guards of S against B (camera-K size error, AbsRel U, aligned AbsRel U, d1 U). A guard fails only when
    harm is shown: the relative worsening's point > 2% and its interval excludes 0; a point > 2% with an interval that includes 0 reads 'harm
    not excluded' and does not gate; non-inferiority (upper end <= 2%) is reported apart. Sets without camera K are not counted as dropped.
    F1: the P2(a) drift gate (median |d e| <= .001 on every camera)."""
    import p2_closure as P
    import judge as JD
    e, g = _p2_base(1)
    mB = _p2_marks(e, g)
    ds, pl = _p2_photos()
    _, j = np.unique(pl, return_inverse=True)
    sign = np.where(j % 2 == 0, 1.0, -1.0)                  # +- alternating places: 20 of each per set, so the place-equal mean of sign is 0
    noisy = mB['rel'] + mB['rel'].mean() * (0.03 + 0.5 * sign)   # point exactly +3%, place noise far wider than 3%
    cols = {('B', 'U'): mB, ('B', 'K'): mB, ('same', 'U'): mB, ('same', 'K'): mB,
            ('worse', 'U'): mB | dict(rel=1.10 * mB['rel']), ('worse', 'K'): mB,
            ('noisy', 'U'): mB | dict(rel=noisy), ('noisy', 'K'): mB,
            ('slight', 'U'): mB | dict(rel=1.01 * mB['rel']), ('slight', 'K'): mB,
            ('shift', 'U'): mB | dict(e=mB['e'] + 0.002), ('shift', 'K'): mB | dict(e=mB['e'] + 0.002)}
    R = JD.read([str(_p2_write(tmp_path / 'rec', cols))])
    ok = P.guard(R, 'same', 'B', 'W', 'top', list(P2_SETS))
    assert ok['verdict'] == 'PASS' and ok['K/e']['sets'] == ['SynA', 'SynB'] and ok['K/e']['dropped'] == [] and ok['U/rel']['worse_pct'][0] == 0.0
    assert ok['U/rel']['noninferior'] and ok['U/rel']['reading'] == 'no harm above the bound at the point'
    bad = P.guard(R, 'worse', 'B', 'W', 'top', list(P2_SETS))
    assert bad['verdict'] == 'FAIL' and bad['U/rel']['verdict'] == 'FAIL' and bad['U/rel']['worse_pct'][0] == pytest.approx(10.0)
    assert bad['U/rel']['reading'] == 'harm shown' and not bad['U/rel']['noninferior']
    nz = P.guard(R, 'noisy', 'B', 'W', 'top', list(P2_SETS))['U/rel']             # worse by 3% at the point, interval includes 0: not gating
    assert nz['worse_pct'][0] == pytest.approx(3.0) and nz['worse_pct'][1] < 0 < nz['worse_pct'][2]
    assert nz['reading'] == 'harm not excluded' and nz['verdict'] == 'PASS' and not nz['noninferior']
    sl = P.guard(R, 'slight', 'B', 'W', 'top', list(P2_SETS))                     # worse by 1%, shown (interval [1, 1]) but below the bound
    assert sl['verdict'] == 'PASS' and sl['U/rel']['worse_pct'][1] > 0 and sl['U/rel']['noninferior']
    assert bad['K/e']['verdict'] == 'PASS' and bad['U/d1']['verdict'] == 'PASS'
    two = P.guard(R, 'same+worse', 'B', 'W', 'top', list(P2_SETS))                  # seeds averaged: +5%, still a failure; each seed reported
    assert two['U/rel']['worse_pct'][0] == pytest.approx(5.0) and two['U/rel']['by_seed']['worse'][0] == pytest.approx(10.0) and two['verdict'] == 'FAIL'
    d0 = P.drift(R, 'same', 'B', 'W', 'top', ['U', 'K'], list(P2_SETS))
    assert d0['gate'] and d0['U/e']['median'] == 0.0 and d0['K/e']['photos'] == 400 and d0['U/e']['zero_share'] == 1.0
    d1 = P.drift(R, 'shift', 'B', 'W', 'top', ['U', 'K'], list(P2_SETS))
    assert not d1['gate'] and d1['U/e']['median'] == pytest.approx(0.002)


def test_p2_identity(tmp_path):
    """P2 review F1 (lead): P2(a)'s weights are the initial weights within bf16 resolution, |d| <= 2^-8 max(|theta0|, 1e-6), for the raw
    weights and the EMA shadow; a larger change, a missing tensor or an EMA-only export are read as such."""
    import p2_identity as I
    g = torch.Generator().manual_seed(0)
    init = {'a.weight': torch.randn(8, 4, generator=g), 'a.bias': torch.zeros(8), 'n': torch.tensor(3)}
    torch.save({'model': init, 'model_config': {}}, tmp_path / 'init.pt')
    near = {k: (v + v.abs() * 2 ** -10 if v.is_floating_point() else v) for k, v in init.items()}
    shadow = {k: v.float() for k, v in init.items()}
    torch.save({'model': near, 'ema': {'decay': 0.999, 'shadow': shadow}, 'step': 500}, tmp_path / 'ok.pt')
    assert I.main(3, 'p2_identity.py', str(tmp_path / 'ok.pt'), str(tmp_path / 'init.pt'), f'--out={tmp_path / "ok.json"}') == 0
    o = json.loads((tmp_path / 'ok.json').read_text())
    assert o['pass'] and o['states']['ema']['exact_tensors'] == 3 and o['states']['model']['max_rel'] == pytest.approx(2 ** -10, rel=1e-3)
    far = dict(near, **{'a.bias': torch.full((8,), 1e-6)})                      # a weight at 0 moved by 1e-6 > 2^-8 * 1e-6
    torch.save({'model': far, 'ema': {'shadow': shadow}}, tmp_path / 'far.pt')
    assert I.main(3, 'p2_identity.py', str(tmp_path / 'far.pt'), str(tmp_path / 'init.pt')) == 1
    torch.save({'model': {k: v for k, v in near.items() if k != 'n'}, 'ema': {'shadow': shadow}}, tmp_path / 'miss.pt')
    assert I.main(3, 'p2_identity.py', str(tmp_path / 'miss.pt'), str(tmp_path / 'init.pt')) == 1
    torch.save({'model': {'module.' + k: v for k, v in shadow.items()}, 'ema': True, 'model_config': {}}, tmp_path / 'ema_model.pt')
    assert I.main(3, 'p2_identity.py', str(tmp_path / 'ema_model.pt'), str(tmp_path / 'init.pt'), f'--out={tmp_path / "e.json"}') == 0
    assert list(json.loads((tmp_path / 'e.json').read_text())['states']) == ['ema']


def test_p2_offset_on_the_trainer_pool(tmp_path):
    """P2 review F2 (lead): k = median over the trainer's own pool of o_i = median over pixels valid in both labels of (logd_L - logd_B); the
    pool (and its digest) is StudentData's, so the dev exclusions and dev_holdout apply; values checked against ShardReader.load."""
    import p2_offset as O
    root = tmp_path / 'shards'
    T.write_synthetic(root, n=16)
    cfg = _pool_cfg(root, pool_teachers=['t_a', 't_b'])
    cfg['data']['sources'] = cfg['data']['sources'][:1]
    cfg['target'] = {**cfg['target'], 'mode': 'single:t_a', 'teachers': ['t_a']}
    res = O.offsets(cfg, 't_a', 't_b')
    data = T.StudentData(cfg, None)
    assert res['digest'] == data.digest() and res['keys'] == data.items[0] and res['pool'] == 14 and not res['skipped']   # 2 dev_holdout photos out
    for key, o in zip(res['keys'], res['o']):
        lab = data.readers[0].load(key, ['t_a_U', 't_b_U'])['labels']
        m = lab['t_a_U']['valid'] & lab['t_b_U']['valid']
        assert o == pytest.approx(float(np.median(lab['t_a_U']['logd'][m].astype(np.float64) - lab['t_b_U']['logd'][m])), abs=1e-6)
    s = O.summary(res, 't_a', 't_b', 'U', str(HERE / 'configs' / 'p2b_vitl_to_vitb.json'))
    assert s['k'] == pytest.approx(float(np.median(res['o']))) and s['photos'] == 14 and s['pool_digest'] == data.digest()
    assert O.offsets(cfg, 't_a', 't_b', min_px=10 ** 9)['skipped'] == {'too_few_common_pixels': 14}


def test_p2_chain_step1_and_final_readouts(tmp_path, monkeypatch):
    """p2_chain.py (the P2 waiter): the step-1 gate (labels, k, preflight, PC2-PC4) and the final readout ((a), (b1), (b2), (b)) on synthetic
    evaluate.py records of the seven ranking sets, the cluster calls replaced by canned answers. L = 0.6 (e_B + k), S = 0.7 (e_B + k) per seed:
    the residual closure is .75; p2a_s0 and the parity arm equal vitb_init (drift 0); the students' other marks equal B's (no harm)."""
    import p2_chain as C
    res = tmp_path / 'res'
    for name, val in (('RES', res), ('CH', res / 'chain'), ('STATE', res / 'chain' / 'state.json'), ('MD', tmp_path / 'P2_RESULT.md')):
        monkeypatch.setattr(C, name, val)
    (res / 'chain' / 'preflight').mkdir(parents=True)
    sets = C.SETS.split(',')
    g = np.random.default_rng(3)
    k = -0.1
    rows = []
    for s in sets:
        for p in range(12):
            for i in range(4):
                rows.append((s, f'{s}_p{p}', f'{s}_{p}_{i}', 0.15 + 0.05 * g.standard_normal() + 0.08 * g.standard_normal()))
    with open(res / 'records.jsonl', 'w') as fh:
        for j, (s, place, pid, e) in enumerate(rows):
            m = dict(rel=0.1 + 0.5 * abs(e), al=0.05 + 0.01 * (j % 7), d1=0.9 - 0.3 * abs(e))
            arms = {'vitb_init': e, 'moge2': 0.6 * (e + k), 'p2b_s0': 0.7 * (e + k), 'p2b_s1': 0.7 * (e + k)}
            if j % 20 == 0:
                arms |= {'moge2_vitb_parity': e, 'p2a_s0': e}
            for arm, v in arms.items():
                for cam in ('U', 'K'):
                    if (cam == 'K' and (s == 'InSpaceType' or arm == 'moge2')):
                        continue
                    extra = m if arm != 'moge2' else dict(rel=m['rel'], al=m['al'], d1=m['d1'])
                    fh.write(json.dumps(dict(model=arm, set=s, id=pid, frame='W', level='top', cam=cam, place=place, n=100, n_truth=100,
                                             e=float(v)) | extra) + '\n')
    (res / 'k_offset.json').write_text(json.dumps(dict(k=k, photos=25000, pool=25000, pool_digest='d' * 64, skipped={}, mean=k, sd=.05,
                                                       quantiles_5_25_50_75_95=[k] * 5, config_sha256='c', seconds=1.0)))
    (res / 'chain' / 'preflight' / 'summary.json').write_text(json.dumps([dict(option='online', B=2, views_per_s=2.6, worst_mem_gb=17.0, run_mem_gb=15.0)]))
    ident = {'pass': True, 'step': 500, 'states': {x: dict(max_abs=0.0, max_rel=0.0, max_rel_in_tol=0.0, worst=None, over=0, exact_tensors=3, tensors=3,
                                                          **{'pass': True}) for x in ('model', 'ema')}}
    for run in ('p2a_s0', 'p2b_s0', 'p2b_s1'):
        d = res / 'runs' / run
        d.mkdir(parents=True)
        (d / 'run_info.json').write_text(json.dumps(dict(pool_digest='d' * 64, world=2, code={})))
        (d / 'metrics.jsonl').write_text('\n'.join(json.dumps({'skipped': 0.0, 'online/zero_weight_frac': 0.0, 'online/stored_frac': 0.0}) for _ in range(5)))
        (d / 'events.jsonl').write_text(json.dumps({'event': 'done'}) + '\n')
        if run == 'p2a_s0':
            (d / 'identity.json').write_text(json.dumps(ident))
    jobs = {n: 100 + i for i, (n, *_) in enumerate(C.JOBS)}
    (res / 'chain' / 'state.json').write_text(json.dumps({'jobs': jobs, 'gates': {'k_started': 'x'}}))
    ch = C.Chain(dry=False)
    ch.st = {n: dict(state='COMPLETED', exit='0:0', elapsed=1800, gpus=gp, limit_min=75, held=False) for n, _, gp, _ in C.JOBS}

    def remote(host, cmd, timeout=600):
        if 'for t in moge2_U' in cmd:
            return 0, 'moge2_U 40 0\nmoge2_vitb_U 40 0\nJOBS 0\n', ''
        if 'k_offset.exit' in cmd:
            return 0, '0\nk = -0.1\n', ''
        if 'p2_identity.py' in cmd:
            return 0, 'PC5_EXIT 1\n', ''
        return 0, '', ''
    monkeypatch.setattr(ch, 'remote', remote)
    monkeypatch.setattr(ch, 'fetch', lambda remote_dir, globs, local: sorted(p.name for p in Path(local).glob('*')))
    ch.step1()
    t = ch.s['step1']
    assert ch.s['gates'].get('step1') and t['readable'] and t['pc4'] and t['raw_word'] == 'ahead' and ch.s['k']['k'] == k
    assert ch.s['proj']['J1'] == pytest.approx(16000 / (2.6 * 0.93) / 3600 + 0.1, abs=1e-3) and ch.s['proj']['EVB0'] == 0.5
    for n in ('J1', 'J2', 'J3'):
        ch.run_check(n)
    assert ch.s['gates'].get('identity') and ch.s['gates'].get('run_J3')
    assert ch.final()
    m = ch.s['marks']
    assert (m['a'], m['b1'], m['b2'], m['b']) == ('PASS', 'PASS', 'PASS', 'PASS'), m
    assert m['closure']['residual']['f'][0] == pytest.approx(0.75, abs=1e-9) and m['drift']['K']['median'] == 0.0
    ch.save()
    md = (tmp_path / 'P2_RESULT.md').read_text()
    assert '**(b) as a whole:** PASS' in md and 'PC4' in md


def test_p2_chain_demand_rehold_and_login_exit(tmp_path, monkeypatch):
    """p2_chain.py: (1) the peak GPU demand of our other jobs reads the 2026-12-30 X38a resubmission (2-task dev array -> validity -> four
    parallel fit lanes -> dev) as 4, not as the 2 startable GPUs; (2) a released, unstarted P2 job is held again when X38a + P2 could exceed
    4 GPUs, a running one never; (3) the waiter exits 4 after three consecutive NOT LOGGED IN polls instead of spinning."""
    import p2_chain as C
    pend = [('2152585_0', 1, '(null)', 'Resources'), ('2152585_1', 1, '(null)', 'Priority'),
            ('2152586', 1, 'afterok:2152585_*(unfulfilled)', 'Dependency')]
    lanes = [(2152587, 2152588, 2152589), (2152590, 2152591, 2152593), (2152594, 2152595, 2152596), (2152597,)]
    for lane in lanes:
        prev = 2152586
        for j in lane:
            pend.append((str(j), 1, f'after{"ok" if prev == 2152586 else "any"}:{prev}(unfulfilled)', 'Dependency'))
            prev = j
    pend.append(('2152598', 1, ','.join(f'afterok:{j}(unfulfilled)' for lane in lanes for j in lane), 'Dependency'))
    pend += [('2134922', 2, '(null)', 'Resources'), ('2134923', 1, '(null)', 'JobHeldUser')]
    peak, levels = C.demand({}, pend, {'2134922', '2134923'})
    assert peak == 4 and levels == {0: 2, 1: 1, 2: 4, 3: 3, 4: 3, 5: 1}, levels
    assert C.demand({'2152587': 1, '2152590': 1, '2152594': 1}, [p for p in pend if p[0] in ('2152588', '2152591', '2152595', '2152598')],
                    set())[0] == 3
    assert C.demand({}, [('9_0', 1, '(null)', 'JobHeldUser')], set()) == (0, {})

    res = tmp_path / 'res'
    for name, val in (('RES', res), ('CH', res / 'chain'), ('STATE', res / 'chain' / 'state.json'), ('MD', tmp_path / 'P2_RESULT.md')):
        monkeypatch.setattr(C, name, val)
    (res / 'chain').mkdir(parents=True)
    jobs = {n: 100 + i for i, (n, *_) in enumerate(C.JOBS)}
    (res / 'chain' / 'state.json').write_text(json.dumps({'jobs': jobs, 'released': ['E1', 'J3']}))
    ch = C.Chain(dry=False)
    ch.st = {n: dict(state='COMPLETED', exit='0:0', sq_state=None, held=False, reason=None) for n, *_ in C.JOBS}
    ch.st['J3'] = dict(state='PENDING', sq_state='PENDING', held=False, reason='Resources')
    ch.demand, calls = 4, []
    monkeypatch.setattr(ch, 'remote', lambda host, cmd, timeout=600: calls.append(cmd) or (0, 'HELD\n', ''))
    ch.rehold()
    assert calls == ['scontrol hold 106 && echo HELD'] and 'J3' not in ch.s['released'] and ch.st['J3']['held']
    assert ch.can_release('J3')[1].startswith('gate')
    ch.s['gates']['run_J2'] = 'x'
    assert ch.can_release('J3')[1].startswith('our GPUs')
    ch.demand = 2
    assert ch.can_release('J3')[0]
    ch.demand, ch.maxours = 4, 6                                         # lead ruling 2026-12-30: 6 while X38a runs
    assert ch.can_release('J3')[0]
    assert C.our_cap([['1', 'x38a_dev', 'PENDING', 'Resources', '1'], ['2', 'x38_p2b1', 'PENDING', 'JobHeldUser', '1']]) == 6
    assert C.our_cap([['1', 'x38a_fit', 'PENDING', 'JobHeldUser', '1'], ['2', 'ng_label_x', 'RUNNING', 'None', '1']]) == 4
    assert C.our_cap([['1', 'x38a_fit', 'PENDING', 'Dependency', '1']]) == 6 and C.our_cap([]) == 4
    ch.maxours = 4
    calls.clear()
    ch.st['J3'] = dict(state='RUNNING', sq_state='RUNNING', held=False, reason='None')
    ch.s['released'].append('J3')
    ch.demand = 4
    ch.rehold()
    assert calls == []

    monkeypatch.setattr(C, 'rr', lambda host, cmd, timeout=600: (2, '', "ilab: NOT LOGGED IN. The owner must run 'ilab login' in their own terminal.\n"))
    monkeypatch.setattr(C.time, 'sleep', lambda t: None)
    assert C.main(2, 'p2_chain.py', '--poll=0') == 4
    s = json.loads((res / 'chain' / 'state.json').read_text())
    assert s['paused'].startswith('iLab login expired') and sum('NOT LOGGED IN (' in e for e in s['events']) == 3
    assert 'PAUSED' in (tmp_path / 'P2_RESULT.md').read_text()
