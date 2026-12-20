"""Synthetic stand-ins for every model the pilots call (MOCK MODE ONLY: no torch, no weights, no network, no GPU).

Scenes: a wall, a floor plane and an upright "person" rectangle of known size, seen by a pinhole camera. The mock models see ONLY the RGB image: the scene parameters they
need (the foundation's hidden scale error, the solver's focal error, the true camera focal used to generate geometry, depth layout) are embedded losslessly in the first rows
of the image as float32 bytes (a watermark), and the person is a pure-red rectangle. Ground-truth files are never opened by a mock model. This lets the pipeline be tested
end to end (including "deployment outputs must not depend on evaluation-only data") while every model is a transparent function of the image.
Call logging: every model call appends to <mock root>/calls.jsonl, which the resume tests use to prove that completed inference is not repeated.
Failure injection: env PILOTS_MOCK_FAIL_AFTER='<kind>:<n>' raises KeyboardInterrupt (a BaseException, so no per-view handler can swallow it) at the (n+1)-th call of <kind>.
"""
from __future__ import annotations

import json
import os
import zlib

import numpy as np

from ..common import resolve as R, runtime as RT

PARAM_NAMES = ('ell', 'delta_solver', 'f_true', 'wall_z', 'obj_z', 'cam_h')
S_AFFINE, T0_AFFINE = 2.5, 0.3


# ---------------------------------------------------------------- watermark codec (lossless: float32 bytes in the first pixels of the image)
def embed(img_u8, params):
    img = img_u8.copy()
    raw = np.array([params[k] for k in PARAM_NAMES], np.float32).tobytes()
    flat = np.frombuffer(raw, np.uint8)
    pad = np.zeros(((len(flat) + 2) // 3) * 3, np.uint8)
    pad[:len(flat)] = flat
    img[0, :len(pad) // 3, :] = pad.reshape(-1, 3)
    return img


def decode(img_u8):
    n = len(PARAM_NAMES) * 4
    flat = img_u8[0, :(n + 2) // 3, :].reshape(-1)[:n].astype(np.uint8)
    return dict(zip(PARAM_NAMES, np.frombuffer(flat.tobytes(), np.float32).astype(float)))


def person_mask(img_u8):
    m = (img_u8[..., 0] > 200) & (img_u8[..., 1] < 60) & (img_u8[..., 2] < 60)
    m[0, :16] = False                                              # never the watermark row
    return m


# ---------------------------------------------------------------- scene geometry (shared by the asset builder and by the mock foundation)
def depth_layout(h, w, params, obj_mask):
    u, v = R.uv_grid(h, w)
    f, wall, cam_h = params['f_true'], params['wall_z'], params['cam_h']
    Z = np.full((h, w), wall)
    with np.errstate(divide='ignore', invalid='ignore'):
        floor = np.where(v > 1e-6, np.minimum(wall, f * cam_h / np.maximum(v, 1e-6)), wall)
    Z = np.where(v > 0, floor, Z)
    return np.where(obj_mask, params['obj_z'], Z)


def points_from_layout(Z, params):
    h, w = Z.shape
    u, v = R.uv_grid(h, w)
    f, k = params['f_true'], np.exp(-params['ell'])
    return np.stack([u / f * Z * k, v / f * Z * k, Z * k - T0_AFFINE], -1) / S_AFFINE


class Scene:
    """Test scene with optional floor; `mask` is the person. (Moved here from tests/synth.py so mock assets and tests share one implementation.)"""

    def __init__(self, h=96, w=128, f=1.1, wall_z=6.0, obj_z=3.0, obj_h=1.68, obj_w=0.5, obj_x=0.0, cam_height=1.4, ell=0.12, s=S_AFFINE, t0=T0_AFFINE, extra_depth_spread=0.0, floor=False):
        self.h, self.w, self.f, self.ell, self.s, self.t0 = h, w, f, ell, s, t0
        u, v = R.uv_grid(h, w)
        Z = np.full((h, w), wall_z) + extra_depth_spread * (u - u.min())
        if floor:
            Z = np.where(v > 1e-6, np.minimum(Z, f * cam_height / np.maximum(v, 1e-6)), Z)
        x_lo, x_hi = obj_x - obj_w / 2, obj_x + obj_w / 2
        y_top, y_bot = cam_height - obj_h, cam_height
        in_obj = (u >= f * x_lo / obj_z) & (u <= f * x_hi / obj_z) & (v >= f * y_top / obj_z) & (v <= f * y_bot / obj_z)
        Z = np.where(in_obj, obj_z, Z)
        self.mask, self.Z_true = in_obj, Z
        X, Y = u / f * Z, v / f * Z
        k = np.exp(-ell)
        self.points = np.stack([X * k, Y * k, Z * k - t0], -1) / s
        self.valid = np.ones((h, w), bool)
        self.obj_h = obj_h
        self.up = np.array([0.0, -1.0, 0.0])

    def depth(self, focal):
        return R.planar_depth(self.points, self.valid, focal, scale=self.s)[0]

    def raw(self, f_solver=None):
        return {'points': self.points, 'mask': self.valid, 'scale': self.s, 'hw': (self.h, self.w), 'f_solver': f_solver or self.f, 'f_true': self.f}


class FakeFM:
    """Same call signature and return keys as depthModelMax.v6.foundations.Foundation.metric (K may be a pixel-intrinsics tuple or None)."""

    def metric(self, raw, K=None, solver='lm', focal=None, scale_override=None):
        h, w = raw['hw']
        if focal is not None:
            f = focal
        elif K is None:
            f = raw['f_solver']
        elif isinstance(K, (tuple, list)):
            f = K[0] / (0.5 * np.hypot(h, w))
        else:
            f = raw['f_true']
        d, t = R.planar_depth(raw['points'], raw['mask'], f, scale=raw['scale'])
        return {'depth': d, 'valid_raw': np.isfinite(d), 'valid_model': np.isfinite(d), 'focal': float(f), 'shift': t, 'z': None}


# ---------------------------------------------------------------- call log / failure injection
def _log_call(kind, key):
    root = RT.mock_root()
    if root is None:
        raise RuntimeError('mock models may only be used in mock mode')
    f = root / 'calls.jsonl'
    n = 0
    if f.exists():
        n = sum(1 for l in f.read_text().splitlines() if json.loads(l)['kind'] == kind)
    spec = os.environ.get('PILOTS_MOCK_FAIL_AFTER', '')
    if spec:
        k, num = spec.split(':')
        if k == kind and n >= int(num):
            raise KeyboardInterrupt(f'injected interruption before call #{n + 1} of {kind}')
    with open(f, 'a') as fh:
        fh.write(json.dumps({'kind': kind, 'key': key}) + '\n')


def count_calls(kind=None, root=None):
    f = (root or RT.mock_root()) / 'calls.jsonl'
    if not f.exists():
        return 0
    rows = [json.loads(l) for l in f.read_text().splitlines()]
    return sum(1 for r in rows if kind is None or r['kind'] == kind)


# ---------------------------------------------------------------- mock models (functions of the image only)
FOUNDATION_BIAS = {'A.vitl': (1.0, 0.0, 1.0), 'A.vitb': (1.0, 0.02, 1.0), 'foundationgeo': (0.7, 0.03, 0.6), 'depthpro2-l': (-0.4, 0.05, 0.3)}      # (ell gain, ell offset, solver-error gain)


class MockFoundation:
    def __init__(self, name):
        self.name = name

    def raw(self, img, tokens=None):
        u8 = np.rint(np.asarray(img).transpose(1, 2, 0) * 255).astype(np.uint8)
        _log_call('foundation_raw', zlib.crc32(u8.tobytes()))
        p = decode(u8)
        g_ell, o_ell, g_sol = FOUNDATION_BIAS.get(self.name, (1.0, 0.0, 1.0))
        p = dict(p, ell=g_ell * p['ell'] + o_ell)
        h, w = u8.shape[:2]
        Z = depth_layout(h, w, p, person_mask(u8))
        return {'points': points_from_layout(Z, p), 'mask': np.ones((h, w), bool), 'scale': S_AFFINE, 'hw': (h, w), 'f_solver': p['f_true'] * np.exp(g_sol * p['delta_solver']),
                'scalefield': None}

    def metric(self, raw, K=None, solver='lm', focal=None, scale_override=None):
        h, w = raw['hw']
        f = focal if focal is not None else (K[0] / (0.5 * np.hypot(h, w)) if K is not None else raw['f_solver'])
        d, t = R.planar_depth(raw['points'], raw['mask'], f, scale=raw['scale'])
        return {'depth': d, 'valid_raw': np.isfinite(d), 'valid_model': np.isfinite(d), 'focal': float(f), 'shift': t, 'z': None}


class MockGeoCalib:
    preproc_backend, sha256, device = 'kornia', 'mock', 'cpu'

    def calibrate(self, rgb_u8):
        crc = zlib.crc32(np.ascontiguousarray(rgb_u8).tobytes())
        _log_call('geocalib', crc)
        p = decode(rgb_u8)
        rng = np.random.default_rng(crc)
        f = p['f_true'] * np.exp(rng.normal(0.0, 0.03))
        tilt = rng.normal(0, 0.01)
        g = np.array([np.sin(tilt), np.cos(tilt), 0.0])
        from ..pa import geocalib_wrapper as GW
        pitch, roll = GW.roll_pitch_from_down_vector(g)
        h, w = rgb_u8.shape[:2]
        return {'f_px_x': f * 0.5 * np.hypot(h, w), 'f_px_y': f * 0.5 * np.hypot(h, w), 'f_norm': float(f), 'hw': [h, w], 'g_cam': g.tolist(), 'pitch_up_rad': pitch, 'roll_rad': roll,
                'geocalib_roll_pitch_raw': None, 'forward_s': 0.0, 'preproc_backend': 'kornia', 'weights_sha256': 'mock', 'device': 'cpu'}


class MockDetector:
    def detect(self, rgb_u8, box_threshold=0.35, text_threshold=0.25):
        _log_call('detector', zlib.crc32(np.ascontiguousarray(rgb_u8).tobytes()))
        m = person_mask(rgb_u8)
        if m.sum() < 20:
            return []
        r, c = np.nonzero(m)
        return [{'label': 'person', 'score': 0.9, 'box_xyxy': [float(c.min()), float(r.min()), float(c.max() + 1), float(r.max() + 1)]}]


class MockSegmenter:
    def segment(self, rgb_u8, boxes_xyxy):
        _log_call('segmenter', zlib.crc32(np.ascontiguousarray(rgb_u8).tobytes()))
        if not boxes_xyxy:
            return np.zeros((0, *rgb_u8.shape[:2]), bool)
        m = person_mask(rgb_u8)
        out = []
        for b in boxes_xyxy:
            x0, y0, x1, y1 = [int(round(v)) for v in b]
            mm = np.zeros_like(m)
            mm[y0:y1, x0:x1] = m[y0:y1, x0:x1]
            out.append(mm)
        return np.stack(out)


def mock_feed(rgb_u8, K):
    """Mock of V6 cache.feed: identity (no resize). Returns a (3,H,W) float32 array in [0,1] and the intrinsics unchanged."""
    return rgb_u8.astype(np.float32).transpose(2, 0, 1) / 255.0, tuple(K)
