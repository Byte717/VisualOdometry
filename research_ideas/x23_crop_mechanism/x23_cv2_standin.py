"""X23, local tests only: a small numpy stand-in for the few OpenCV calls that the pinned MoGe loader and depth_guard make.
The Mac's ~/.venvs/orin has no cv2. install() puts this module in sys.modules['cv2'] ONLY if the real cv2 cannot be imported.
It is never used on the cluster: x23_run.py refuses a real run (not --dry-run) when the stand-in is active.
Covered: remap (INTER_LINEAR, INTER_NEAREST; border constant 0), resize (INTER_NEAREST, INTER_LINEAR, INTER_AREA as linear),
imread/IMREAD_* names (raise if called). Results are close to OpenCV, not bit-identical (OpenCV's uint8 bilinear uses 5-bit weights)."""
import sys
import types

import numpy as np

INTER_NEAREST, INTER_LINEAR, INTER_CUBIC, INTER_AREA, INTER_LANCZOS4 = 0, 1, 2, 3, 4
BORDER_CONSTANT, BORDER_REPLICATE = 0, 1
IMREAD_UNCHANGED, IMREAD_GRAYSCALE, IMREAD_COLOR = -1, 0, 1
STANDIN = True


def _sample(img, x, y, interpolation):
    a = np.asarray(img); H, W = a.shape[:2]; f = a.astype(np.float64)
    if interpolation == INTER_NEAREST:
        xi, yi = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64); ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        out = np.zeros(x.shape + a.shape[2:], np.float64); out[ok] = f[yi[ok], xi[ok]]
    else:
        x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64); fx, fy = x - x0, y - y0; out = np.zeros(x.shape + a.shape[2:], np.float64)
        for dy, wy in ((0, 1 - fy), (1, fy)):
            for dx, wx in ((0, 1 - fx), (1, fx)):
                xi, yi = x0 + dx, y0 + dy; ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H); w = (wx * wy)[ok]
                out[ok] += f[yi[ok], xi[ok]] * (w[:, None] if a.ndim == 3 else w)
    if np.issubdtype(a.dtype, np.integer):
        info = np.iinfo(a.dtype); out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(a.dtype)


def remap(src, map1, map2, interpolation, borderMode=BORDER_CONSTANT, borderValue=0):
    assert borderMode == BORDER_CONSTANT and borderValue == 0
    return _sample(src, np.asarray(map1, np.float64), np.asarray(map2, np.float64), interpolation)


def resize(src, dsize, fx=None, fy=None, interpolation=INTER_LINEAR):
    a = np.asarray(src); H, W = a.shape[:2]; w, h = int(dsize[0]), int(dsize[1])
    if (h, w) == (H, W):
        return a.copy()
    if interpolation == INTER_NEAREST:
        yi, xi = np.floor(np.arange(h) * H / h).astype(np.int64), np.floor(np.arange(w) * W / w).astype(np.int64)
        return a[yi][:, xi].copy()
    y, x = np.meshgrid((np.arange(h) + .5) * H / h - .5, (np.arange(w) + .5) * W / w - .5, indexing='ij')
    return _sample(a, np.clip(x, 0, W - 1), np.clip(y, 0, H - 1), interpolation)


def imread(*a, **k):
    raise RuntimeError('x23_cv2_standin: imread is not available in the stand-in')


def install():
    """Use the real OpenCV if it imports; otherwise put this stand-in in its place. Returns True if the stand-in is active."""
    try:
        import cv2  # noqa: F401
        return bool(getattr(sys.modules['cv2'], 'STANDIN', False))
    except ImportError:
        m = types.ModuleType('cv2'); me = sys.modules[__name__]
        for k in ('INTER_NEAREST', 'INTER_LINEAR', 'INTER_CUBIC', 'INTER_AREA', 'INTER_LANCZOS4', 'BORDER_CONSTANT', 'BORDER_REPLICATE', 'IMREAD_UNCHANGED', 'IMREAD_GRAYSCALE', 'IMREAD_COLOR', 'STANDIN', 'remap', 'resize', 'imread'):
            setattr(m, k, getattr(me, k))
        m.__version__ = 'x23-standin'; sys.modules['cv2'] = m
        return True
