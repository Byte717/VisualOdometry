"""Sampling dense maps at normalised pixel coordinates (EVALUATION side only).

The V6 cache stores 2,048 GT-valid pixel locations per view as normalised (row, col) centres: yx = ((r + .5) / h, (c + .5) / w). Those locations are chosen by
ground-truth validity, so they are an EVALUATION device: no deployment function may take them as input (enforced by tests/test_no_gt_leak.py).
"""
from __future__ import annotations

import numpy as np


def pixel_index_from_yx(yx, h, w):
    """Inverse of the cache's pick -> yx map on an (h, w) grid: flat indices."""
    r = np.rint(np.asarray(yx)[:, 0] * h - 0.5).astype(int)
    c = np.rint(np.asarray(yx)[:, 1] * w - 0.5).astype(int)
    return np.clip(r, 0, h - 1) * w + np.clip(c, 0, w - 1)


def bilinear(dense, yx):
    """Bilinear sample of dense (H,W) at normalised centres yx (N,2); NaN-propagating (a NaN neighbour makes the sample NaN)."""
    H, W = dense.shape
    r = np.asarray(yx)[:, 0] * H - 0.5
    c = np.asarray(yx)[:, 1] * W - 0.5
    r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
    fr, fc = r - r0, c - c0
    r0c, r1c = np.clip(r0, 0, H - 1), np.clip(r0 + 1, 0, H - 1)
    c0c, c1c = np.clip(c0, 0, W - 1), np.clip(c0 + 1, 0, W - 1)
    d = dense.astype(np.float64)
    return ((1 - fr) * (1 - fc) * d[r0c, c0c] + (1 - fr) * fc * d[r0c, c1c] + fr * (1 - fc) * d[r1c, c0c] + fr * fc * d[r1c, c1c])


def log_depth_at(depth, yx):
    """log of the (bilinearly sampled) depth; NaN where non-positive/NaN."""
    v = bilinear(depth, yx)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(v > 0, np.log(v), np.nan)
