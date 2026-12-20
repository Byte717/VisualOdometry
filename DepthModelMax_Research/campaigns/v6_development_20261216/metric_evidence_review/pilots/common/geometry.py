"""DEPLOYMENT geometry helpers for gravity-aligned object extents (NumPy). No ground truth, no true intrinsics (scanned by tests/test_no_gt_leak.py).

Frame: camera x right, y DOWN, z forward. `down` = unit direction of gravity in the camera frame; `up = -down`. Heights are coordinates along `up`.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion

QUANTILE_COVERAGE_UNIFORM = 0.96       # extent covered by the [2 %, 98 %] quantile range of uniformly distributed points; to be CALIBRATED on training families


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError('zero vector')
    return v / n


def fit_plane_ransac(P, thresh_rel=0.02, iters=300, seed=0):
    """Plane n.x + d = 0 through the largest consensus of P (N,3); threshold is relative to the median |z|. Returns (n unit, d, inlier_fraction)."""
    P = np.asarray(P, float)
    P = P[np.isfinite(P).all(1)]
    if len(P) < 30:
        return None, None, 0.0
    thr = thresh_rel * float(np.median(np.abs(P[:, 2])))
    rng = np.random.default_rng(seed)
    best, bn, bd = 0, None, None
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-12:
            continue
        n = n / np.linalg.norm(n)
        d = -n @ s[0]
        k = int((np.abs(P @ n + d) < thr).sum())
        if k > best:
            best, bn, bd = k, n, d
    if bn is None:
        return None, None, 0.0
    inl = np.abs(P @ bn + bd) < thr                  # least-squares refit on inliers
    Q = P[inl]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c, full_matrices=False)[2][-1]
    return n, float(-n @ c), float(inl.mean())


def orient_up(n):
    """Orient a plane normal so that it points UP in a y-down camera frame (negative y component)."""
    n = unit(n)
    return n if n[1] <= 0 else -n


def angle_deg(a, b):
    c = float(np.clip(unit(a) @ unit(b), -1, 1))
    return float(np.degrees(np.arccos(c)))


def erode(mask, px=2):
    return binary_erosion(mask, iterations=px) if px > 0 else mask


def object_validity(mask, min_pixels=400, min_side_px=30, border=1):
    """Reasons an instance mask is rejected (empty list = valid): too small, touches the image border (truncation), too short in pixels."""
    why = []
    h, w = mask.shape
    n = int(mask.sum())
    if n < min_pixels:
        why.append('too_few_pixels')
    if n:
        r, c = np.nonzero(mask)
        if r.min() < border or c.min() < border or r.max() >= h - border or c.max() >= w - border:
            why.append('touches_border')
        if max(r.max() - r.min(), c.max() - c.min()) + 1 < min_side_px:
            why.append('too_short_in_pixels')
    return why


def axis_extent(coords, q=(0.02, 0.98), coverage=QUANTILE_COVERAGE_UNIFORM):
    """Robust 1-D extent from point coordinates along an axis: quantile range divided by the expected coverage."""
    c = np.asarray(coords, float)
    c = c[np.isfinite(c)]
    if len(c) < 20:
        return float('nan')
    lo, hi = np.quantile(c, q)
    return float((hi - lo) / coverage)


def vertical_extent(X, up, **kw):
    """Extent of points X (N,3) along `up`, plus the lowest height (for the support-contact check)."""
    h = np.asarray(X, float) @ unit(up)
    return axis_extent(h, **kw), float(np.quantile(h[np.isfinite(h)], 0.02)) if np.isfinite(h).any() else float('nan')


def horizontal_extent(X, up, **kw):
    """Extent along the dominant horizontal principal axis (plane orthogonal to `up`)."""
    up = unit(up)
    X = np.asarray(X, float)
    X = X[np.isfinite(X).all(1)]
    Y = X - np.outer(X @ up, up)
    c = Y.mean(0)
    ax = np.linalg.svd(Y - c, full_matrices=False)[2][0]
    return axis_extent((Y - c) @ ax, **kw)


def floor_up_from_depth(depth, focal, lower_frac=0.35, min_inlier_frac=0.4, max_tilt_deg=35.0, seed=0):
    """DEPLOYMENT fallback gravity when no calibrator output exists: RANSAC plane through the back-projected points of the lowest `lower_frac` rows of a planar-depth map;
    accepted only if the plane is dominant and its up-normal is within `max_tilt_deg` of the image up axis. Returns (up unit vector or None, inlier fraction)."""
    from .resolve import backproject
    d = np.where(np.isfinite(depth) & (depth > 0), depth, 0.0).astype(np.float64)
    h = d.shape[0]
    P = backproject(d, focal)[int((1 - lower_frac) * h):]
    P = P[d[int((1 - lower_frac) * h):] > 0][::5]
    n, _, frac = fit_plane_ransac(P, thresh_rel=0.02, iters=200, seed=seed)
    if n is None or frac < min_inlier_frac:
        return None, frac
    up = orient_up(n)
    return (up, frac) if angle_deg(up, [0.0, -1.0, 0.0]) <= max_tilt_deg else (None, frac)


def erosion_margin(z_median, focal_px, erode_px):
    """Metric length lost when an instance mask is eroded by `erode_px` pixels on every side: one pixel subtends z / f_px at depth z, and both ends of an extent lose `erode_px` pixels.
    Added back to extents measured from an eroded mask (otherwise every extent is biased short by about 2*erode_px / extent_in_pixels)."""
    return 2.0 * erode_px * float(z_median) / float(focal_px)
