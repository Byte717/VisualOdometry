"""Reference (NumPy) re-solve of the depth shift of an affine-invariant point map at a FORCED focal, plus back-projection and the focal elasticity.

This mirrors what the V6 foundation wrapper does at runtime (`foundations.solve(points, mask, focal)` = MoGe `recover_focal_shift(..., focal=f)`), but is
self-contained so that the pilot geometry (elasticity, extents) can be unit-tested on synthetic scenes without any model. It is a REFERENCE: the runtime scripts
call the V6 solver, and `smoke/` contains the parity check between the two (not yet run).

Conventions (MoGe): normalised view plane uv = (pixel - size/2) / (0.5 * diagonal); focal is normalised the same way (f_norm); camera frame x right, y down, z forward.
A predicted point map P = (x, y, z) is affine-invariant: depth = s * (z + t) with unknown shift t, and projection obeys f * x / (z + t) = u, f * y / (z + t) = v.
Nothing here reads ground truth or ground-truth intrinsics: `focal` is whatever the caller passes (a predicted focal in deployment).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def uv_grid(h, w):
    diag = np.hypot(h, w)
    v, u = np.meshgrid((np.arange(h) + 0.5 - h / 2) / (0.5 * diag), (np.arange(w) + 0.5 - w / 2) / (0.5 * diag), indexing='ij')
    return u, v


def solve_shift(points, mask, focal, max_points=20000, huber=0.02, seed=0):
    """Shift t minimising a Huber reprojection loss of f * (x, y) / (z + t) against uv over `mask`. points (H,W,3); returns float (NaN if infeasible)."""
    h, w = mask.shape
    u, v = uv_grid(h, w)
    idx = np.flatnonzero(mask.ravel() & np.isfinite(points).all(-1).ravel())
    if len(idx) < 50:
        return float('nan')
    if len(idx) > max_points:
        idx = np.random.default_rng(seed).choice(idx, max_points, replace=False)
    P = points.reshape(-1, 3)[idx].astype(np.float64)
    U, V = u.ravel()[idx], v.ravel()[idx]
    zmin = P[:, 2].min()

    def loss(t):
        zt = P[:, 2] + t
        r = np.concatenate([focal * P[:, 0] / zt - U, focal * P[:, 1] / zt - V])
        a = np.abs(r)
        return float(np.where(a <= huber, 0.5 * a * a, huber * (a - 0.5 * huber)).sum())

    lo = -zmin + 1e-3
    hi = lo + 20.0 * max(1.0, float(np.ptp(P[:, 2])) + abs(zmin))
    # coarse scan then bounded refinement (the loss is not convex over the whole range)
    grid = lo + (hi - lo) * np.linspace(0, 1, 400) ** 3
    best = grid[int(np.argmin([loss(t) for t in grid]))]
    step = (hi - lo) / 50
    res = minimize_scalar(loss, bounds=(max(lo, best - step), min(hi, best + step)), method='bounded', options={'xatol': 1e-9})
    return float(res.x)


def planar_depth(points, mask, focal, scale=1.0, **kw):
    """Planar metric depth map scale * (z + t) with t re-solved at `focal`; NaN where invalid/non-positive. Returns (depth, t)."""
    t = solve_shift(points, mask, focal, **kw)
    if not np.isfinite(t):
        return np.full(mask.shape, np.nan), t
    z = (points[..., 2] + t) * scale
    return np.where(mask & (z > 0), z, np.nan), t


def log_median_depth(depth):
    d = depth[np.isfinite(depth) & (depth > 0)]
    return float(np.median(np.log(d))) if len(d) else float('nan')


def elasticity(points, mask, focal, h=0.03, **kw):
    """eps = d log(median depth) / d delta, delta = log focal, by central finite difference of the re-solved depth (no network pass, no GT)."""
    up, _ = planar_depth(points, mask, focal * np.exp(h), **kw)
    dn, _ = planar_depth(points, mask, focal * np.exp(-h), **kw)
    return (log_median_depth(up) - log_median_depth(dn)) / (2 * h)


def backproject(depth, focal):
    """Camera-frame points (H,W,3) from planar depth and a normalised focal (principal point at the image centre, fx = fy)."""
    h, w = depth.shape
    u, v = uv_grid(h, w)
    return np.stack([u / focal * depth, v / focal * depth, depth], -1)
