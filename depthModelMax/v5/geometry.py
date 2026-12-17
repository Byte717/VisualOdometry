"""Feasibility-constrained focal/shift recovery (additive repair candidate for `moge.utils.geometry_torch.recover_focal_shift`).

The MoGe solver minimises J(t, f) = sum_i || f * xy_i / (z_i + t) - uv_i ||^2 with scipy's Levenberg-Marquardt, starting at
t = 0 and with no constraint z_i + t > 0. D003 (synthetic and real) shows what this does wrong:
  * If z_i <= 0 for some points at t = 0 (affine shift larger than the near depth) the initial residuals are non-finite or
    LM lands in the spurious basin f -> 0, t -> small, leaving many pixels with z + t <= 0 (the "negative focal / nonpositive
    depth" signature recorded in the V5 recovery).
  * With a known focal it has the same start-point sensitivity.
For fixed t the optimal focal is closed-form, f*(t) = sum(p . uv) / sum(p . p) with p = xy / (z + t), so the problem is
one-dimensional. When the objective has a flat valley (degenerate geometry), the smallest-|shift| point of the valley is returned. We solve it globally over the FEASIBLE interval (z_i + t > eps for at least `inlier` of the points) by a dense
log-spaced scan followed by bounded Brent refinement, and reject non-positive focal solutions. This is a different feasible
set, not a clamp: infeasible shifts are never evaluated.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _objective(xy, z, uv, shifts, focal=None, inlier=0.95, eps=1e-4):
    """Vectorised J over a vector of candidate shifts. Returns (J, f*, feasible) each (S,)."""
    d = z[None, :] + shifts[:, None]                                  # (S, N)
    ok = d > eps
    feasible = ok.mean(1) >= inlier
    d = np.where(ok, d, 1.0)
    p = xy[None] / d[..., None]                                        # (S, N, 2)
    w = ok[..., None].astype(np.float64)
    num = (p * uv[None] * w).sum((1, 2))
    den = (p * p * w).sum((1, 2))
    f = np.full(len(shifts), focal) if focal is not None else num / np.maximum(den, 1e-30)
    err = ((f[:, None, None] * p - uv[None]) ** 2 * w).sum((1, 2)) / np.maximum(w.sum((1, 2)), 1.0)
    bad = ~feasible | (f <= 0)
    return np.where(bad, np.inf, err), f, feasible


def solve(uv, xyz, focal=None, inlier=0.95, eps=1e-4, grid=600):
    from scipy.optimize import minimize_scalar
    uv = uv.reshape(-1, 2).astype(np.float64)
    xy = xyz[..., :2].reshape(-1, 2).astype(np.float64)
    z = xyz[..., 2].reshape(-1).astype(np.float64)
    lo_q = np.quantile(z, 1 - inlier)
    s_lo = -lo_q + eps * 10
    span = max(float(np.ptp(z)), float(np.median(np.abs(z))), 1e-3)
    offsets = np.concatenate([[0.0], np.geomspace(1e-4 * span, 1e3 * span, grid)])
    shifts = s_lo + offsets
    J, f, feas = _objective(xy, z, uv, shifts, focal, inlier, eps)
    if not np.isfinite(J).any():
        return None
    i = int(np.nanargmin(J))
    near = np.isfinite(J) & (J <= J[i] * (1 + 1e-4) + 1e-12)
    if near.sum() > 3:      # flat valley (e.g. fronto-parallel plane): f and t are not identifiable; keep the network's own shift
        k = np.flatnonzero(near)
        j = int(k[np.argmin(np.abs(shifts[k]))])
        return float(shifts[j]), float(f[j])
    a = shifts[max(i - 1, 0)]
    b = shifts[min(i + 1, len(shifts) - 1)]
    res = minimize_scalar(lambda s: _objective(xy, z, uv, np.array([s]), focal, inlier, eps)[0][0],
                          bounds=(a, b), method='bounded', options={'xatol': 1e-9 * max(1.0, abs(a))})
    s = float(res.x)
    Jr, fr, _ = _objective(xy, z, uv, np.array([s]), focal, inlier, eps)
    if not np.isfinite(Jr[0]) or Jr[0] > J[i]:
        s, fr = float(shifts[i]), np.array([f[i]])
    return s, float(fr[0])


def recover_focal_shift_robust(points, mask=None, focal=None, downsample_size=(64, 64), inlier=0.95):
    """Drop-in for `recover_focal_shift`: points (B,H,W,3), mask (B,H,W) bool, focal (B,) or None -> (focal (B,), shift (B,)).
    Falls back to the MoGe value (focal 1, shift 0) only when fewer than two points are available, as the original does.
    Returns NaN for an image with no feasible solution so that callers must handle it explicitly."""
    from moge.utils.geometry_torch import normalized_view_plane_uv
    shape = points.shape
    height, width = shape[-3], shape[-2]
    points = points.reshape(-1, *shape[-3:])
    mask = None if mask is None else mask.reshape(-1, *shape[-3:-1])
    focal_in = None if focal is None else focal.reshape(-1)
    uv = normalized_view_plane_uv(width, height, dtype=points.dtype, device=points.device)
    pts_lr = F.interpolate(points.permute(0, 3, 1, 2), downsample_size, mode='nearest').permute(0, 2, 3, 1)
    uv_lr = F.interpolate(uv.unsqueeze(0).permute(0, 3, 1, 2), downsample_size, mode='nearest').squeeze(0).permute(1, 2, 0)
    mask_lr = None if mask is None else F.interpolate(mask.float().unsqueeze(1), downsample_size, mode='nearest').squeeze(1) > 0
    shifts, focals = [], []
    for i in range(points.shape[0]):
        p = pts_lr[i].detach().cpu().numpy()
        u = uv_lr.cpu().numpy()
        if mask_lr is not None:
            m = mask_lr[i].cpu().numpy()
            p, u = p[m], u[m]
        if u.reshape(-1, 2).shape[0] < 2:
            shifts.append(0.0), focals.append(1.0)
            continue
        sol = solve(u, p, None if focal_in is None else float(focal_in[i]), inlier)
        if sol is None:
            shifts.append(float('nan')), focals.append(float('nan') if focal_in is None else float(focal_in[i]))
        else:
            shifts.append(sol[0]), focals.append(sol[1])
    dtype, device = points.dtype, points.device
    f = torch.tensor(focals, dtype=dtype, device=device).reshape(shape[:-3])
    t = torch.tensor(shifts, dtype=dtype, device=device).reshape(shape[:-3])
    return f, t
