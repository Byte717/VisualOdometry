"""Metric reprojection between calibrated pinhole views (torch; CPU or MPS; differentiable w.r.t. depth).

Conventions (fixed for the whole module; every function is unit-tested against them):
  * camera frame: x right, y down, z forward (optical axis); depth = planar z (NOT ray length).
  * intrinsics K = (fx, fy, cx, cy) in PIXEL-CENTRE coordinates: the centre of pixel (row r, col c) is (u, v) = (c, r); the image spans [-0.5, W-0.5] x [-0.5, H-0.5].
    (COLMAP/ETH3D use corner coordinates, u_corner = u_centre + 0.5: convert with `colmap_K_to_centre`.)
  * pose T_wc (4x4): X_world = R X_cam + t  ("world <- camera"); relative pose T_ba = inv(T_wc_b) @ T_wc_a maps points of camera a into camera b.
  * units: metres. A global scale of scene AND translation leaves every image unchanged (see `scale_ambiguity_residual`): metric information in a pair exists only through |t|.
"""
from __future__ import annotations

import math

import torch


def colmap_K_to_centre(K):
    fx, fy, cx, cy = K
    return (fx, fy, cx - 0.5, cy - 0.5)


def pixel_grid(h, w, device=None, dtype=torch.float32):
    v, u = torch.meshgrid(torch.arange(h, device=device, dtype=dtype), torch.arange(w, device=device, dtype=dtype), indexing='ij')
    return u, v


def unproject(depth, K):
    """depth (H,W) planar z -> points (H,W,3) in the camera frame."""
    fx, fy, cx, cy = K
    h, w = depth.shape
    u, v = pixel_grid(h, w, depth.device, depth.dtype)
    return torch.stack([(u - cx) / fx * depth, (v - cy) / fy * depth, depth], -1)


def project(P, K):
    """points (...,3) -> (u, v, z) pixel-centre coordinates and planar depth."""
    fx, fy, cx, cy = K
    z = P[..., 2]
    zs = torch.where(z.abs() < 1e-9, torch.full_like(z, 1e-9), z)
    return fx * P[..., 0] / zs + cx, fy * P[..., 1] / zs + cy, z


def transform(P, T):
    return P @ T[:3, :3].transpose(-1, -2) + T[:3, 3]


def inv_pose(T):
    R, t = T[:3, :3], T[:3, 3]
    out = torch.eye(4, dtype=T.dtype, device=T.device)
    out[:3, :3] = R.transpose(0, 1)
    out[:3, 3] = -R.transpose(0, 1) @ t
    return out


def rel_pose(T_wc_a, T_wc_b):
    """T_ba: camera-a points -> camera-b points."""
    return inv_pose(T_wc_b) @ T_wc_a


def quat_to_R(q):
    """Hamilton quaternion (w, x, y, z) -> 3x3 rotation (normalised)."""
    q = torch.as_tensor(q, dtype=torch.float64)
    q = q / q.norm()
    w, x, y, z = q.tolist()
    return torch.tensor([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], dtype=torch.float64)


def make_pose(R, t, dtype=torch.float64):
    T = torch.eye(4, dtype=dtype)
    T[:3, :3] = torch.as_tensor(R, dtype=dtype)
    T[:3, 3] = torch.as_tensor(t, dtype=dtype)
    return T


def reproject(depth_a, K_a, K_b, T_ba, hw_b, valid_a=None):
    """Every valid pixel of view a -> view b. Returns dict of (H_a,W_a) tensors: u_b, v_b (pixel-centre coords), z_b (expected planar depth in b),
    inside (projects into b's image rectangle and z_b > 0), valid (valid_a & inside)."""
    P = transform(unproject(depth_a, K_a), T_ba.to(depth_a.dtype))
    u, v, z = project(P, K_b)
    hb, wb = hw_b
    inside = (z > 1e-6) & (u >= -0.5) & (u <= wb - 0.5) & (v >= -0.5) & (v <= hb - 0.5) & torch.isfinite(u) & torch.isfinite(v)
    va = torch.ones_like(depth_a, dtype=torch.bool) if valid_a is None else valid_a
    return {'u_b': u, 'v_b': v, 'z_b': z, 'inside': inside, 'valid': va & inside & (depth_a > 0)}


def bilinear_sample(img, u, v, valid_img=None, edge_tol=None):
    """Sample an (H,W) map at pixel-centre coords (u,v) (any shape). Returns (value, ok) where ok requires all 4 taps inside the image, (optionally) valid, and
    (optionally, edge_tol=e) max/min of the 4 taps <= 1+e, i.e. no interpolation across a depth discontinuity."""
    h, w = img.shape
    x0, y0 = torch.floor(u), torch.floor(v)
    ax, ay = u - x0, v - y0
    x0l, y0l = x0.long(), y0.long()
    x1l, y1l = x0l + 1, y0l + 1
    ok = (x0l >= 0) & (y0l >= 0) & (x1l < w) & (y1l < h)
    xs0, ys0, xs1, ys1 = x0l.clamp(0, w - 1), y0l.clamp(0, h - 1), x1l.clamp(0, w - 1), y1l.clamp(0, h - 1)
    f = lambda a, b: img[a, b]
    val = f(ys0, xs0) * (1 - ax) * (1 - ay) + f(ys0, xs1) * ax * (1 - ay) + f(ys1, xs0) * (1 - ax) * ay + f(ys1, xs1) * ax * ay
    if valid_img is not None:
        ok = ok & valid_img[ys0, xs0] & valid_img[ys0, xs1] & valid_img[ys1, xs0] & valid_img[ys1, xs1]
    if edge_tol is not None:
        taps = torch.stack([f(ys0, xs0), f(ys0, xs1), f(ys1, xs0), f(ys1, xs1)])
        ok = ok & (taps.amax(0) <= (1 + edge_tol) * taps.amin(0).clamp_min(1e-6))
    return val, ok


def forward_warp_depth(depth_a, K_a, K_b, T_ba, hw_b, valid_a=None):
    """Render a's points into b's pixel grid with a z-buffer (nearest-pixel splat; nearest surface wins). Returns (depth_b (Hb,Wb) with 0 = empty, hit mask)."""
    r = reproject(depth_a, K_a, K_b, T_ba, hw_b, valid_a)
    m = r['valid']
    hb, wb = hw_b
    ui, vi = torch.round(r['u_b'][m]).long(), torch.round(r['v_b'][m]).long()
    z = r['z_b'][m]
    ok = (ui >= 0) & (ui < wb) & (vi >= 0) & (vi < hb)
    ui, vi, z = ui[ok], vi[ok], z[ok]
    buf = torch.full((hb * wb,), float('inf'), dtype=depth_a.dtype, device=depth_a.device)
    buf.scatter_reduce_(0, vi * wb + ui, z, reduce='amin', include_self=True)
    buf = buf.view(hb, wb)
    hit = torch.isfinite(buf)
    return torch.where(hit, buf, torch.zeros_like(buf)), hit


def consistency(depth_a, depth_b, K_a, K_b, T_ba, valid_a=None, valid_b=None, occ_tol=0.05, band=0.30, edge_tol=0.10):
    """Cross-view depth consistency a -> b for arbitrary depth maps (GT or predictions).
    For every valid pixel of a: expected depth z_exp in b and the depth d_b observed (bilinear) at the projected location.
    Classes (mutually exclusive, all counted): 'out' (not in b / behind), 'invalid_b' (no valid depth, or a depth discontinuity > edge_tol, at the 4 bilinear taps in b), 'occluded' (z_exp > d_b (1+occ_tol): b sees a nearer surface),
    'front' (z_exp < d_b /(1+band): a's point is far in front of b's surface: disocclusion / error), 'inlier' (everything else visible: -log(1+band) <= log z_exp - log d_b <= log(1+occ_tol)).
    NOTE: occlusion/front gating uses the compared depths themselves; for evaluating *predictions* gate with ground-truth co-visibility instead (see diagnostics).
    Returns dict with per-pixel tensors: log_ratio (log z_exp - log d_b), cls (int8 codes), idx masks."""
    r = reproject(depth_a, K_a, K_b, T_ba, depth_b.shape, valid_a)
    db, ok = bilinear_sample(depth_b, r['u_b'], r['v_b'], valid_b if valid_b is not None else depth_b > 0, edge_tol)
    lr = torch.log(r['z_b'].clamp_min(1e-6)) - torch.log(db.clamp_min(1e-6))
    va = (valid_a if valid_a is not None else torch.ones_like(depth_a, dtype=torch.bool)) & (depth_a > 0)
    ins = va & r['inside']
    has = ins & ok
    occluded = has & (r['z_b'] > db * (1 + occ_tol))
    front = has & ~occluded & (lr < -math.log(1 + band))
    inl = has & ~occluded & ~front
    cls = torch.full(depth_a.shape, -1, dtype=torch.int8, device=depth_a.device)       # -1 invalid in a
    cls[va] = 0                                                                       # 0 out of view / behind b
    cls[ins] = 1                                                                      # 1 no valid depth in b at the 4 taps
    cls[occluded] = 3
    cls[front] = 4
    cls[inl] = 5
    return {'log_ratio': lr, 'cls': cls, 'z_exp': r['z_b'], 'd_b': db, 'u_b': r['u_b'], 'v_b': r['v_b']}


CLASS_NAMES = {-1: 'invalid_a', 0: 'out_of_view', 1: 'invalid_b', 3: 'occluded', 4: 'front', 5: 'inlier'}


def scale_ambiguity_residual(depth_a, depth_b, K_a, K_b, T_ba, s):
    """Median |log z_exp - log d_b| over visible pixels when BOTH depth maps are multiplied by s but the metric pose is kept. Zero for every s iff the baseline is zero
    (pure rotation); otherwise minimised only at s = 1 for consistent (true) depths. Used by the tests to demonstrate where the metric information comes from."""
    out = consistency(depth_a * s, depth_b * s, K_a, K_b, T_ba)
    m = out['cls'] == 5
    return float(out['log_ratio'][m].abs().median()) if m.any() else float('nan')
