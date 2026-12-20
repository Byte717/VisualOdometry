"""Depth-aware resampling, camera helpers and surface normals (torch; no cv2). Every operation is unit tested.

Camera transforms (resize / crop / pad / flip / zoom) are the exact pinhole updates of ``depthModelMax.v2.camera``
(re-exported here); this module adds what V4 needs on top:

* ``masked_depth_resize``: depth is NEVER blended with invalid pixels. Down-sampling averages only valid pixels and
  (``edge_safe``) discards cells that straddle an occlusion boundary; up-sampling is nearest-neighbour.
* ``normals_from_depth``: surface normals from a depth map and K, valid only away from depth discontinuities.
* ``camera_features``: normalised intrinsics fed to the optional known-camera inputs of the calibration heads.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from ..v2.camera import (Intrinsics, crop, flip, intrinsics_for, pad, project, quality_for, ray, resize_to,  # noqa: F401
                         scale, zoom)


def fov_x_deg(K: Intrinsics, width: int) -> float:
    """Horizontal field of view in degrees of a pinhole camera with focal ``K[0]`` pixels and image width ``width``."""
    return math.degrees(2 * math.atan(width / (2 * K[0])))


def intrinsics_matrix(K: Intrinsics) -> torch.Tensor:
    fx, fy, cx, cy = K
    return torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]], dtype=torch.float32)


def camera_features(K: Optional[Intrinsics], height: int, width: int) -> Tuple[torch.Tensor, bool]:
    """(features, known). features = [log(fx / side), log(fy / side), cx / W - 0.5, cy / H - 0.5, 1] with side = max(H, W);
    all zeros (flag 0) when K is unknown: no focal length is ever fabricated."""
    if K is None:
        return torch.zeros(5), False
    side = float(max(height, width))
    fx, fy, cx, cy = K
    return torch.tensor([math.log(fx / side), math.log(fy / side), cx / width - 0.5, cy / height - 0.5, 1.0]), True


def masked_depth_resize(depth: torch.Tensor, valid: torch.Tensor, size: Tuple[int, int], mode: str = 'edge_safe',
                        min_valid: float = 0.5, edge_tol: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    """Resample a depth map (B, 1, H, W) with its validity mask to ``size``.

    mode 'nearest'   : nearest neighbour (exact, never creates values, aliasing when down-sampling).
    mode 'mean'      : down-sampling = mean over the VALID pixels of each cell; cells with < ``min_valid`` valid
                       pixels are invalid. (Invalid pixels are never averaged in, unlike bilinear resizing.)
    mode 'edge_safe' : 'mean', and a cell is also invalid when its valid pixels disagree with the cell mean by more
                       than ``edge_tol`` (relative), i.e. it straddles an occlusion boundary.
    Up-sampling always uses nearest neighbour. Returns (depth with 0 at invalid pixels, valid mask).
    """
    if mode not in ('nearest', 'mean', 'edge_safe'):
        raise ValueError(f'unknown mode {mode!r}')
    valid = valid & (depth > 0) & torch.isfinite(depth)
    H, W = depth.shape[-2:]
    h, w = size
    d = torch.where(valid, depth, torch.zeros_like(depth)).float()
    if (h, w) == (H, W):
        return d, valid
    if mode == 'nearest' or h >= H or w >= W:
        dn = F.interpolate(d, size=size, mode='nearest')
        vn = F.interpolate(valid.float(), size=size, mode='nearest') > 0.5
        return torch.where(vn, dn, torch.zeros_like(dn)), vn
    vf = valid.float()
    num = F.adaptive_avg_pool2d(d, size)
    den = F.adaptive_avg_pool2d(vf, size)
    mean = num / den.clamp_min(1e-6)
    ok = den >= min_valid
    if mode == 'edge_safe':
        up = F.interpolate(mean, size=(H, W), mode='nearest')
        dev = F.adaptive_avg_pool2d(((d - up).abs() / up.clamp_min(1e-6)) * vf, size) / den.clamp_min(1e-6)
        ok = ok & (dev <= edge_tol)
    return torch.where(ok, mean, torch.zeros_like(mean)), ok


def normals_from_depth(depth: torch.Tensor, K: torch.Tensor, valid: Optional[torch.Tensor] = None,
                       jump: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    """depth (B, 1, H, W) planar meters, K (B, 4) = (fx, fy, cx, cy) in pixels -> (normals (B, 3, H, W), valid (B, 1, H, W)).

    Central differences of the back-projected points; normals face the camera. A pixel is valid when the depth and
    its four neighbours are valid and no neighbour differs from the centre by more than ``jump`` (relative), so
    normals are never computed across depth discontinuities."""
    B, _, H, W = depth.shape
    d = depth.float()
    ok = torch.isfinite(d) & (d > 0)
    if valid is not None:
        ok = ok & valid
    d = torch.where(ok, d, torch.ones_like(d))
    fx, fy, cx, cy = (K[:, i].view(B, 1, 1, 1).float() for i in range(4))
    v, u = torch.meshgrid(torch.arange(H, device=d.device, dtype=torch.float32),
                          torch.arange(W, device=d.device, dtype=torch.float32), indexing='ij')
    X = torch.cat([(u[None, None] - cx) / fx * d, (v[None, None] - cy) / fy * d, d], 1)
    pad_ = lambda t: F.pad(t, (1, 1, 1, 1), mode='replicate')
    Xp, okp, dp = pad_(X), F.pad(ok.float(), (1, 1, 1, 1)) > 0.5, pad_(d)
    dx = Xp[..., 1:-1, 2:] - Xp[..., 1:-1, :-2]
    dy = Xp[..., 2:, 1:-1] - Xp[..., :-2, 1:-1]
    n = torch.cross(dx, dy, dim=1)
    n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-9)
    n = torch.where((n * X).sum(1, keepdim=True) > 0, -n, n)          # face the camera
    nb = [okp[..., 1:-1, 2:], okp[..., 1:-1, :-2], okp[..., 2:, 1:-1], okp[..., :-2, 1:-1]]
    ds = [dp[..., 1:-1, 2:], dp[..., 1:-1, :-2], dp[..., 2:, 1:-1], dp[..., :-2, 1:-1]]
    good = ok.clone()
    for m, dn in zip(nb, ds):
        good = good & m & ((dn - d).abs() / d <= jump)
    good[..., 0, :] = False
    good[..., -1, :] = False
    good[..., :, 0] = False
    good[..., :, -1] = False
    return torch.where(good, n, torch.zeros_like(n)), good


def angular_error_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Angle in degrees between two unit-normal maps (B, 3, H, W) -> (B, H, W)."""
    cos = (a * b).sum(1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cos))


def log_depth_gradients(logd: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward differences of a (B, 1, H, W) map: (gx, gy) of shapes (B, 1, H, W-1) and (B, 1, H-1, W)."""
    return logd[..., :, 1:] - logd[..., :, :-1], logd[..., 1:, :] - logd[..., :-1, :]
