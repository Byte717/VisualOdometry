"""Pinhole geometry in torch: rays, plane intersections, back-projection, normals. Always float32.

Conventions (OpenCV, as ``depthModelMax.v2.camera``): camera X right, Y down, Z forward (optical axis);
pixel (i, j) has its centre at (u, v) = (j, i); K = (fx, fy, cx, cy) in pixels of the network input.

* ray(u, v) = ((u - cx) / fx, (v - cy) / fy, 1). Its Z component is 1, so a point at optical-axis depth Z
  on that ray is X = Z * ray:   X = Z (u - cx) / fx,   Y = Z (v - cy) / fy,   Z = Z.
  Depth everywhere in V3 is this optical-axis Z ("planar depth"), never the Euclidean ray distance
  d = Z * |ray| (``z_from_distance`` converts, e.g. for Hypersim-style labels).
* A plane is {X : n . X = a} with unit normal n and offset a > 0 (the camera centre is not on it and n points
  away from the camera). On ray r it is hit at Z = a / (n . r), in front of the camera iff n . r > 0. Grazing
  rays (n . r <= eps) are invalid: the depth would be huge, unstable or negative.
* A feature map of size (h, w) covering an (H, W) input has its pixel centres at
  u = (j + 0.5) W / w - 0.5, v = (i + 0.5) H / h - 0.5 (the align_corners=False convention of F.interpolate).
"""

from __future__ import annotations

import math

import torch


def pixel_centres(h: int, w: int, input_hw: tuple[int, int], device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """(v, u) grids (h, w) in input pixel coordinates for a map of size (h, w) covering ``input_hw``."""
    H, W = input_hw
    v = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * (H / h) - 0.5
    u = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * (W / w) - 0.5
    return torch.meshgrid(v, u, indexing='ij')


def rays(camera: torch.Tensor, hw: tuple[int, int], input_hw: tuple[int, int]) -> torch.Tensor:
    """Camera rays (B, 3, h, w) with Z = 1 for intrinsics ``camera`` (B, 4) in input pixels."""
    cam = camera.float()
    v, u = pixel_centres(hw[0], hw[1], input_hw, cam.device)
    fx, fy, cx, cy = (cam[:, i].view(-1, 1, 1) for i in range(4))
    x = (u[None] - cx) / fx
    y = (v[None] - cy) / fy
    return torch.stack((x, y, torch.ones_like(x)), 1)


def plane_log_depth(normals: torch.Tensor, log_offset: torch.Tensor, ray: torch.Tensor, eps: float,
                    log_min: float, log_max: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Log optical-axis depth of M planes on every ray, and where each intersection is valid.

    normals (B, M, 3) unit; log_offset (B, M) = log a; ray (B, 3, h, w).
    Returns log_z (B, M, h, w) clamped to [log_min, log_max] (finite everywhere, safe to mix) and
    valid (B, M, h, w): n . r > eps and the unclamped depth inside [exp(log_min), exp(log_max)].
    """
    n = normals.float()
    denom = torch.einsum('bmc,bchw->bmhw', n, ray.float())
    safe = denom.clamp_min(eps)
    log_z = log_offset.float()[..., None, None] - safe.log()
    valid = (denom > eps) & (log_z >= log_min) & (log_z <= log_max)
    return log_z.clamp(log_min, log_max), valid


def backproject(depth: torch.Tensor, camera: torch.Tensor, input_hw: tuple[int, int] | None = None) -> torch.Tensor:
    """Camera-space points (B, 3, h, w) from optical-axis depth (B, 1, h, w): X = Z * ray(u, v)."""
    h, w = depth.shape[-2:]
    return depth.float() * rays(camera, (h, w), input_hw or (h, w))


def project(points: torch.Tensor, camera: torch.Tensor) -> torch.Tensor:
    """Pixel coordinates (B, 2, ...) of camera-space points (B, 3, ...): u = fx X / Z + cx, v = fy Y / Z + cy."""
    cam = camera.float()
    shape = (-1,) + (1,) * (points.dim() - 2)
    fx, fy, cx, cy = (cam[:, i].view(shape) for i in range(4))
    z = points[:, 2]
    return torch.stack((fx * points[:, 0] / z + cx, fy * points[:, 1] / z + cy), 1)


def z_from_distance(distance: torch.Tensor, camera: torch.Tensor, input_hw: tuple[int, int] | None = None) -> torch.Tensor:
    """Euclidean ray distance (B, 1, h, w) -> optical-axis depth Z = d / |ray|."""
    h, w = distance.shape[-2:]
    r = rays(camera, (h, w), input_hw or (h, w))
    return distance.float() / r.norm(dim=1, keepdim=True)


def normals_from_depth(depth: torch.Tensor, camera: torch.Tensor, valid: torch.Tensor | None = None,
                       input_hw: tuple[int, int] | None = None, step: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Unit surface normals (B, 3, h, w) from the back-projected point cloud, and their validity (B, 1, h, w).

    Central differences dP/du, dP/dv over +-``step`` pixels (default 1: the original behaviour); n = normalize(dP/du x
    dP/dv), which for a fronto-parallel plane is (0, 0, 1): the same orientation convention as the planes (n . X > 0).
    Border pixels and pixels with an invalid 4-neighbour (at distance ``step``) are invalid. Differentiable w.r.t.
    ``depth``.
    """
    s = int(step)
    P = backproject(depth, camera, input_hw)
    H, W = depth.shape[-2:]
    if min(H, W) <= 2 * s:
        return torch.zeros_like(P), torch.zeros_like(depth, dtype=torch.bool)
    du = torch.zeros_like(P)
    dv = torch.zeros_like(P)
    du[..., :, s:-s] = (P[..., :, 2 * s:] - P[..., :, :-2 * s]) * (0.5 / s)
    dv[..., s:-s, :] = (P[..., 2 * s:, :] - P[..., :-2 * s, :]) * (0.5 / s)
    n = torch.cross(du, dv, dim=1)
    norm = n.norm(dim=1, keepdim=True)
    ok = norm > 1e-12
    n = n / norm.clamp_min(1e-12)
    flip = (n * P).sum(1, keepdim=True) < 0
    n = torch.where(flip, -n, n)
    m = torch.ones_like(depth, dtype=torch.bool) if valid is None else valid.bool()
    m = m & (depth > 0)
    nb = torch.zeros_like(m)
    nb[..., s:-s, s:-s] = (m[..., s:-s, 2 * s:] & m[..., s:-s, :-2 * s] & m[..., 2 * s:, s:-s] & m[..., :-2 * s, s:-s]
                           & m[..., s:-s, s:-s])
    return n, nb & ok


def angular_error_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Angle (degrees) between unit vector fields (B, 3, ...)."""
    cos = (a * b).sum(1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cos))


def fourier(x: torch.Tensor, freqs: int) -> torch.Tensor:
    """[x, sin(2^k pi x / 2), cos(2^k pi x / 2)] along dim 1 for k < freqs: (B, C, ...) -> (B, C (1 + 2 freqs), ...)."""
    out = [x]
    for k in range(freqs):
        s = (2.0 ** k) * math.pi / 2
        out += [torch.sin(s * x), torch.cos(s * x)]
    return torch.cat(out, 1)


def scale_camera(camera: torch.Tensor, sx: float, sy: float) -> torch.Tensor:
    """Intrinsics after resizing the image by (sx, sy) (pixel-centre convention, as v2.camera.scale)."""
    fx, fy, cx, cy = camera.float().unbind(-1)
    return torch.stack((fx * sx, fy * sy, sx * (cx + 0.5) - 0.5, sy * (cy + 0.5) - 0.5), -1)


def flip_camera(camera: torch.Tensor, width: int) -> torch.Tensor:
    """Intrinsics of the horizontally flipped image: cx' = (W - 1) - cx."""
    fx, fy, cx, cy = camera.float().unbind(-1)
    return torch.stack((fx, fy, (width - 1) - cx, cy), -1)


def default_camera(focal: torch.Tensor, input_hw: tuple[int, int]) -> torch.Tensor:
    """(B, 4) intrinsics with focal ``focal`` (B,) and the principal point at the image centre (unknown-camera
    fallback; the focal comes from the model's own image-only estimate, never from labels)."""
    H, W = input_hw
    f = focal.float()
    return torch.stack((f, f, torch.full_like(f, (W - 1) / 2), torch.full_like(f, (H - 1) / 2)), -1)
