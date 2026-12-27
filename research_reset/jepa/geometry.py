"""Pinhole geometry shared by the data gate and the pair arms.

Conventions: camera x right, y down, z forward (metres).  Pixel coordinates are continuous, the centre of pixel (row i, col j) is
(u, v) = (j + 0.5, i + 0.5), and K maps camera coordinates to them.  Relative pose: X2 = R @ X1 + t.
So a pixel of photo 1 with planar depth Z lands in photo 2 at  u2 = pi(K2 (R K1^-1 u1 + t / Z))."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def rays(K: torch.Tensor, h: int, w: int, size) -> torch.Tensor:
    """(B, 3, h, w): K^-1 [u, v, 1] at the centres of an h x w grid laid over an image of `size` = (H, W). z is 1."""
    H, W = size
    v = (torch.arange(h, device=K.device, dtype=K.dtype) + 0.5) * (H / h)
    u = (torch.arange(w, device=K.device, dtype=K.dtype) + 0.5) * (W / w)
    x = (u[None, None, :] - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None]
    y = (v[None, :, None] - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None]
    x, y = x.expand(-1, h, -1), y.expand(-1, -1, w)
    return torch.stack([x, y, torch.ones_like(x)], 1)


def reproject(depth1: torch.Tensor, K1: torch.Tensor, K2: torch.Tensor, R: torch.Tensor, t: torch.Tensor, size=None):
    """depth1 (B, h, w) on a grid over an image of `size` (default (h, w)) -> (grid for grid_sample on photo 2 with
    align_corners=False, (B, h, w, 2); valid (B, h, w): in front of camera 2 and inside its frame; z2 (B, h, w))."""
    B, h, w = depth1.shape
    size = size or (h, w)
    X1 = rays(K1, h, w, size) * depth1[:, None]
    X2 = torch.einsum('bij,bjhw->bihw', R, X1) + t[:, :, None, None]
    z = X2[:, 2]
    safe = z.clamp_min(1e-3)
    u = K2[:, 0, 0, None, None] * X2[:, 0] / safe + K2[:, 0, 2, None, None]
    v = K2[:, 1, 1, None, None] * X2[:, 1] / safe + K2[:, 1, 2, None, None]
    grid = torch.stack([2 * u / size[1] - 1, 2 * v / size[0] - 1], -1)
    valid = (z > 1e-3) & (grid.abs() <= 1).all(-1) & (depth1 > 0)
    return grid, valid, z


def warp(source2: torch.Tensor, depth1: torch.Tensor, K1, K2, R, t, size=None):
    """Sample `source2` (B, C, any resolution) at the places the pixels of photo 1 land.  -> (B, C, h, w), valid (B, h, w)."""
    grid, valid, _ = reproject(depth1, K1, K2, R, t, size)
    return F.grid_sample(source2, grid, mode='bilinear', padding_mode='border', align_corners=False), valid
