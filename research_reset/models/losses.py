"""Batched, label-free zoom-consistency objective for metric depth models (pilot-ready; device-agnostic).

Physical premise.  A central or off-centre crop of an image resized back to the input size is the image a camera
with a k-times longer focal length would have recorded from the same position.  Planar depth of every surviving
pixel is unchanged.  A metric depth model D(.) should therefore satisfy, for every pixel u' of the zoomed view
with pre-image u = A(u') in the original view,

    D(zoom_k(I))(u') = D(I)(A(u')).

Loss (per sample b, over the set V_b of pixels valid in both predictions):

    L_zc = mean_b ( mean_{u' in V_b} log D_z(u') - mean_{u' in V_b} log D_o(A(u')) )^2          ('global', default)
         + w_dense * mean_b mean_{u' in V_b} | log D_z(u') - log D_o(A(u')) - c_b |             (optional, c_b = global gap)

No ground truth and no intrinsics are used: D comes from the model's own (detached) focal/shift solve.
``mode='asym'`` stops the gradient through the original (full-context) view so only the zoomed view is pulled
toward it; ``mode='sym'`` lets both move (the variant used in the local E010/E012 screen, with a median).
"""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import torch
import torch.nn.functional as F


def sample_zoom(batch: int, k_range=(1.25, 2.0), generator: torch.Generator = None, device='cpu') -> Tuple[torch.Tensor, torch.Tensor]:
    """Zoom factors k (B,) and window offsets (B, 2) in [0, 1] (fraction of the free margin, x then y)."""
    g = generator
    k = torch.empty(batch).uniform_(*k_range, generator=g) if g is not None else torch.empty(batch).uniform_(*k_range)
    off = torch.rand(batch, 2, generator=g) if g is not None else torch.rand(batch, 2)
    return k.to(device), off.to(device)


def window_grid(k: torch.Tensor, off: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """grid_sample grid (B, h, w, 2) mapping every zoomed-view pixel centre to its pre-image in the original view
    (align_corners=False normalised coordinates)."""
    b = k.shape[0]
    dev, dt = k.device, torch.float32
    # pixel centres of the zoomed view in [-1, 1]
    ys = (torch.arange(h, device=dev, dtype=dt) + 0.5) / h * 2 - 1
    xs = (torch.arange(w, device=dev, dtype=dt) + 0.5) / w * 2 - 1
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')
    s = (1.0 / k.float())[:, None, None]                         # window size as a fraction of the image
    cx = (-1 + s[:, 0, 0] + off[:, 0] * (2 - 2 * s[:, 0, 0]))[:, None, None]   # window centre in [-1, 1]
    cy = (-1 + s[:, 0, 0] + off[:, 1] * (2 - 2 * s[:, 0, 0]))[:, None, None]
    return torch.stack([cx + gx[None] * s, cy + gy[None] * s], dim=-1)


def make_zoomed(images: torch.Tensor, k: torch.Tensor, off: torch.Tensor) -> torch.Tensor:
    """Crop-and-resize every image of the batch (no gradient needed through the input)."""
    b, _, h, w = images.shape
    grid = window_grid(k, off, h, w)
    return F.grid_sample(images, grid.to(images.dtype), mode='bilinear', padding_mode='border', align_corners=False)


def zoom_consistency_loss(depth_orig: torch.Tensor, valid_orig: torch.Tensor, depth_zoom: torch.Tensor,
                          valid_zoom: torch.Tensor, k: torch.Tensor, off: torch.Tensor, mode: str = 'asym',
                          w_dense: float = 0.0) -> Dict[str, torch.Tensor]:
    """depth_* (B, H, W) metric depth predictions, valid_* (B, H, W) bool.  Returns {'loss', 'gap'}."""
    b, h, w = depth_zoom.shape
    grid = window_grid(k, off, h, w)
    src = depth_orig.detach() if mode == 'asym' else depth_orig
    lo = torch.log(src.clamp_min(1e-6))[:, None]
    lo_w = F.grid_sample(lo, grid.to(lo.dtype), mode='bilinear', padding_mode='border', align_corners=False)[:, 0]
    vo_w = F.grid_sample(valid_orig[:, None].float(), grid, mode='bilinear', padding_mode='zeros', align_corners=False)[:, 0] > 0.999
    v = vo_w & valid_zoom & torch.isfinite(depth_zoom) & (depth_zoom > 0)
    lz = torch.log(depth_zoom.clamp_min(1e-6))
    n = v.sum((1, 2)).clamp_min(1)
    vf = v.to(lz.dtype)
    gap = (lz * vf).sum((1, 2)) / n - (lo_w * vf).sum((1, 2)) / n       # (B,) log geometric-mean ratio zoom / orig
    ok = v.sum((1, 2)) >= 16
    loss = torch.where(ok, gap.square(), torch.zeros_like(gap)).sum() / ok.sum().clamp_min(1)
    if w_dense > 0:
        res = ((lz - lo_w - gap[:, None, None].detach()).abs() * vf).sum((1, 2)) / n
        loss = loss + w_dense * torch.where(ok, res, torch.zeros_like(res)).sum() / ok.sum().clamp_min(1)
    return {'loss': loss, 'gap': gap.detach(), 'n_valid': n.detach()}


def paired_step(predict_depth: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]], images: torch.Tensor,
                k_range=(1.25, 2.0), mode: str = 'asym', generator: torch.Generator = None, w_dense: float = 0.0):
    """Convenience wrapper for a training loop: ``predict_depth(images) -> (depth (B,H,W), valid (B,H,W))``.
    In 'asym' mode the original view can be the same forward pass already used for the supervised losses."""
    k, off = sample_zoom(images.shape[0], k_range, generator, images.device)
    zoomed = make_zoomed(images, k, off)
    d_o, v_o = predict_depth(images)
    d_z, v_z = predict_depth(zoomed)
    return zoom_consistency_loss(d_o, v_o, d_z, v_z, k, off, mode, w_dense)
