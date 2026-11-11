"""Raw metric-depth metrics, averaged per image (the common NYU/KITTI protocol).

``depth_metrics`` never rescales predictions. ``aligned_metrics`` applies a
per-image median scale and is reported separately; it is not metric depth.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

KEYS = ('abs_rel', 'sq_rel', 'rmse', 'mae', 'log_rmse', 'silog', 'd1', 'd2', 'd3')
BOUNDARY_KEYS = ('edge_abs_rel', 'edge_rmse', 'edge_precision', 'edge_recall', 'edge_f1')


def eigen_crop_mask(h: int, w: int, device=None) -> torch.Tensor:
    """Standard NYU evaluation crop (Eigen et al.), defined for 480x640, scaled otherwise."""
    m = torch.zeros(h, w, dtype=torch.bool, device=device)
    m[int(45 / 480 * h):int(471 / 480 * h), int(41 / 640 * w):int(601 / 640 * w)] = True
    return m


def depth_metrics(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> list[dict[str, float]]:
    """pred, gt (B,H,W) meters; mask (B,H,W) bool. Returns one dict per image with valid pixels."""
    out = []
    for p, g, m in zip(pred.float(), gt.float(), mask):
        m = m & (g > 0) & torch.isfinite(p)
        if m.sum() < 10:
            continue
        p, g = p[m].clamp_min(1e-6), g[m]
        ratio = torch.maximum(p / g, g / p)
        d = p.log() - g.log()
        out.append({
            'abs_rel': ((p - g).abs() / g).mean().item(),
            'sq_rel': ((p - g).square() / g).mean().item(),
            'rmse': (p - g).square().mean().sqrt().item(),
            'mae': (p - g).abs().mean().item(),
            'log_rmse': d.square().mean().sqrt().item(),
            'silog': ((d.square().mean() - d.mean().square()).clamp_min(0).sqrt() * 100).item(),
            'd1': (ratio < 1.25).float().mean().item(),
            'd2': (ratio < 1.25 ** 2).float().mean().item(),
            'd3': (ratio < 1.25 ** 3).float().mean().item(),
        })
    return out


def aligned_metrics(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> list[dict[str, float]]:
    """Per-image median-scaled metrics (scale-aligned; NOT metric depth)."""
    scaled = []
    for p, g, m in zip(pred, gt, mask):
        mm = m & (g > 0)
        s = (g[mm].median() / p[mm].median().clamp_min(1e-6)) if mm.sum() > 10 else p.new_tensor(1.0)
        scaled.append(p * s)
    return depth_metrics(torch.stack(scaled), gt, mask)


def _edges(log_d: torch.Tensor, valid: torch.Tensor, threshold: float) -> torch.Tensor:
    gx = torch.zeros_like(log_d)
    gy = torch.zeros_like(log_d)
    gx[..., :, 1:] = (log_d[..., :, 1:] - log_d[..., :, :-1]).abs() * (valid[..., :, 1:] & valid[..., :, :-1])
    gy[..., 1:, :] = (log_d[..., 1:, :] - log_d[..., :-1, :]).abs() * (valid[..., 1:, :] & valid[..., :-1, :])
    return torch.maximum(gx, gy) > threshold


def _dilate(x: torch.Tensor, r: int) -> torch.Tensor:
    return F.max_pool2d(x[:, None].float(), 2 * r + 1, 1, r)[:, 0] > 0


def boundary_metrics(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor,
                     threshold: float = 0.1, tolerance: int = 2) -> list[dict[str, float]]:
    """Depth-discontinuity quality.

    An edge is a neighbour log-depth jump above ``threshold`` (about a 10%
    depth change). Reports AbsRel/RMSE in a ``tolerance``-pixel band around GT
    edges, and precision/recall/F1 of predicted edges within ``tolerance``.
    """
    valid = mask & (gt > 0)
    lg = torch.where(valid, gt.clamp_min(1e-6), torch.ones_like(gt)).log()
    lp = pred.clamp_min(1e-6).log()
    ge = _edges(lg, valid, threshold)
    pe = _edges(lp, valid, threshold) & valid
    band = _dilate(ge, tolerance) & valid
    out = []
    for i in range(pred.shape[0]):
        b = band[i]
        if b.sum() < 10 or ge[i].sum() == 0:
            continue
        p, g = pred[i][b].clamp_min(1e-6), gt[i][b]
        tp_p = (pe[i] & _dilate(ge[i:i + 1], tolerance)[0]).sum().item()
        tp_r = (ge[i] & _dilate(pe[i:i + 1], tolerance)[0]).sum().item()
        precision = tp_p / max(1, pe[i].sum().item())
        recall = tp_r / max(1, ge[i].sum().item())
        out.append({'edge_abs_rel': ((p - g).abs() / g).mean().item(),
                    'edge_rmse': (p - g).square().mean().sqrt().item(),
                    'edge_precision': precision, 'edge_recall': recall,
                    'edge_f1': 2 * precision * recall / max(1e-9, precision + recall)})
    return out


def mean_of(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]} | {'images': len(rows)}
