"""Per-image metric suite for research_reset (raw metric, scale-aligned, boundary, distance bands, scale error).

Reuses the project's historical metric implementations (``depthModelMax/v2/metrics.py``) so that numbers are
comparable with V4-V6 records, and adds the quantities needed to separate scale error from shape error.

Notation (per image, over the scored pixel set M = GT-valid AND prediction-valid):
  d_i  predicted planar depth (m),  g_i  ground-truth planar depth (m)
  AbsRel          = mean_i |d_i - g_i| / g_i
  log_scale       = log median(d) - log median(g)          (> 0: prediction too far)
  y_star          = log s*, s* = argmin_s mean_i |s d_i - g_i| / g_i  (AbsRel-optimal scalar; ORACLE, uses GT)
                    s* is the weighted median of g_i/d_i with weights d_i/g_i
  absrel_opt      = AbsRel of s* d  (residual error after the best global scale: "shape" error)
  aligned_abs_rel = AbsRel after median scaling (historical shape diagnostic)
  scale_share     = 1 - absrel_opt / AbsRel  (fraction of raw error removable by one global scalar)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from depthModelMax.v2.metrics import boundary_metrics, depth_metrics  # noqa: E402

DEPTH_BINS = (0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0, float('inf'))


def to_gt_grid(depth: torch.Tensor, valid: torch.Tensor, shape) -> tuple:
    """Bilinear resize of a prediction to the GT grid with the historical support rule (V5 diagnostics.to_gt_grid)."""
    valid = valid & torch.isfinite(depth) & (depth > 0)
    depth = torch.where(valid, depth.float(), torch.zeros_like(depth, dtype=torch.float32))
    if tuple(depth.shape) != tuple(shape):
        d = F.interpolate(depth[None, None], tuple(shape), mode='bilinear', align_corners=False)[0, 0]
        support = F.interpolate(valid[None, None].float(), tuple(shape), mode='bilinear', align_corners=False)[0, 0]
        return d, support >= 1. - 1e-6
    return depth, valid


def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, 0.5 * cw[-1])])


def optimal_log_scale(d: np.ndarray, g: np.ndarray) -> float:
    return math.log(weighted_median(g / d, d / g))


def score(pred: torch.Tensor, pred_valid: torch.Tensor, gt: torch.Tensor, gt_valid: torch.Tensor,
          boundaries: bool = True) -> Optional[Dict[str, float]]:
    """pred/pred_valid on the GT grid (H, W); gt/gt_valid (H, W).  Returns None if < 10 scored pixels."""
    gt = gt.float().cpu(); pred = pred.float().cpu()
    m = (gt_valid.cpu() & pred_valid.cpu() & (gt > 0) & torch.isfinite(pred) & (pred > 0))
    n_gt = int(gt_valid.sum())
    if int(m.sum()) < 10:
        return None
    safe_pred = torch.where(m, pred, torch.ones_like(pred))
    r = dict(depth_metrics(safe_pred[None], gt[None], m[None])[0])
    d = pred[m].numpy().astype(np.float64); g = gt[m].numpy().astype(np.float64)
    r['n_scored'] = int(m.sum()); r['coverage'] = r['n_scored'] / max(1, n_gt)
    r['log_scale'] = float(np.log(np.median(d)) - np.log(np.median(g)))
    ys = optimal_log_scale(d, g)
    r['y_star'] = ys
    r['absrel_opt'] = float(np.mean(np.abs(math.exp(ys) * d - g) / g))
    s_med = float(np.median(g) / np.median(d))
    r['aligned_abs_rel'] = float(np.mean(np.abs(s_med * d - g) / g))
    r['scale_share'] = 1.0 - r['absrel_opt'] / max(1e-12, r['abs_rel'])
    lr = np.log(s_med * d) - np.log(g)           # residual log error after median scaling
    for b in range(len(DEPTH_BINS) - 1):
        k = (g >= DEPTH_BINS[b]) & (g < DEPTH_BINS[b + 1])
        if k.any():
            r[f'bin{b}_n'] = int(k.sum())
            r[f'bin{b}_resid_sum'] = float(lr[k].sum())
            r[f'bin{b}_raw_absrel_sum'] = float((np.abs(d[k] - g[k]) / g[k]).sum())
            r[f'bin{b}_al_absrel_sum'] = float((np.abs(s_med * d[k] - g[k]) / g[k]).sum())
    if boundaries:
        be = boundary_metrics(safe_pred[None], gt[None], m[None])
        if be:
            r['edge_abs_rel'] = be[0]['edge_abs_rel']; r['edge_f1'] = be[0]['edge_f1']
            ba = boundary_metrics((safe_pred * s_med)[None], gt[None], m[None])
            r['edge_abs_rel_aligned'] = ba[0]['edge_abs_rel']
    return r


def composite(per_domain: Dict[str, float]) -> float:
    """Geometric mean over domains of per-domain mean AbsRel (the V5/V6 'composite')."""
    v = [x for x in per_domain.values() if x is not None and x > 0]
    return float(math.exp(sum(math.log(x) for x in v) / len(v))) if v else float('nan')
