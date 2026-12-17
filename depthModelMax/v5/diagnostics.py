"""Controlled-intervention diagnostics for MoGe-2 based metric depth (ORACLE quantities are diagnostics only).

D(u) = s_m * (z(u) + t) * exp(delta_g [+ c(u)]), with z the point-map depth, t the solved shift, s_m the metric scale
and delta_g the learned global log correction. `raw_forward` runs the network once; `geometry` solves focal/shift for a
chosen camera; `compose` rebuilds the depth from any combination of components, so each factor can be intervened on
independently. Nothing here reads ground truth except the functions named `oracle_*` / `scalar_*`.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def default_solver():
    from moge.utils.geometry_torch import recover_focal_shift
    return recover_focal_shift


def student_of(estimator):
    for name in ('student', 'model'):
        value = getattr(estimator, name, None)
        if value is None and hasattr(estimator, 'inner'):
            value = getattr(estimator.inner, name, None)
        if value is not None and hasattr(value, 'base'):
            return value
    raise AttributeError('estimator has no GPSD student')


@torch.inference_mode()
def raw_forward(student, image, tokens):
    """One network pass. image: (3,H,W) float [0,1] on the student's device. Returns the camera-independent outputs."""
    raw = student.base(image[None], num_tokens=tokens)
    cap = dict(student._cap)
    student._cap.clear()
    neck = cap['neck']
    return {'points': raw['points'].float(), 'mask': raw['mask'].float(), 'scale': raw['metric_scale'].float(),
            'cls': cap['cls'].float(), 'neck0': neck[0].float(), 'neck_local': neck[min(2, len(neck) - 1)].float(),
            'hw': tuple(image.shape[-2:])}


def fov_from_focal_px(fx, width):
    return math.degrees(2 * math.atan(width / (2 * fx)))


def focal_from_fx(fx, h, w):
    """MoGe's focal convention (relative to half the image diagonal) from the pixel focal length fx."""
    aspect = w / h
    return aspect / (1 + aspect ** 2) ** 0.5 / math.tan(math.radians(fov_from_focal_px(fx, w)) / 2)


def geometry(raw, K=None, focal=None, solver=None):
    """Focal and shift. K=(fx,fy,cx,cy) in pixels of the fed grid fixes the focal through fx only (as the historical
    pipeline does); `focal` overrides it directly (MoGe convention). Neither: both are solved from the point map."""
    solver = solver or default_solver()
    pts, mask = raw['points'], raw['mask'] > 0.5
    h, w = raw['hw']
    with torch.no_grad():
        if focal is None and K is not None:
            focal = focal_from_fx(K[0], h, w)
        if focal is None:
            f, t = solver(pts.detach().cpu(), mask.cpu())
        else:
            f = torch.tensor([float(focal)])
            _, t = solver(pts.detach().cpu(), mask.cpu(), focal=f)
    return {'focal': float(f[0]), 'shift': float(t[0])}


def cam_features(K, h, w):
    if K is None:
        return torch.zeros(1, 5)
    side = float(max(h, w))
    fx, fy, cx, cy = K
    return torch.tensor([[math.log(fx / side), math.log(fy / side), cx / w - .5, cy / h - .5, 1.0]])


def compose(raw, shift, scale=None):
    """Base metric depth (1,H,W) and its validity before any learned correction."""
    z = raw['points'][..., 2] + float(shift)
    s = raw['scale'] if scale is None else torch.as_tensor([float(scale)], device=z.device)
    depth = z * s[:, None, None]
    valid = (raw['mask'] > 0.5) & (z > 0) & torch.isfinite(depth)
    return {'z': z, 'depth': depth, 'valid_model': valid, 'valid_raw': torch.isfinite(depth) & (depth > 0)}


@torch.inference_mode()
def global_correction(student, raw, base, cam):
    """delta_g from the model's own global head given the (possibly different) camera features. 0 without a head."""
    if student.heads is None or student.heads.global_calib is None:
        return 0.0
    log_base = torch.log(base['depth'].clamp_min(1e-3))
    heads = student.heads(raw['cls'], raw['neck0'], raw['neck_local'], log_base, base['valid_model'], raw['mask'],
                          cam.to(log_base.device))
    return float(heads['delta_global'][0])


def head_features(student, raw, base, cam):
    """The exact input vector of GlobalCalibration (for probes)."""
    log_base = torch.log(base['depth'].clamp_min(1e-3))
    valid = base['valid_model']
    lb = log_base.detach()
    med = lb[0][valid[0]].median() if bool(valid.any()) else lb.new_zeros(())
    std = lb[0][valid[0]].std() if int(valid.sum()) > 1 else lb.new_zeros(())
    return torch.cat([raw['cls'], raw['neck0'].mean((2, 3)), med[None, None], std[None, None], cam.to(lb)], 1)


# ---------------------------------------------------------------------------------------------------------------
# grid transfer and scoring (identical to benchmark._grid_prediction)
# ---------------------------------------------------------------------------------------------------------------

def to_gt_grid(depth, valid, shape):
    """Bilinear resize of a prediction to the GT grid with the historical support rule. depth, valid: (H,W)."""
    valid = valid & torch.isfinite(depth) & (depth > 0)
    depth = torch.where(valid, depth.float(), torch.zeros_like(depth, dtype=torch.float32))
    if tuple(depth.shape) != tuple(shape):
        d = F.interpolate(depth[None, None], shape, mode='bilinear', align_corners=False)[0, 0]
        support = F.interpolate(valid[None, None].float(), shape, mode='bilinear', align_corners=False)[0, 0]
        return d, support >= 1. - 1e-6
    return depth, valid


# ---------------------------------------------------------------------------------------------------------------
# optimal image-level scalars (ORACLE: they use ground truth)
# ---------------------------------------------------------------------------------------------------------------

def weighted_median(values, weights):
    order = np.argsort(values)
    v, w = values[order], weights[order]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, 0.5 * c[-1])])


def scalar_optima(p, g):
    """Closed-form minimisers of s in {mean |s p - g|/g, mean (s p - g)^2/g, mean (s p - g)^2, mean (log s p - log g)^2,
    mean |log s p - log g|}. p, g: positive 1-D arrays.

    AbsRel: with a_i = p_i/g_i, f(s) = mean_i |s a_i - 1| = (1/n) sum_i a_i |s - 1/a_i|, a weighted L1 problem whose
    minimiser is the weighted median of 1/a_i = g_i/p_i with weights a_i = p_i/g_i."""
    p, g = p.astype(np.float64), g.astype(np.float64)
    a = p / g
    return {'absrel': weighted_median(1.0 / a, a),
            'sqrel': float(np.sum(p) / np.sum(p * p / g)),
            'rmse': float(np.sum(p * g) / np.sum(p * p)),
            'log_l2': float(np.exp(np.mean(np.log(g) - np.log(p)))),
            'log_l1': float(np.exp(np.median(np.log(g) - np.log(p))))}


def absrel(p, g, s=1.0):
    return float(np.mean(np.abs(s * p - g) / g))
