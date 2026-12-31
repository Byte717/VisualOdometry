"""Cheap stand-ins for MoGe's two alignment solvers, which are far too slow and memory-hungry on this GPU.

MoGe solves min over (scale, shift) of sum_i min(trunc, w_i |scale * pred_i + shift - target_i|) exactly by enumerating anchor
points (O(n^2) memory; 76 s and an out-of-memory kill per photo on MPS).  This runs reweighted least squares toward the same
objective from several starting scales instead (O(n)).  How close it gets is measured by tests/test_fast_align.py.
The last reweighted step carries gradients through pred, as the exact solver does: the aligned map, and so the loss, is
then unchanged by the SIZE of pred in value and in gradient.  A detached fit (the first version) pushed that size a little
every step until the MoGe copy's point map shrank to 1e-23 and training collapsed.  Drafted by an outside job
(GPT-6.3-astra), reviewed, then corrected 2026-12-28.
"""
from __future__ import annotations

import torch


STARTS, ITERATIONS = (1.0, 0.8, 1.25), 12


def _median_ratio(p, g, valid):
    ratio = torch.where(valid, g.norm(dim=-1) / p.norm(dim=-1).clamp_min(1e-12), float('inf'))
    middle = (valid.sum(-1) - 1).clamp_min(0) // 2
    value = ratio.sort(dim=-1).values.gather(-1, middle[..., None])[..., 0]
    return torch.where(value.isfinite(), value, 0.)


def _weights(pred, target, base, scale, shift, trunc):
    err = (scale[..., None, None] * pred + shift[..., None, :] - target).abs()
    w = base / err.clamp_min(1e-5)
    return w if trunc is None else torch.where(base * err < trunc, w, 0.)


def _step(pred, target, w, axes, scale, shift):
    """One weighted least-squares fit of (scale, shift); where it is not determined the given values stay."""
    total = w.sum(-2)
    c_p, c_g = axes * (w * pred).sum(-2) / total.clamp_min(1e-12), axes * (w * target).sum(-2) / total.clamp_min(1e-12)
    q, h = pred - c_p[..., None, :], target - c_g[..., None, :]
    spread = (w * q.square()).sum((-2, -1))
    fit = (w * q * h).sum((-2, -1)) / spread.clamp_min(1e-12)
    scale = torch.where(spread > 1e-12, fit, scale)
    return scale, torch.where(total > 0, c_g - scale[..., None] * c_p, shift)


def _align(pred, target, weight, *, translate_xy, trunc):
    """Iteratively reweighted least squares from several starting scales; the start with the lowest objective wins."""
    base = weight[..., None]
    axes = 1.0 if translate_xy else pred.new_tensor([0., 0., 1.])
    mass = base.sum(-2).clamp_min(1e-12)
    # Fit a map of size one, whatever size the network's is (squares of 1e-23 vanish in float32); hand the scale back.
    size = ((base * pred.detach().abs()).sum((-2, -1)) / (3 * weight.sum(-1)).clamp_min(1e-12)).clamp_min(1e-30)
    pred = pred / size[..., None, None]
    p0, g0 = axes * (base * pred).sum(-2) / mass, axes * (base * target).sum(-2) / mass
    p, g = pred - p0[..., None, :], target - g0[..., None, :]
    energy = (base * p.square()).sum((-2, -1))
    with torch.no_grad():
        least_squares = (base * p * g).sum((-2, -1)) / energy.clamp_min(1e-12)
        robust = _median_ratio(p, g, weight > 0)
        scale = torch.stack([least_squares] + [robust * f for f in STARTS])           # (starts, ...)
        shift = g0 - scale[..., None] * p0
        for _ in range(ITERATIONS):
            scale, shift = _step(pred[None], target[None], _weights(pred[None], target[None], base[None], scale, shift, trunc),
                                 axes, scale, shift)
        cost = base[None] * (scale[..., None, None] * pred[None] + shift[..., None, :] - target[None]).abs()
        if trunc is not None:
            cost = cost.clamp_max(trunc)
        cost = torch.where(scale > 0, cost.sum((-2, -1)), float('inf'))
        best = cost.argmin(0, keepdim=True)
        scale = scale.gather(0, best)[0]
        shift = shift.gather(0, best[..., None].expand_as(shift[:1]))[0]
        w = _weights(pred, target, base, scale, shift, trunc)
    scale, shift = _step(pred, target, w, axes, scale, shift)                           # the last step again, with gradients

    if not translate_xy:
        # A map that is anti-correlated with the camera rays (an untrained one) still gets a positive size target.
        rms = ((base * g.square()).sum((-2, -1)) / energy.clamp_min(1e-12)).clamp_min(1e-12).sqrt()
        fallback = torch.where(energy > 1e-12, rms, 0.)
        good = (scale > 0) & scale.isfinite()
        shift = torch.where(good[..., None], shift, g0 - fallback[..., None] * p0)
        scale = torch.where(good, scale, fallback)
    return scale / size, shift


def align_points_scale_z_shift(pred, target, weight, trunc=1.0):
    return _align(pred, target, weight, translate_xy=False, trunc=trunc)


def align_points_scale_xyz_shift(pred, target, weight, trunc=1.0):
    return _align(pred, target, weight, translate_xy=True, trunc=trunc)
