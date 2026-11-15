"""V3 losses. Every term is a finite scalar even for empty masks; ``total`` is the weighted sum; ``diag_*`` are
logged but never summed. All depth terms compare log-depth (10% error costs the same at 1 m and 100 m).

Applied to every architecture (raw metric depth is ALWAYS optimised, never only an aligned version):
  metric   per-image mean |log z - log z*| of the final output
  silog    scale-invariant log loss of the final output (lambda 0.85)
  grad     multi-scale gradient matching of log z - log z* (MiDaS): penalises spurious depth gradients
  edge     |log z - log z*| inside a 2-px band around GT depth discontinuities (they are ~3% of pixels and
           decide boundary sharpness), on top of ``metric``
  coarse   |log| error of the stride-2 prediction before refinement (keeps the refiner a residual)

ScaleDepth and GeometryFormer (log z_half = r + g + s):
  scale    |g - sg(median_valid(log z* - (r + s)))|: g regresses the robust (median) offset that aligns the
           CURRENT shape prediction with the ground truth. The target is detached, so r(x) and s(x) cannot absorb
           this term; its gradient flows only through g's computation (g head, scale tokens, and through their
           attention the shared features).
  rel      SILog(r, log z*): r alone must explain the shape (scale-invariant), so s is left with only what a
           camera-aware, low-frequency correction adds.
  local    mean s(x)^2: the local correction stays a correction (it is also bounded, centred, low-res).
  camera   |log f_hat - log f| on samples with known intrinsics (image-only focal estimate for unknown K).

GeometryFormer:
  surface  sum_k pi_k(x) min(|log z_k(x) - log z*(x)|, tau): the expected (not blended) plane error under the
           assignment, truncated (an M-estimator, as in robust plane fitting): each plane is fitted to the
           pixels assigned to it, a pixel is pushed toward the plane that explains it, soft blends of planes
           earn nothing, and non-planar pixels (error > tau) stop pulling the planes.
  gate     BCE(w(x), sigmoid((e_direct - e_surface) / T)) with both errors detached: w learns WHERE the
           structured hypothesis is better (mixture-of-experts with oracle selection targets). This avoids
           both "gate always ignores geometry" and "gate always uses geometry".
  balance  1 - H(mean usage) / log M: Switch-Transformer-style load balancing; prevents every pixel from
           selecting one token.
  repel    mean_{k != l} exp(-|p_k - p_l|^2 / 0.05) over plane parameters p = (n, o): discourages identical
           tokens (collapse to one hypothesis).
Optional uncertainty: Laplace NLL |d| / b + log b with d DETACHED, so b cannot down-weight hard pixels in the
depth losses; it only learns to report the error.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .config import LossConfig

EPS = 1e-6


def per_image_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(x.dtype).flatten(1)
    n = m.sum(1)
    per = (x.flatten(1) * m).sum(1) / n.clamp_min(1)
    has = (n > 0).to(x.dtype)
    return (per * has).sum() / has.sum().clamp_min(1)


def l1_log(pred: torch.Tensor, gt_log: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return per_image_mean((pred - gt_log).abs(), mask)


def silog(pred: torch.Tensor, gt_log: torch.Tensor, mask: torch.Tensor, lam: float = 0.85) -> torch.Tensor:
    m = mask.to(pred.dtype)
    d = (pred - gt_log) * m
    n = m.flatten(1).sum(1)
    mean = d.flatten(1).sum(1) / n.clamp_min(1)
    sq = d.square().flatten(1).sum(1) / n.clamp_min(1)
    per = ((sq - lam * mean.square()).clamp_min(0) + EPS).sqrt()
    has = (n > 0).to(per.dtype)
    return (per * has).sum() / has.sum().clamp_min(1)


def gradient_matching(pred: torch.Tensor, gt_log: torch.Tensor, mask: torch.Tensor, scales: int = 4) -> torch.Tensor:
    total = pred.new_zeros(())
    m = mask.to(pred.dtype)
    diff = (pred - gt_log) * m
    for s in range(scales):
        k = 2 ** s
        d, mm = diff[..., ::k, ::k], m[..., ::k, ::k]
        wx, wy = mm[..., :, 1:] * mm[..., :, :-1], mm[..., 1:, :] * mm[..., :-1, :]
        gx = (d[..., :, 1:] - d[..., :, :-1]).abs() * wx
        gy = (d[..., 1:, :] - d[..., :-1, :]).abs() * wy
        total = total + (gx.sum() + gy.sum()) / (wx.sum() + wy.sum()).clamp_min(1)
    return total / scales


def edge_band(gt_log: torch.Tensor, mask: torch.Tensor, threshold: float, radius: int = 2) -> torch.Tensor:
    """(B,1,H,W) bool: valid pixels within ``radius`` px of a GT log-depth jump > threshold between valid neighbours."""
    m = mask.bool()
    jump = torch.zeros_like(m)
    bx = m[..., :, 1:] & m[..., :, :-1] & ((gt_log[..., :, 1:] - gt_log[..., :, :-1]).abs() > threshold)
    by = m[..., 1:, :] & m[..., :-1, :] & ((gt_log[..., 1:, :] - gt_log[..., :-1, :]).abs() > threshold)
    jump[..., :, 1:] |= bx
    jump[..., :, :-1] |= bx
    jump[..., 1:, :] |= by
    jump[..., :-1, :] |= by
    band = F.max_pool2d(jump.float(), 2 * radius + 1, 1, radius) > 0
    return band & m


def downsample_log(gt_log: torch.Tensor, mask: torch.Tensor, hw: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Average of valid log-depths per target cell (no blending with invalid pixels) and its validity."""
    if tuple(gt_log.shape[-2:]) == tuple(hw):
        return gt_log, mask.bool()
    m = mask.float()
    s = F.adaptive_avg_pool2d(gt_log * m, hw)
    c = F.adaptive_avg_pool2d(m, hw)
    return s / c.clamp_min(1e-6), c > 0.25


def masked_median(x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-image median of x over mask (B,1,h,w) -> (B,), and whether the image had any valid pixel."""
    flat = torch.where(mask.flatten(1), x.flatten(1).float(), torch.full_like(x.flatten(1).float(), float('nan')))
    med = torch.nanmedian(flat, dim=1).values
    has = mask.flatten(1).any(1)
    return torch.where(has, med, torch.zeros_like(med)), has


def targets(depth: torch.Tensor, mask: torch.Tensor, cfg: LossConfig) -> dict:
    m = mask.bool() & (depth > 0) & torch.isfinite(depth)
    gt_log = torch.where(m, depth.clamp_min(EPS).log(), torch.zeros_like(depth))
    return {'gt_log': gt_log, 'mask': m, 'band': edge_band(gt_log, m, cfg.edge_threshold)}


def compute_losses(out: dict, tg: dict, cfg: LossConfig, focal: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """``out`` from SGTT.forward (training mode); ``tg`` from ``targets``; ``focal`` (B,) true fx in input pixels
    for samples with known intrinsics (rows <= 0 are ignored)."""
    gt_log, m, band = tg['gt_log'], tg['mask'], tg['band']
    pred = out['log_depth'].float()
    T: dict[str, torch.Tensor] = {}
    T['metric'] = l1_log(pred, gt_log, m)
    T['silog'] = silog(pred, gt_log, m, cfg.silog_lambda)
    T['grad'] = gradient_matching(pred, gt_log, m, cfg.grad_scales)
    T['edge'] = per_image_mean((pred - gt_log).abs(), band) if band.any() else pred.sum() * 0.0
    half = out['half_log_depth'].float()
    hw2 = tuple(half.shape[-2:])
    g2, m2 = downsample_log(gt_log, m, hw2)
    T['coarse'] = l1_log(half, g2, m2)
    if 'global_log_scale' in out:
        r, s, g = out['rel_log_depth'].float(), out['local_log_scale'].float(), out['global_log_scale'].float()
        shape = (r + s).detach()
        offset, has = masked_median(g2 - shape, m2)
        T['scale'] = ((g - offset).abs() * has).sum() / has.sum().clamp_min(1)
        T['rel'] = silog(r, g2, m2, cfg.silog_lambda)
        T['local'] = s.square().mean()
        if focal is not None and 'focal_est' in out:
            ok = focal > 0
            err = (out['focal_est'].float().clamp_min(1e-3).log() - focal.float().clamp_min(1e-3).log()).abs()
            T['camera'] = (err * ok).sum() / ok.sum().clamp_min(1)
        T['diag_scale_err'] = ((g - offset).abs() * has).sum().detach() / has.sum().clamp_min(1)
        T['diag_local_abs'] = s.abs().mean().detach()
    if 'assign' in out:
        A = out['assign'].float()                              # (B, M, h, w), 0 on invalid planes
        lz = out['plane_log_depth'].float()
        any_v = out['surface_any_valid'] & m2
        err_k = (lz - g2).abs().clamp(max=cfg.surface_tau)
        T['surface'] = per_image_mean((A * err_k).sum(1, keepdim=True), any_v)
        e_s = (out['surface_log_depth'].float() - g2).abs().detach()
        e_d = (out['direct_log_depth'].float() - g2).abs().detach()
        target = torch.sigmoid((e_d - e_s) / cfg.gate_temp)
        bce = F.binary_cross_entropy_with_logits(out['gate_logit'].float(), target, reduction='none')
        T['gate'] = per_image_mean(bce, any_v)
        M = A.shape[1]
        usage = A.sum((2, 3)) / A.sum((1, 2, 3)).clamp_min(1e-6)[:, None]     # (B, M), sums to 1
        u = usage.mean(0)
        T['balance'] = 1 - (-(u * u.clamp_min(1e-8).log()).sum()) / math.log(M)
        p = torch.cat((out['plane_normals'].float(), out['plane_rel_offset'].float()[..., None]), -1)   # (B, M, 4)
        d2 = (p[:, :, None] - p[:, None]).square().sum(-1)
        off = 1 - torch.eye(M, device=p.device)
        T['repel'] = (torch.exp(-d2 / 0.05) * off).sum((1, 2)).mean() / (M * (M - 1))
        T['diag_gate_mean'] = (out['gate'].float() * m2).sum().detach() / m2.sum().clamp_min(1)
        T['diag_usage_entropy'] = (1 - T['balance']).detach()
        T['diag_valid_frac'] = out['plane_valid'].float().mean().detach()
    if 'log_b' in out:
        lb = out['log_b'].float()
        d = (pred - gt_log).abs().detach()
        T['uncertainty'] = per_image_mean(d * torch.exp(-lb) + lb, m)
    total = pred.new_zeros(())
    for k, v in T.items():
        if not k.startswith('diag_'):
            total = total + getattr(cfg, k) * v
    T['total'] = total
    T['diag_abs_rel'] = per_image_mean(((pred.exp() - gt_log.exp()).abs() / gt_log.exp().clamp_min(EPS)).detach(), m)
    return T
