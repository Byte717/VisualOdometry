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

Optional ``normal`` (weight 0 = off, not computed): camera-ray-aware surface-normal consistency, see
``surface_normal_loss``. How it differs from ``grad``: ``grad`` is an L1 match of the multi-scale 1-pixel log-depth
gradients, camera-free, spread over every valid pixel pair INCLUDING depth jumps. The normal term is an ANGULAR error
between surface orientations computed with the camera intrinsics (the same log-depth gradient error costs more where the
focal length is longer), over a 2-pixel baseline, and only where the ground-truth neighbourhood is a smooth, valid,
non-grazing surface: it never trains across object boundaries. Normals are invariant to the global scale, so this term
carries NO metric-scale information (that is the job of ``metric`` / ``scale``); it targets surface orientation.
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


def _smooth_neighbours(gt_log: torch.Tensor, step: int, jump: float) -> torch.Tensor:
    """(B,1,H,W) bool: the four neighbours at +-``step`` px all lie within ``jump`` (log units) of the centre pixel."""
    s = step
    ok = torch.zeros_like(gt_log, dtype=torch.bool)
    c = gt_log[..., s:-s, s:-s]
    ok[..., s:-s, s:-s] = (((gt_log[..., s:-s, 2 * s:] - c).abs() < jump) & ((gt_log[..., s:-s, :-2 * s] - c).abs() < jump)
                           & ((gt_log[..., 2 * s:, s:-s] - c).abs() < jump) & ((gt_log[..., :-2 * s, s:-s] - c).abs() < jump))
    return ok


def surface_normal_loss(pred_log: torch.Tensor, gt_log: torch.Tensor, mask: torch.Tensor, band: torch.Tensor,
                        camera: torch.Tensor, cfg: LossConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean (1 - cos) between the normals of the predicted and the ground-truth point clouds, and the mean angular
    error in degrees (detached diagnostic).

    * Both point clouds are Z * ray(u, v; K) with the sample's own intrinsics ``camera`` (B,4) = (fx, fy, cx, cy) in the
      crop's pixels (zoom / crop / flip already applied to K); rows with fx <= 0 (no calibration) are skipped.
    * Normals use central differences over +-``normal_step`` px (``geometry.normals_from_depth``).
    * Ground-truth normals are computed under ``no_grad`` from detached tensors: no gradient reaches a target.
    * A pixel counts only if GT is valid at the centre and all 4 neighbours, each neighbour within ``normal_jump`` of the
      centre in log depth, the pixel is not inside the 2-px band around a GT depth discontinuity, the GT depth is within
      [0.05, ``normal_max_depth``] m and the GT surface is not grazing (|n . unit ray| >= ``normal_min_cos``). The
      predicted normal at such a pixel depends only on predicted depth inside the same +-step window, so no
      supervision crosses an object boundary and a predicted edge is never smoothed by this term.
    * An image needs ``normal_min_pixels`` valid pixels. Empty selection -> 0 with a valid graph.
    """
    from .geometry import normals_from_depth, rays
    s = int(cfg.normal_step)
    ok_cam = camera[:, 0] > 0
    safe_cam = torch.where(ok_cam[:, None], camera.float(), camera.new_tensor([1.0, 1.0, 0.0, 0.0]).expand_as(camera))
    z_pred = pred_log.float().clamp(-6.0, 7.0).exp()
    with torch.no_grad():
        m = mask.bool()
        z_gt = gt_log.detach().float().exp() * m
        n_gt, nb = normals_from_depth(z_gt, safe_cam, m, step=s)
        ray = rays(safe_cam, tuple(z_gt.shape[-2:]), tuple(z_gt.shape[-2:]))
        cos_inc = (n_gt * ray).sum(1, keepdim=True).abs() / ray.norm(dim=1, keepdim=True)
        use = (nb & _smooth_neighbours(gt_log.detach().float(), s, cfg.normal_jump) & ~band.bool()
               & (z_gt <= cfg.normal_max_depth) & (z_gt >= 0.05) & (cos_inc >= cfg.normal_min_cos) & ok_cam[:, None, None, None])
        enough = use.flatten(1).sum(1) >= cfg.normal_min_pixels
        use = use & enough[:, None, None, None]
    n_pred, _ = normals_from_depth(z_pred, safe_cam, None, step=s)
    cos = (n_pred * n_gt).sum(1, keepdim=True).clamp(-1.0, 1.0)
    loss = per_image_mean(1.0 - cos, use)
    deg = per_image_mean(torch.rad2deg(torch.acos(cos.detach().clamp(-1 + 1e-6, 1 - 1e-6))), use).detach()
    return loss, deg


def compute_losses(out: dict, tg: dict, cfg: LossConfig, focal: torch.Tensor | None = None,
                   camera: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """``out`` from SGTT.forward (training mode); ``tg`` from ``targets``; ``focal`` (B,) true fx in input pixels
    for samples with known intrinsics (rows <= 0 are ignored). ``camera`` (B,4) intrinsics, only used by the optional
    ``normal`` term (it also serves models that do not receive K: the loss uses K, the network does not)."""
    gt_log, m, band = tg['gt_log'], tg['mask'], tg['band']
    pred = out['log_depth'].float()
    T: dict[str, torch.Tensor] = {}
    T['metric'] = l1_log(pred, gt_log, m)
    T['silog'] = silog(pred, gt_log, m, cfg.silog_lambda)
    T['grad'] = gradient_matching(pred, gt_log, m, cfg.grad_scales)
    T['edge'] = per_image_mean((pred - gt_log).abs(), band) if band.any() else pred.sum() * 0.0
    if cfg.normal > 0 and camera is not None:
        T['normal'], T['diag_normal_deg'] = surface_normal_loss(pred, gt_log, m, band, camera, cfg)
    if 'refine_residual' in out:                               # diagnostics of the refinement (never summed)
        rho = out['refine_residual'].detach().float()
        T['diag_refine_abs'] = rho.abs().mean()
        T['diag_refine_shift'] = rho.mean((1, 2, 3)).abs().mean()      # |image-mean residual|: refiner-induced scale drift
        if 'refine_gate' in out:
            T['diag_refine_gate_mean'] = out['refine_gate'].detach().float().mean()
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
