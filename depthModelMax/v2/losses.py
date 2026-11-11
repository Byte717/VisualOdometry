"""Masked depth losses. Every term returns a finite scalar even for empty masks.

Predictions and targets are compared in log-depth, which handles the
0.05-300 m range of mixed indoor/outdoor data without one dataset dominating.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

EPS = 1e-6


@dataclass
class LossConfig:
    l1log: float = 1.0      # direct metric supervision: |log z_hat - log z|
    silog: float = 1.0      # scale-invariant log loss (Eigen et al.)
    silog_lambda: float = 0.85
    grad: float = 0.5       # multi-scale log-depth gradient matching (sharp edges)
    grad_scales: int = 4
    ratio: float = 0.0      # ratio-response supervision on sampled pixels/queries
    ratio_queries: int = 16
    ratio_pixels: int = 2048
    dist: float = 0.0       # bins head only: soft cross-entropy on log-depth bins
    coarse: float = 0.2     # keep the pre-refiner map metric too

    def to_dict(self) -> dict:
        return asdict(self)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(x.dtype)
    return (x * m).sum() / m.sum().clamp_min(1.0)


def l1_log(pred_log: torch.Tensor, gt_log: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return _masked_mean((pred_log - gt_log).abs(), mask)


def silog(pred_log: torch.Tensor, gt_log: torch.Tensor, mask: torch.Tensor, lam: float = 0.85) -> torch.Tensor:
    """Per-image sqrt(E[d^2] - lam E[d]^2), averaged over images that have valid pixels."""
    d = (pred_log - gt_log) * mask
    n = mask.flatten(1).sum(1)
    mean = d.flatten(1).sum(1) / n.clamp_min(1)
    sq = d.square().flatten(1).sum(1) / n.clamp_min(1)
    value = (sq - lam * mean.square()).clamp_min(0) + EPS  # >= (1-lam)E[d^2] >= 0 mathematically; clamp guards rounding
    per_image = value.sqrt()
    has = (n > 0).to(per_image.dtype)
    return (per_image * has).sum() / has.sum().clamp_min(1)


def gradient_matching(pred_log: torch.Tensor, gt_log: torch.Tensor, mask: torch.Tensor, scales: int = 4) -> torch.Tensor:
    """Match log-depth gradients at several scales (MiDaS-style), only where both neighbours are valid."""
    total = pred_log.new_zeros(())
    diff = (pred_log - gt_log) * mask
    m = mask.to(pred_log.dtype)
    for s in range(scales):
        step = 2 ** s
        d, mm = diff[..., ::step, ::step], m[..., ::step, ::step]
        gx = (d[..., :, 1:] - d[..., :, :-1]).abs() * mm[..., :, 1:] * mm[..., :, :-1]
        gy = (d[..., 1:, :] - d[..., :-1, :]).abs() * mm[..., 1:, :] * mm[..., :-1, :]
        count = (mm[..., :, 1:] * mm[..., :, :-1]).sum() + (mm[..., 1:, :] * mm[..., :-1, :]).sum()
        total = total + (gx.sum() + gy.sum()) / count.clamp_min(1)
    return total / scales


def sample_pixels(mask: torch.Tensor, count: int, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Random valid flat pixel indices (B, P) and a (B, P) validity flag for images with too few valid pixels."""
    B = mask.shape[0]
    flat = mask.flatten(1).float()
    weights = flat + 1e-12  # avoid all-zero rows in multinomial
    idx = torch.multinomial(weights, count, replacement=True, generator=generator)
    ok = flat.gather(1, idx) > 0
    return idx, ok


def ratio_queries(gt: torch.Tensor, mask: torch.Tensor, pixels: torch.Tensor, n: int,
                  dmin: torch.Tensor, dmax: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Half the queries at real depths in the image (diverse, like train/train.py), half log-uniform in the dataset range."""
    B = gt.shape[0]
    half = n // 2
    pick = torch.randint(0, pixels.shape[1], (B, half), device=gt.device, generator=generator)
    at_pixels = gt.flatten(1).gather(1, pixels.gather(1, pick))
    u = torch.rand(B, n - half, device=gt.device, generator=generator)
    lo, hi = dmin.clamp_min(0.05).log()[:, None], dmax.log()[:, None]
    uniform = (lo + u * (hi - lo)).exp()
    q = torch.cat((at_pixels, uniform), 1)
    return torch.where(q > 0, q, uniform.mean(1, keepdim=True).expand_as(q))


def compute_losses(model, out: dict[str, torch.Tensor], gt: torch.Tensor, mask: torch.Tensor,
                   dmin: torch.Tensor, dmax: torch.Tensor, cfg: LossConfig) -> dict[str, torch.Tensor]:
    """Return a dict of named loss terms plus 'total'. ``gt`` (B,1,H,W) meters, ``mask`` (B,1,H,W) bool."""
    mask = mask & (gt > 0)
    gt_log = torch.where(mask, gt.clamp_min(EPS), torch.ones_like(gt)).log()
    pred = out['log_depth'].float()
    terms: dict[str, torch.Tensor] = {}
    if cfg.l1log:
        terms['l1log'] = l1_log(pred, gt_log, mask)
    if cfg.silog:
        terms['silog'] = silog(pred, gt_log, mask, cfg.silog_lambda)
    if cfg.grad:
        terms['grad'] = gradient_matching(pred, gt_log, mask, cfg.grad_scales)
    if cfg.coarse and 'coarse_log_depth' in out:
        terms['coarse'] = l1_log(out['coarse_log_depth'].float(), gt_log, mask)
    if cfg.ratio or (cfg.dist and 'weights' in out):
        pixels, ok = sample_pixels(mask, cfg.ratio_pixels)
        if cfg.ratio:
            q = ratio_queries(gt, mask, pixels, cfg.ratio_queries, dmin, dmax)
            z = gt.flatten(1).gather(1, pixels).clamp_min(EPS)                       # (B,P)
            target = torch.minimum(q[:, :, None] / z[:, None], z[:, None] / q[:, :, None])
            pred_r = model.ratio_response(out, q, pixels)                           # (B,Q,P)
            terms['ratio'] = _masked_mean((pred_r - target).square(), ok[:, None].expand_as(target))
        if cfg.dist and 'weights' in out:
            w = out['weights'].flatten(2)
            w = w.gather(2, pixels[:, None].expand(-1, w.shape[1], -1)).clamp_min(1e-8)   # (B,K,P)
            bins = model.log_bins.view(1, -1, 1)
            sigma = (bins[0, 1, 0] - bins[0, 0, 0]).clamp_min(1e-3)
            lz = gt_log.flatten(1).gather(1, pixels)[:, None]
            soft = torch.softmax(-(bins - lz).square() / (2 * sigma ** 2), 1)
            ce = -(soft * w.log()).sum(1)                                            # (B,P)
            terms['dist'] = _masked_mean(ce, ok)
    weights = {'l1log': cfg.l1log, 'silog': cfg.silog, 'grad': cfg.grad, 'coarse': cfg.coarse,
               'ratio': cfg.ratio, 'dist': cfg.dist}
    total = sum(weights[k] * v for k, v in terms.items())
    terms['total'] = total if isinstance(total, torch.Tensor) else pred.sum() * 0
    return terms


ABLATIONS = {
    # The three requested ablation settings. All share the backbone/decoder/refiner.
    'direct': dict(head='direct', loss=dict(ratio=0.0, dist=0.0)),
    'direct_ratio': dict(head='direct', loss=dict(ratio=0.5, dist=0.0)),
    'bins_ratio': dict(head='bins', loss=dict(ratio=0.5, dist=0.1)),
}
