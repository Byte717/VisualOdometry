"""Masked losses and training-query sampling. Every term returns a finite scalar even for empty masks.

Depth is compared in log space, which keeps the 0.05-300 m range of mixed
indoor/outdoor data balanced: an error of 10% costs the same at 1 m and at 100 m.
The ratio target S(q, z) = min(q/z, z/q) = exp(-|log q - log z|) is also
scale-invariant (S(cq, cz) = S(q, z)), so near-field and far-field pixels carry
the same weight in the similarity loss.

Terms (all logged; ``total`` is the weighted sum, ``diag_*`` are never summed):

* ``l1log``  |log z_hat - log z| of the final (refined) depth, per-image mean
* ``silog``  scale-invariant log loss of the final depth, per image
* ``grad``   multi-scale log-depth gradient matching of the final depth
* ``coarse`` l1log of the pre-refiner depth (the curve-fit depth for query heads)
* ``ratio``  MSE between predicted S(q) and min(q/z, z/q) at sampled pixels and queries
* ``consistency`` (optional) curve residual min_j E_j of the fit: responses
  should lie on the ideal ratio-curve family
* ``aux``    (optional) l1log of an auxiliary direct head; never used as output
* ``dist``   (legacy bins only) soft cross-entropy toward a Gaussian over log-bins

Because the final depth of the query heads is a differentiable function of
the predicted responses (``model.CurveFit``), ``l1log``/``silog``/``grad``/
``coarse`` backpropagate through the curve fit into the query decoder.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from .model import sample_maps

EPS = 1e-6


@dataclass
class LossConfig:
    l1log: float = 1.0
    silog: float = 1.0
    silog_lambda: float = 0.85
    grad: float = 0.5
    grad_scales: int = 4
    coarse: float = 0.2
    ratio: float = 0.0
    ratio_pixels: int = 4096        # sampled per image
    edge_boost: float = 3.0         # pixels within 1 px of a GT depth edge are drawn (1 + edge_boost) x as often
    edge_threshold: float = 0.1     # |delta log z| between neighbours that counts as a depth edge (~10%)
    consistency: float = 0.0
    aux: float = 0.0
    dist: float = 0.0
    # ---- training queries (per image) ----
    recovery_queries: int = 24      # GT-independent, stratified log-uniform over the global range: used for the depth fit
    domain_queries: int = 4         # log-uniform over this image's own depth range
    near_queries: int = 4           # at GT depths of random pixels, log-normal jitter
    near_sigma: float = 0.1
    edge_queries: int = 4           # at either side of a GT depth edge, or between them
    pair_queries: int = 4           # +-delta pairs around a GT depth (distinguish nearby hypotheses)
    pair_delta: tuple[float, float] = (0.05, 0.35)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def supervision_queries(self) -> int:
        return self.domain_queries + self.near_queries + self.edge_queries + 2 * (self.pair_queries // 2)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(x.dtype)
    return (x * m).sum() / m.sum().clamp_min(1.0)


def _per_image_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over valid pixels of each image, then over images that have any (each image weighs the same)."""
    m = mask.to(x.dtype).flatten(1)
    n = m.sum(1)
    per = (x.flatten(1) * m).sum(1) / n.clamp_min(1)
    has = (n > 0).to(x.dtype)
    return (per * has).sum() / has.sum().clamp_min(1)


def l1_log(pred_log: torch.Tensor, gt_log: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return _per_image_mean((pred_log - gt_log).abs(), mask)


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


def depth_edges(gt_log: torch.Tensor, mask: torch.Tensor, threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
    """GT depth edges (B,1,H,W) bool, and the log-depth of each pixel's stronger right/down neighbour."""
    m = mask.bool()
    gx = torch.zeros_like(gt_log)
    gy = torch.zeros_like(gt_log)
    gx[..., :, :-1] = torch.where(m[..., :, 1:] & m[..., :, :-1], gt_log[..., :, 1:] - gt_log[..., :, :-1], 0.0)
    gy[..., :-1, :] = torch.where(m[..., 1:, :] & m[..., :-1, :], gt_log[..., 1:, :] - gt_log[..., :-1, :], 0.0)
    use_x = gx.abs() >= gy.abs()
    step = torch.where(use_x, gx, gy)
    return (step.abs() > threshold) & m, gt_log + step


def sample_pixels(mask: torch.Tensor, count: int, weights: torch.Tensor | None = None,
                  generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Random valid flat pixel indices (B, P) and a (B, P) validity flag for images with too few valid pixels."""
    flat = mask.flatten(1).float()
    w = flat if weights is None else flat * weights.flatten(1).float()
    idx = torch.multinomial(w + 1e-12, count, replacement=True, generator=generator)  # 1e-12: no all-zero rows
    ok = flat.gather(1, idx) > 0
    return idx, ok


def _rand(shape, like: torch.Tensor, generator=None) -> torch.Tensor:
    return torch.rand(shape, device=like.device, generator=generator)


def sample_queries(gt_log: torch.Tensor, mask: torch.Tensor, edge: torch.Tensor, neighbour_log: torch.Tensor,
                   dmin: torch.Tensor, dmax: torch.Tensor, cfg: LossConfig, log_min: float, log_max: float,
                   generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Training queries in meters: (recovery (B,Qr), supervision (B,Qs)). Independent of any corner detector.

    Recovery queries never look at the ground truth (they are what inference
    will use, so the depth fit cannot be helped by GT-placed queries). The
    supervision queries do, and only receive the similarity loss.
    """
    B, dev = gt_log.shape[0], gt_log.device
    Qr = cfg.recovery_queries
    u = (torch.arange(Qr, device=dev) + _rand((B, Qr), gt_log, generator)) / Qr       # stratified
    recovery = (log_min + u * (log_max - log_min)).exp()
    lg, m = gt_log.flatten(1), mask.flatten(1)
    has = m.any(1, keepdim=True)
    parts = []
    if cfg.domain_queries:
        pix, ok = sample_pixels(mask, 256, generator=generator)
        v = torch.where(ok, lg.gather(1, pix), torch.full_like(pix, float('nan'), dtype=lg.dtype))
        lo = torch.nanquantile(v, 0.02, dim=1, keepdim=True) - math.log(2)
        hi = torch.nanquantile(v, 0.98, dim=1, keepdim=True) + math.log(2)
        lo = torch.where(torch.isfinite(lo), lo, dmin.clamp_min(1e-3).log()[:, None].to(lo))
        hi = torch.where(torch.isfinite(hi), hi, dmax.log()[:, None].to(hi))
        lo, hi = lo.clamp(log_min, log_max), hi.clamp(log_min, log_max)
        parts.append(lo + _rand((B, cfg.domain_queries), lg, generator) * (hi - lo))
    if cfg.near_queries:
        pix, _ = sample_pixels(mask, cfg.near_queries, generator=generator)
        noise = torch.randn(B, cfg.near_queries, device=dev, generator=generator)
        parts.append(lg.gather(1, pix) + cfg.near_sigma * noise)
    if cfg.edge_queries:
        pix, _ = sample_pixels(mask, cfg.edge_queries, weights=edge.float() + 1e-4, generator=generator)
        a, b = lg.gather(1, pix), neighbour_log.flatten(1).gather(1, pix)
        choice = torch.randint(0, 3, a.shape, device=dev, generator=generator)
        parts.append(torch.where(choice == 0, a, torch.where(choice == 1, b, (a + b) / 2)))
    if cfg.pair_queries // 2:
        n = cfg.pair_queries // 2
        pix, _ = sample_pixels(mask, n, generator=generator)
        lo_d, hi_d = cfg.pair_delta
        delta = lo_d + (hi_d - lo_d) * _rand((B, n), lg, generator)
        centre = lg.gather(1, pix)
        parts.append(torch.stack((centre + delta, centre - delta), -1).flatten(1))
    if not parts:
        return recovery, recovery[:, :0]
    sup = torch.cat(parts, 1)
    fallback = log_min + _rand(sup.shape, lg, generator) * (log_max - log_min)
    sup = torch.where(has & torch.isfinite(sup), sup, fallback).clamp(log_min, log_max)
    return recovery, sup.exp()


def make_targets(gt: torch.Tensor, mask: torch.Tensor, dmin: torch.Tensor, dmax: torch.Tensor, cfg: LossConfig,
                 log_min: float, log_max: float, queries: bool = True,
                 generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
    """Masks, log targets, depth edges, and (optionally) the training queries for a batch. ``gt`` (B,1,H,W) meters."""
    gt = gt.float()
    mask = mask.bool() & torch.isfinite(gt) & (gt >= math.exp(log_min)) & (gt <= math.exp(log_max))
    gt_log = torch.where(mask, gt.clamp_min(EPS), torch.ones_like(gt)).log()
    edge, nb = depth_edges(gt_log, mask, cfg.edge_threshold)
    t = {'gt': gt, 'mask': mask, 'gt_log': gt_log, 'edge': edge, 'neighbour_log': nb, 'dmin': dmin, 'dmax': dmax}
    if queries:
        t['recovery_queries'], t['supervision_queries'] = sample_queries(
            gt_log, mask, edge, nb, dmin, dmax, cfg, log_min, log_max, generator)
    return t


def compute_losses(model, out: dict[str, torch.Tensor], targets: dict[str, torch.Tensor], cfg: LossConfig,
                   generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
    """Named loss terms plus 'total' for any head. ``targets`` comes from ``make_targets``."""
    mask, gt_log = targets['mask'], targets['gt_log']
    H, W = gt_log.shape[-2:]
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
    query_head = 'S' in out
    need_pixels = cfg.ratio or (cfg.dist and 'weights' in out and not query_head) or (cfg.aux and 'aux_log_depth' in out)
    if need_pixels:
        band = F.max_pool2d(targets['edge'].float(), 3, 1, 1)
        pixels, ok = sample_pixels(mask, cfg.ratio_pixels, weights=1 + cfg.edge_boost * band, generator=generator)
        z = gt_log.flatten(1).gather(1, pixels)                                       # (B,P) log-depth
        if cfg.ratio:
            if query_head:
                S, log_q = sample_maps(out['S'], pixels, (H, W)), out['queries'].float().clamp_min(1e-4).log()
                n_rec = int(out['num_recovery'])
            else:
                q = torch.cat((targets['recovery_queries'], targets['supervision_queries']), 1)
                S, log_q, n_rec = model.ratio_response(out, q, pixels).float(), q.float().clamp_min(1e-4).log(), q.shape[1]
            target = torch.exp(-(log_q[:, :, None] - z[:, None]).abs())              # min(q/z, z/q)
            err = (S - target).square()
            valid = ok[:, None].expand_as(err)
            terms['ratio'] = _masked_mean(err, valid)
            with torch.no_grad():
                terms['diag_ratio_recovery'] = _masked_mean(err[:, :n_rec], valid[:, :n_rec])
                if err.shape[1] > n_rec:
                    terms['diag_ratio_supervision'] = _masked_mean(err[:, n_rec:], valid[:, n_rec:])
                near = (log_q[:, :, None] - z[:, None]).abs() < 0.2                    # queries within ~20% of the GT depth
                terms['diag_ratio_near'] = _masked_mean(err, valid & near)
        if cfg.aux and 'aux_log_depth' in out:
            aux = sample_maps(out['aux_log_depth'], pixels, (H, W))[:, 0]
            terms['aux'] = _masked_mean((aux - z).abs(), ok)
        if cfg.dist and 'weights' in out and not query_head:
            w = out['weights'].flatten(2)
            w = w.gather(2, pixels[:, None].expand(-1, w.shape[1], -1)).clamp_min(1e-8)   # (B,K,P)
            bins = model.log_bins.view(1, -1, 1)
            sigma = (bins[0, 1, 0] - bins[0, 0, 0]).clamp_min(1e-3)
            soft = torch.softmax(-(bins - z[:, None]).square() / (2 * sigma ** 2), 1)
            terms['dist'] = _masked_mean(-(soft * w.log()).sum(1), ok)
    if cfg.consistency and 'fit_err' in out:
        terms['consistency'] = out['fit_err'].float().mean()
    if query_head:
        with torch.no_grad():
            terms['diag_fit_err'] = out['fit_err'].float().mean()
            terms['diag_fit_std'] = out['fit_std'].float().mean()
            terms['diag_fit_neff'] = out['fit_neff'].float().mean()
            terms['diag_S_query_std'] = out['S'].float().std(1).mean()               # 0 would mean S ignores q
            terms['diag_fit_l1log'] = l1_log(out['coarse_log_depth'].float(), gt_log, mask)
    weights = {'l1log': cfg.l1log, 'silog': cfg.silog, 'grad': cfg.grad, 'coarse': cfg.coarse, 'ratio': cfg.ratio,
               'consistency': cfg.consistency, 'aux': cfg.aux, 'dist': cfg.dist}
    total = sum(weights[k] * v for k, v in terms.items() if k in weights)
    terms['total'] = total if isinstance(total, torch.Tensor) else pred.sum() * 0
    return terms


ABLATIONS = {
    # Primary research model: learned query-conditioned responses, depth recovered by the differentiable fit.
    'query': dict(head='query', loss=dict(ratio=2.0)),
    # + curve-consistency regularization of the fit residual.
    'query_consistency': dict(head='query', loss=dict(ratio=2.0, consistency=0.5)),
    # + auxiliary direct log-depth head on the shared trunk (training signal only; output stays query-derived).
    'query_aux': dict(head='query', model=dict(aux_direct=True), loss=dict(ratio=2.0, aux=0.1)),
    # Similarity maps only (no depth loss through the fit, no refiner): tests whether training the
    # recovered depth matters.
    'query_ratio_only': dict(head='query', model=dict(refiner=False),
                             loss=dict(ratio=2.0, l1log=0.0, silog=0.0, grad=0.0, coarse=0.0)),
    # Structured mixture responses, same fit and losses as 'query'.
    'mixture': dict(head='mixture', loss=dict(ratio=2.0)),
    # Experimental decoders (same losses as 'query'; see model.py). One flag differs between A and B; C has both.
    'ray_query': dict(head='query', model=dict(camera_rays=True), loss=dict(ratio=2.0)),
    'spatial_query': dict(head='query', model=dict(spatial_query=True), loss=dict(ratio=2.0)),
    'geospatial_query': dict(head='query', model=dict(camera_rays=True, spatial_query=True), loss=dict(ratio=2.0)),
    # Original V2 baselines, unchanged loss weights.
    'direct': dict(head='direct', loss=dict(ratio=0.0, dist=0.0)),
    'direct_ratio': dict(head='direct', loss=dict(ratio=0.5, dist=0.0)),
    'bins_ratio': dict(head='bins', loss=dict(ratio=0.5, dist=0.1)),
}
