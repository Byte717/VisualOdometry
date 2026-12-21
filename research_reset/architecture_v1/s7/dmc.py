"""Dense metric consensus (DMC): per-cell distributions over log metric depth -> one global log scale for MoGe's map.

Notation (all logs natural, depth in metres):
  ℓ_k             K bin centres, uniform in log depth on [log 0.1, log 200], spacing Δ
  p_i             softmax over bins at token cell i (a categorical distribution, trained with cross-entropy)
  μ_i = Σ_k p_ik ℓ_k                       expected log depth of cell i
  v_i = Σ_k p_ik (ℓ_k − μ_i)² + Δ²/12       predicted variance (+ within-bin variance of a uniform bin)
  ρ_i = mean over model-valid pixels of cell i of log r,   r = z + t (MoGe relative depth)
  l_i = μ_i − ρ_i                          local log scale
  uniform:  ĝ = mean_i l_i
  weighted: ĝ = Σ_i w_i l_i / Σ_i w_i,   w_i = min(1/v_i, clip · median_j 1/v_j)
  metric depth = exp(ĝ) · r

Worked example: two valid cells with μ = (log 2, log 4), ρ = (log 1, log 2.2), v = (0.01, 0.04). Then l = (0.693, 0.598),
uniform ĝ = 0.646 (scale 1.91), weighted w = (100, 25) gives ĝ = (69.3 + 14.95)/125 = 0.674 (scale 1.96).
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

LO, HI, BINS = math.log(0.1), math.log(200.), 64


def centres(device=None, bins=BINS):
    return torch.linspace(LO, HI, bins, device=device)


def cell_index(H, W, h, w, device=None):
    """Label pixel -> token cell index (row-major), using pixel centres."""
    rows = ((torch.arange(H, device=device)+.5)*h/H).long().clamp_max(h-1)
    cols = ((torch.arange(W, device=device)+.5)*w/W).long().clamp_max(w-1)
    return rows[:, None]*w+cols[None, :]


def cell_mean(values, valid, h, w):
    """Mean of `values` over `valid` label pixels per cell, and the valid fraction. values/valid: (H, W)."""
    H, W = values.shape
    idx = cell_index(H, W, h, w, values.device).flatten()
    v = valid.flatten().float()
    total = torch.zeros(h*w, device=values.device).index_add_(0, idx, torch.where(valid, values, 0.).flatten()*v)
    count = torch.zeros(h*w, device=values.device).index_add_(0, idx, v)
    pixels = torch.zeros(h*w, device=values.device).index_add_(0, idx, torch.ones_like(v))
    return (total/count.clamp_min(1)).view(h, w), (count/pixels.clamp_min(1)).view(h, w), count.view(h, w)


def cell_targets(gt, h, w, bins=BINS):
    """Per-cell two-hot histogram of GT log depth (K, h, w) and labelled-pixel count (h, w). gt: (H, W), inf = invalid.

    Out-of-range labels are clamped to the end bins and counted (see `coverage`)."""
    H, W = gt.shape
    c = centres(gt.device, bins)
    valid = torch.isfinite(gt) & (gt > 0)
    coord = ((torch.where(valid, gt, 1.).log()-c[0])/(c[1]-c[0])).clamp(0, bins-1)
    lo = coord.floor().long().clamp_max(bins-2)
    frac = coord-lo
    idx = cell_index(H, W, h, w, gt.device)
    target = torch.zeros(bins*h*w, device=gt.device)
    for b, wt in ((lo, 1-frac), (lo+1, frac)):
        target.index_add_(0, (b*h*w+idx).flatten(), (wt*valid).flatten().float())
    count = torch.zeros(h*w, device=gt.device).index_add_(0, idx.flatten(), valid.flatten().float())
    return target.view(bins, h, w), count.view(h, w)


def coverage(gt):
    valid = torch.isfinite(gt) & (gt > 0)
    z = gt[valid]
    return dict(n=int(valid.sum()), below=int((z < math.exp(LO)).sum()), above=int((z > math.exp(HI)).sum()))


def moments(logits):
    """logits (B, K, h, w) -> μ, v (B, h, w) in float32."""
    logits = logits.float()
    c = centres(logits.device, logits.shape[1])[None, :, None, None]
    p = logits.softmax(1)
    mu = (p*c).sum(1)
    var = (p*(c-mu[:, None])**2).sum(1)+(c[0, 1]-c[0, 0])**2/12
    return mu, var


def consensus(mu, var, rho, valid, mode, clip=10.):
    """Global log scale per image. mu, var, rho: (B, h, w); valid: (B, h, w) bool (needs >= 1 valid cell)."""
    local = mu-rho
    if mode == 'uniform':
        w = valid.float()
    elif mode == 'weighted':
        inv = torch.where(valid, 1/var, torch.zeros_like(var))
        cap = []
        for b in range(inv.shape[0]):
            cap.append(inv[b][valid[b]].median()*clip)
        w = torch.minimum(inv, torch.stack(cap)[:, None, None].detach())*valid
    else:
        raise ValueError(mode)
    if (valid.flatten(1).sum(1) == 0).any():
        raise ValueError('No valid cell for consensus')
    total = w.flatten(1).sum(1)
    g = (w*torch.where(valid, local, 0.)).flatten(1).sum(1)/total
    n_eff = total**2/(w**2).flatten(1).sum(1)
    return g, dict(n_eff=n_eff, nominal_se=(1/total).sqrt() if mode == 'weighted' else None, weights=w)


def cross_entropy(logits, target, count):
    """Mean over images of (−Σ target · log p) / labelled pixels."""
    lp = logits.float().log_softmax(1)
    per = -(target*lp).flatten(1).sum(1)
    return (per/count.flatten(1).sum(1).clamp_min(1)).mean()


class Head(nn.Module):
    def __init__(self, dim=1024, width=256, bins=BINS):
        super().__init__()
        self.image = nn.Sequential(nn.Conv2d(dim, width, 1), nn.GroupNorm(16, width), nn.GELU())
        self.scene = nn.Linear(dim, width)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(16, width), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(16, width)) for _ in range(2))
        self.out = nn.Conv2d(width, bins, 1)
        nn.init.normal_(self.out.weight, std=1e-3)
        nn.init.zeros_(self.out.bias)

    def forward(self, features, cls):
        x = self.image(features.float())+self.scene(cls.float())[:, :, None, None]
        for block in self.blocks:
            x = F.gelu(x+block(x))
        return self.out(x)


def direct_depth(mu, size):
    """Per-pixel metric depth from the expected log depth, bilinear in log space."""
    return F.interpolate(mu[:, None], size, mode='bilinear', align_corners=False)[:, 0].exp()
