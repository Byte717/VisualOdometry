"""Two independent interventions before the pretrained MoGe heads."""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


def zero(module):
    nn.init.zeros_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)
    return module


def project(cin, width):
    return nn.Sequential(nn.Conv2d(cin, width, 1), nn.GroupNorm(8, width), nn.GELU())


def cells(x):
    """B,C,2H,2W -> B,C,4,H,W in TL,TR,BL,BR order."""
    return F.pixel_unshuffle(x, 2).unflatten(1, (x.shape[1], 4))


def expand(x):
    return x.repeat_interleave(2, -2).repeat_interleave(2, -1)


class SplitFusion(nn.Module):
    """Route patch content to metric and shape paths, subpatch contrast only to geometry."""

    def __init__(self, dim, aux_dim, width, mode, detail=True, scale=True):
        super().__init__()
        if mode not in ('concat', 'gate', 'attention'):
            raise ValueError(mode)
        self.mode = mode
        self.query = project(dim, width)
        self.local = project(aux_dim, width)
        self.mix = project(width*2, width)
        if mode == 'attention':
            self.key = nn.Conv2d(width, width, 1, bias=False)
        if mode == 'gate':
            self.gate = nn.Conv2d(width*2, width, 1)
        self.geometry = zero(nn.Conv2d(width, dim, 1))
        self.scale = zero(nn.Linear(width, dim)) if scale else None
        self.detail = zero(nn.Conv2d(width, 256, 1, bias=False)) if detail else None

    def forward(self, features, cls, dense):
        q, v = self.query(features), self.local(dense)
        patches = cells(v)
        mean = patches.mean(2)
        if self.mode == 'attention':
            scores = (q.unsqueeze(2) * cells(self.key(v))).sum(1, keepdim=True)
            alpha = (scores / math.sqrt(q.shape[1])).softmax(2)
            pooled = (patches * alpha).sum(2)
        else:
            pooled = mean
        pair = torch.cat((q, pooled), dim=1)
        context = self.mix(pair)
        if self.mode == 'gate':
            context = context * self.gate(pair).sigmoid()
        if self.scale is not None:
            cls = cls + self.scale(context.mean((-2, -1)))
        fine = None
        if self.detail is not None:
            # Re-centre AFTER gating: a constant tile cannot change the low-frequency path.
            contrast = v - expand(mean)
            fine = contrast * (v * expand(context)).mean(1, keepdim=True).sigmoid()
            fine = self.detail(fine - expand(cells(fine).mean(2)))
        return features + self.geometry(context), cls, fine, {}


def transport(x, prob, spacing):
    """Four-neighbour mixing restrained by W1 distance between log-depth distributions."""
    cdf = prob.cumsum(1)
    total, mass = x, 1.
    for axis in (-1, -2):
        # Each undirected edge contributes in both directions, no wraparound.
        dist = cdf.diff(dim=axis).abs().sum(1, keepdim=True) * spacing
        w = torch.exp(-dist / 0.15)
        left, right = ((0, 1, 0, 0), (1, 0, 0, 0)) if axis == -1 else ((0, 0, 0, 1), (0, 0, 1, 0))
        count = x.shape[axis]-1
        total = total + F.pad(w*x.narrow(axis, 1, count), left) + F.pad(w*x.narrow(axis, 0, count), right)
        mass = mass + F.pad(w, left) + F.pad(w, right)
    return total / mass


class OrderedDecoder(nn.Module):
    """A shared discrete metric distribution controls message passing and two moment readouts."""

    def __init__(self, dim, width, bins=48, routing=True, moments=True):
        super().__init__()
        self.routing, self.moments = routing, moments
        self.register_buffer('centres', torch.linspace(math.log(.1), math.log(200.), bins))
        self.image = project(dim, width)
        self.scene = nn.Linear(dim, width)
        self.lift = nn.Sequential(nn.Conv2d(width, 4*width, 3, padding=1), nn.PixelShuffle(2),
                                  nn.GroupNorm(8, width), nn.GELU())
        self.logits = nn.Conv2d(width, bins, 1)
        self.mix = project(width+bins+2, width)
        self.geometry = zero(nn.Conv2d(width, 256, 1))
        self.scale = zero(nn.Linear(width, dim))

    def forward(self, features, cls, dense=None):
        x = self.lift(self.image(features) + self.scene(cls)[:, :, None, None])
        logits = self.logits(x).float()
        prob = logits.softmax(1)
        z = self.centres.exp()[None, :, None, None]
        depth = (prob*z).sum(1, keepdim=True)
        inv = (prob/z).sum(1, keepdim=True)
        if self.routing:
            x = transport(x, prob, self.centres[1]-self.centres[0])
        stats = torch.cat((depth.log(), inv.log()), 1) if self.moments else x[:, :2]
        y = self.mix(torch.cat((x, prob, stats), 1))
        aux = {'bin_logits': logits, 'bin_centres': self.centres, 'mean_depth': depth[:, 0],
               'mean_inverse': inv[:, 0]}
        return features, cls + self.scale(y.mean((-2, -1))), self.geometry(y), aux


def distribution_loss(output, batch):
    """Soft-bin cross entropy on *metric* pixels. Accumulate target histograms, not full-res logits."""
    logits, centres = output['bin_logits'], output['bin_centres']
    b, n, h, w = logits.shape
    gt = batch['depth']
    valid = torch.isfinite(gt) & (gt > 0) & batch['depth_mask_fin'].bool()
    valid = valid & torch.as_tensor(batch['is_metric'], device=gt.device).bool().view(b, 1, 1)
    coord = ((torch.where(valid, gt, 1.).log()-centres[0]) / (centres[1]-centres[0])).clamp(0, n-1)
    lo = coord.long().clamp_max(n-2)
    frac = coord-lo
    row, col = (torch.arange(sz, device=gt.device) for sz in gt.shape[-2:])
    cell = ((row+.5)*h/len(row)).long()[:, None]*w + ((col+.5)*w/len(col)).long()
    target = logits.new_zeros(b, n*h*w)
    for idx, weight in ((lo, 1-frac), (lo+1, frac)):
        target.scatter_add_(1, (idx*h*w+cell).flatten(1), (weight*valid).flatten(1))
    loss = -(target.view_as(logits)*logits.log_softmax(1)).sum((1, 2, 3))
    return (loss / valid.sum((1, 2)).clamp_min(1)).mean()
