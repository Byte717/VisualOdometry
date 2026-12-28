"""Small re-implementations of the STRUCTURES of published single-photo metric depth models, plus the owner's
distance-conditioned head, so that they can be trained on the same data as the experimental arms.

Every arm uses model.Encoder and model.Decoder; arms differ in head, target and loss.  None of them is the original
model (smaller encoder, far less data and fewer steps, pieces left out, see `notes`), so their scores say nothing about
the originals.  Definitions follow the papers: Depth Anything V2 (2406.09414, metric_depth code), MoGe-2 (2507.02546),
Metric3D (2307.10984), UniDepth (2403.18913), AdaBins (2011.14141).  All code here is written for this repository.
"""
from __future__ import annotations

import math
from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F

from research_reset.jepa_r2 import config, geometry
from research_reset.jepa_r2.arms.base import Arm, DenseDepth, grad_loss, log_l1
from research_reset.jepa_r2.model import Decoder, Encoder

CANON_F_OVER_W = 1000.0 / 1064.0            # Metric3D: 1000 px canonical focal at its 1064 px wide input
N_DISTANCES = 64                            # bins and distcond
SOLVE_SAMPLES = 4096                        # moge_like: valid pixels per photo for the scale solve
MIN_SCALE = 1e-3                            # moge_like: a solved scale at or below this is no solution


def _up(x: torch.Tensor, size) -> torch.Tensor:
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


def _metric(depth: torch.Tensor) -> torch.Tensor:
    return depth.clamp(config.MIN_DEPTH, config.MAX_DEPTH)


def _mean_over(values: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Mean of `values` over the entries where `keep` is true; 0 if there are none."""
    k = keep.float()
    return (values * k).sum() / k.sum().clamp_min(1)


def silog(pred: torch.Tensor, depth: torch.Tensor, valid: torch.Tensor, lambd: float) -> torch.Tensor:
    """sqrt(mean g^2 - lambd (mean g)^2) with g = ln depth - ln pred, pooled over the valid pixels of the batch."""
    v = valid.float()
    n = v.sum().clamp_min(1)
    g = (torch.log(depth.clamp_min(1e-3)) - torch.log(pred.clamp_min(1e-3))) * v
    return ((g * g).sum() / n - lambd * (g.sum() / n) ** 2).clamp_min(1e-8).sqrt()


def valid_samples(valid: torch.Tensor, n: int) -> torch.Tensor:
    """(B, H, W) bool -> (B, n) flat indices spread evenly over the valid pixels of each photo.  Unlike a fixed stride,
    this cannot miss sparse or striped depth.  A photo without depth gets an invalid pixel (check valid itself)."""
    rank = valid.flatten(1).float().cumsum(1)                               # float32 counts exactly up to 16 million
    wanted = ((torch.arange(n, device=valid.device, dtype=torch.float32) + 0.5) / n * rank[:, -1:]).floor() + 1
    return torch.searchsorted(rank, wanted.contiguous()).clamp_max(rank.shape[1] - 1)


def scale_align(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor):
    """(B, N) each -> s (B,), solved (B,) bool.  s minimises sum weight |s pred - target|: the median of target / pred
    weighted by weight |pred|.  A row without weight, or whose best s is not positive, is not solved (s is then 1)."""
    safe = torch.where(pred.abs() < 1e-6, torch.full_like(pred, 1e-6), pred)
    ratio, order = (target / safe).sort(dim=1)
    cum = (weight * safe.abs()).gather(1, order).cumsum(1)
    index = (cum < 0.5 * cum[:, -1:]).sum(1, keepdim=True).clamp_max(ratio.shape[1] - 1)
    s = ratio.gather(1, index)[:, 0]
    solved = (weight.sum(1) > 0) & (s > MIN_SCALE)
    return torch.where(solved, s, torch.ones_like(s)), solved


def proposal_norm_loss(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, proposals: int = 32,
                       side: int = 24) -> torch.Tensor:
    """Metric3D's random proposal normalisation loss.  In random crops (0.125 to 0.5 of the image) each map is shifted
    by its own median and divided by its own mean absolute deviation; the two are compared by L1.  Each crop is read on
    a side x side grid of pixels, so that all crops fit in one tensor."""
    B, H, W = pred.shape
    ratio = torch.rand(B, proposals, device=pred.device) * 0.375 + 0.125
    top = torch.rand(B, proposals, device=pred.device) * (1 - ratio)
    left = torch.rand(B, proposals, device=pred.device) * (1 - ratio)
    grid = (torch.arange(side, device=pred.device) + 0.5) / side
    rows = ((top[..., None] + ratio[..., None] * grid) * H).long().clamp(0, H - 1)
    cols = ((left[..., None] + ratio[..., None] * grid) * W).long().clamp(0, W - 1)
    index = (rows[..., :, None] * W + cols[..., None, :]).reshape(B, -1)

    def crops(x):
        return x.flatten(1).gather(1, index).reshape(B, proposals, side * side)

    v = crops(valid.float())
    count = v.sum(-1)
    middle = ((count.long() - 1).clamp_min(0) // 2)[..., None]

    def normalise(x):
        median = torch.where(v > 0, x, torch.full_like(x, 1e6)).sort(-1).values.gather(-1, middle)
        centred = (x - median) * v
        spread = centred.abs().sum(-1, keepdim=True) / count[..., None].clamp_min(1)
        return centred / spread.clamp_min(1e-2)

    err = (normalise(crops(pred)) - normalise(crops(target))).abs().sum(-1) / count.clamp_min(1)
    return _mean_over(err, count >= 2)


def bin_chamfer(centres: torch.Tensor, depth: torch.Tensor, valid: torch.Tensor, samples: int = 2048) -> torch.Tensor:
    """AdaBins' bin-centre density term: squared chamfer distance, both directions, between the (B, K) bin centres and
    the true depths of each photo (`samples` valid pixels of it)."""
    x = depth.flatten(1).gather(1, valid_samples(valid, samples))
    d = (x[:, :, None] - centres[:, None, :]) ** 2
    return _mean_over(d.min(2).values.mean(1) + d.min(1).values.mean(1), valid.flatten(1).any(1))


class DA2Metric(Arm):
    name = 'da2metric'
    notes = ('imitates Depth Anything V2 metric: DPT-style output convs, sigmoid x max depth, SiLog (lambda 0.5); '
             'simplified: shared small neck, DINOv2-S without its relative-depth pretraining or synthetic data')

    def __init__(self, encoder: Encoder):
        super().__init__(encoder)
        self.decoder = Decoder(encoder.dim)
        ch = self.decoder.ch
        self.conv1 = nn.Conv2d(ch, ch // 2, 3, padding=1)
        self.conv2 = nn.Conv2d(ch // 2, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.conv3.weight)
        nn.init.constant_(self.conv3.bias, math.log(2.0 / (config.MAX_DEPTH - 2.0)))         # starts at 2 m

    def depth_of(self, images: torch.Tensor) -> torch.Tensor:
        size = images.shape[-2:]
        y = _up(self.conv1(self.decoder(self.encoder(images), size)), size)
        return config.MAX_DEPTH * torch.sigmoid(self.conv3(F.relu(self.conv2(y)))[:, 0])

    def supervised_loss(self, batch):
        depth = batch['depth']
        valid = batch['valid'] & (depth >= config.MIN_DEPTH) & (depth <= config.MAX_DEPTH)
        loss = silog(self.depth_of(batch['image']), depth, valid, 0.5)
        return loss, {'silog': float(loss.detach())}

    @torch.no_grad()
    def predict(self, batch):
        return _metric(self.depth_of(batch['image']))


class MoGeLike(Arm):
    name = 'moge_like'
    notes = ('imitates MoGe-2: scale-invariant point map (exp remap, 1/z weighted L1 after optimal scale) and a metric-scale '
             'MLP on the class token; simplified: no z-shift, gradient loss instead of local/normal losses, no mask head')

    def __init__(self, encoder: Encoder):
        super().__init__(encoder)
        self.decoder = Decoder(encoder.dim)
        self.points = nn.Conv2d(self.decoder.ch, 3, 3, padding=1)
        nn.init.normal_(self.points.weight, std=1e-3)
        nn.init.zeros_(self.points.bias)
        self.scale = nn.Sequential(nn.Linear(encoder.dim, 128), nn.GELU(), nn.Linear(128, 1))
        nn.init.normal_(self.scale[-1].weight, std=1e-3)
        nn.init.constant_(self.scale[-1].bias, math.log(2.0))                                # starts at 2 m

    def parts(self, images: torch.Tensor):
        """-> point map (B, 3, H, W) up to an unknown scale, ln of the predicted metric scale (B,)."""
        size = images.shape[-2:]
        enc = self.encoder(images)
        raw = _up(self.points(self.decoder(enc, size)), size)
        z = torch.exp(raw[:, 2:].clamp(-4.0, 4.0))
        return torch.cat([raw[:, :2] * z, z], 1), self.scale(enc['cls'])[:, 0].clamp(-4.0, 4.0)

    def supervised_loss(self, batch):
        pred, log_s = self.parts(batch['image'])
        depth, valid = batch['depth'], batch['valid']
        size = depth.shape[-2:]
        target = geometry.rays(batch['K'], size[0], size[1], size) * depth[:, None]          # K only builds the target
        weight = (valid.float() / depth.clamp_min(config.MIN_DEPTH))[:, None].expand_as(pred)
        with torch.no_grad():
            index = valid_samples(valid, SOLVE_SAMPLES)[:, None].expand(-1, 3, -1)
            s, solved = scale_align(*(x.flatten(2).gather(2, index).flatten(1) for x in (pred, target, weight)))
        n = valid.flatten(1).sum(1)
        err = ((s[:, None, None, None] * pred - target).abs() * weight).flatten(1).sum(1) / n.clamp_min(1)
        points = _mean_over(err, solved)                                                     # both terms need s
        metric = _mean_over((log_s - s.log()) ** 2, solved)
        gm = grad_loss(pred[:, 2], depth, valid)                                             # differences: s cancels
        return points + 0.5 * gm + metric, {'points': float(points.detach()), 'grad': float(gm.detach()),
                                            'log_scale_mse': float(metric.detach()), 'solved': float(solved.float().mean())}

    @torch.no_grad()
    def predict(self, batch):
        pred, log_s = self.parts(batch['image'])
        return _metric(log_s.exp()[:, None, None] * pred[:, 2])


class Metric3DLike(DenseDepth):
    """The plain head, trained on depth as a camera of one fixed focal length would see it."""

    name = 'metric3d_like'
    protocol = 'K'
    notes = ('imitates Metric3D: canonical-camera label transform, SiLog (lambda 0.85) + random proposal normalisation loss; '
             'simplified: plain exp head, no iterative refinement, no virtual-normal or pair-wise normal losses')

    @staticmethod
    def to_canonical(K: torch.Tensor, width: int) -> torch.Tensor:
        """(B, 1, 1) factor f_canonical / f: metric depth times this is canonical depth."""
        f = (K[:, 0, 0] * K[:, 1, 1]).sqrt()
        return (CANON_F_OVER_W * width / f)[:, None, None]

    def supervised_loss(self, batch):
        size = batch['image'].shape[-2:]
        pred = self.depth_from(self.encoder(batch['image']), size)                           # canonical depth
        target = batch['depth'] * self.to_canonical(batch['K'], size[1])
        si = silog(pred, target, batch['valid'], 0.85)
        rpn = proposal_norm_loss(pred, target, batch['valid'])
        return si + rpn, {'silog': float(si.detach()), 'rpnl': float(rpn.detach())}

    @torch.no_grad()
    def predict(self, batch):
        size = batch['image'].shape[-2:]
        canonical = self.depth_from(self.encoder(batch['image']), size)
        return _metric(canonical / self.to_canonical(batch['K'], size[1]))


class UniDepthLike(Arm):
    name = 'unidepth_like'
    notes = ('imitates UniDepth v1: camera head predicts K from the class token (encoder gradient stopped), depth is conditioned '
             'on the predicted rays, lambda-MSE on ray angles and ln z; simplified: Fourier ray features concatenated instead '
             'of spherical harmonics with cross-attention, depth loss does not reach the camera head, no two-view consistency loss')
    freqs = (1.0, 2.0, 4.0, 8.0)

    def __init__(self, encoder: Encoder):
        super().__init__(encoder)
        self.camera = nn.Sequential(nn.Linear(encoder.dim, 128), nn.GELU(), nn.Linear(128, 4))
        nn.init.zeros_(self.camera[-1].weight)
        nn.init.zeros_(self.camera[-1].bias)                                                 # starts at f, c = half size
        self.decoder = Decoder(encoder.dim, extra_channels=4 * len(self.freqs))
        self.head = nn.Conv2d(self.decoder.ch, 1, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, 0.7)                                               # about 2 m

    def intrinsics(self, cls: torch.Tensor, size) -> torch.Tensor:
        """(B, 3, 3) predicted K in pixels of an image of `size`: multiplicative residuals on half the width/height."""
        H, W = size
        r = torch.exp(self.camera(cls.detach()).clamp(-2.0, 2.0))
        fx, fy, cx, cy = r[:, 0] * W / 2, r[:, 1] * H / 2, r[:, 2] * W / 2, r[:, 3] * H / 2
        zero, one = torch.zeros_like(fx), torch.ones_like(fx)
        return torch.stack([fx, zero, cx, zero, fy, cy, zero, zero, one], 1).reshape(-1, 3, 3)

    @staticmethod
    def angles(K: torch.Tensor, grid, size) -> torch.Tensor:
        """(B, 2, h, w): azimuth and elevation of the ray through each cell of an h x w grid over the image."""
        r = geometry.rays(K, grid[0], grid[1], size)
        x, y = r[:, 0], r[:, 1]
        return torch.stack([torch.atan(x), torch.atan(y / torch.sqrt(1 + x * x))], 1)

    def parts(self, images: torch.Tensor):
        """-> metric depth (B, H, W), predicted ray angles (B, 2, h, w) at the patch grid."""
        size = images.shape[-2:]
        enc = self.encoder(images)
        angles = self.angles(self.intrinsics(enc['cls'], size), enc['grid'], size)
        condition = angles.detach()
        extra = torch.cat([fn(f * condition) for f in self.freqs for fn in (torch.sin, torch.cos)], 1)
        y = _up(self.head(self.decoder(enc, size, extra)), size)
        return torch.exp(y[:, 0].clamp(-4.0, 4.0)), angles

    def supervised_loss(self, batch):
        pred, angles = self.parts(batch['image'])
        size = batch['image'].shape[-2:]
        camera = ((angles - self.angles(batch['K'], angles.shape[-2:], size)) ** 2).mean((0, 2, 3)).sum()
        v = batch['valid'].float()
        n = v.flatten(1).sum(1)
        g = (torch.log(pred) - torch.log(batch['depth'].clamp_min(1e-3))) * v
        mean = g.flatten(1).sum(1) / n.clamp_min(1)
        second = (g * g).flatten(1).sum(1) / n.clamp_min(1)
        depth = _mean_over((second - mean ** 2) + 0.15 * mean ** 2, n > 0)                   # variance + 0.15 mean^2
        return depth + camera, {'lambda_mse_z': float(depth.detach()), 'ray_mse': float(camera.detach())}

    @torch.no_grad()
    def predict(self, batch):
        return _metric(self.parts(batch['image'])[0])


class Bins(Arm):
    name = 'bins'
    notes = ('imitates AdaBins/ZoeDepth: 64 per-image bin widths from the class token, per-pixel softmax, depth = expected bin '
             'centre, SiLog (lambda 0.85) + bin-centre chamfer; simplified: MLP instead of the transformer block or attractors, '
             'softmax widths starting log-spaced')

    def __init__(self, encoder: Encoder):
        super().__init__(encoder)
        self.decoder = Decoder(encoder.dim)
        self.widths = nn.Sequential(nn.Linear(encoder.dim, 128), nn.GELU(), nn.Linear(128, N_DISTANCES))
        edges = torch.logspace(math.log10(config.MIN_DEPTH), math.log10(config.MAX_DEPTH), N_DISTANCES + 1)
        nn.init.normal_(self.widths[-1].weight, std=1e-3)
        with torch.no_grad():
            self.widths[-1].bias.copy_(((edges[1:] - edges[:-1]) / (edges[-1] - edges[0])).log())
        self.logits = nn.Conv2d(self.decoder.ch, N_DISTANCES, 1)
        nn.init.normal_(self.logits.weight, std=1e-2)
        nn.init.zeros_(self.logits.bias)

    def parts(self, images: torch.Tensor):
        """-> depth (B, H, W), bin centres (B, 64) in metres."""
        size = images.shape[-2:]
        enc = self.encoder(images)
        width = torch.softmax(self.widths(enc['cls']), 1)
        centres = config.MIN_DEPTH + (config.MAX_DEPTH - config.MIN_DEPTH) * (width.cumsum(1) - width / 2)
        p = torch.softmax(self.logits(self.decoder(enc, size)), 1)
        return _up((p * centres[:, :, None, None]).sum(1, keepdim=True), size)[:, 0], centres

    def supervised_loss(self, batch):
        pred, centres = self.parts(batch['image'])
        si = silog(pred, batch['depth'], batch['valid'], 0.85)
        chamfer = bin_chamfer(centres, batch['depth'], batch['valid'])
        # AdaBins weighs 10 SiLog + 0.1 chamfer; the same ratio, at the size of the other arms' losses
        return si + 0.01 * chamfer, {'silog': float(si.detach()), 'chamfer': float(chamfer.detach())}

    @torch.no_grad()
    def predict(self, batch):
        return _metric(self.parts(batch['image'])[0])


class DistCond(Arm):
    """The owner's idea: ask every pixel how compatible it is with each of 64 distances."""

    name = 'distcond'
    notes = ('owner idea, no published original: compatibility score = pixel feature . MLP(Fourier features of ln d_k), '
             'softmax over 64 log-spaced d_k, prediction = expected ln d (a score, not a calibrated probability); '
             'same loss as plain')
    freqs = 2          # 6 made neighbouring distances look unrelated: every pixel locked onto one distance and stopped (G2)

    def __init__(self, encoder: Encoder):
        super().__init__(encoder)
        self.decoder = Decoder(encoder.dim)
        self.pixel = nn.Conv2d(self.decoder.ch, 64, 1)
        self.distance = nn.Sequential(nn.Linear(1 + 2 * self.freqs, 128), nn.GELU(), nn.Linear(128, 64))
        low, high = math.log(config.MIN_DEPTH), math.log(config.MAX_DEPTH)
        self.register_buffer('log_d', torch.linspace(low, high, N_DISTANCES))
        t = torch.linspace(-1.0, 1.0, N_DISTANCES)[:, None]                                  # ln d_k scaled to [-1, 1]
        angle = t * (math.pi * 2.0 ** torch.arange(self.freqs, dtype=torch.float32))
        self.register_buffer('distance_features', torch.cat([t, angle.sin(), angle.cos()], 1))

    def scores(self, enc: dict, size) -> torch.Tensor:
        """(B, 64, H/2, W/2) compatibility of each pixel with each distance."""
        f = self.pixel(self.decoder(enc, size))
        return torch.einsum('bchw,kc->bkhw', f, self.distance(self.distance_features))

    def depth_of(self, images: torch.Tensor) -> torch.Tensor:
        size = images.shape[-2:]
        p = torch.softmax(self.scores(self.encoder(images), size), 1)
        log_depth = (p * self.log_d[None, :, None, None]).sum(1, keepdim=True)
        return torch.exp(_up(log_depth, size)[:, 0])

    def supervised_loss(self, batch):
        pred = self.depth_of(batch['image'])
        l1, gm = log_l1(pred, batch['depth'], batch['valid']), grad_loss(pred, batch['depth'], batch['valid'])
        return l1 + 0.5 * gm, {'log_l1': float(l1.detach()), 'grad': float(gm.detach())}

    @torch.no_grad()
    def predict(self, batch) -> torch.Tensor:
        return _metric(self.depth_of(batch['image']))


ARMS: Dict[str, type] = {a.name: a for a in (DA2Metric, MoGeLike, Metric3DLike, UniDepthLike, Bins, DistCond)}
