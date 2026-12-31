"""Three supervised designs written by GPT-6.3 Astra (OpenCode, 2026-12-27), reviewed before use.  Hypotheses and controls:
campaigns/jepa_mac_20261227/external_architectures_gpt63.md."""

import torch
from torch import nn
from torch.nn import functional as F

from research_reset.jepa_r2 import config
from research_reset.jepa_r2.arms import base
from research_reset.jepa_r2.model import Decoder, Encoder


def _labels(batch):
    z = batch['depth']
    valid = batch['valid'] & (z >= config.MIN_DEPTH) & (z <= config.MAX_DEPTH)
    return torch.where(valid, z, torch.ones_like(z)), valid


def _patch(x):
    """B,H,W -> B,N in encoder token order."""
    return F.avg_pool2d(x[:, None].contiguous(), config.PATCH).flatten(1)


def _mean(value, weight):
    return ((value * weight).sum(1) / weight.sum(1).clamp_min(1)).mean()


def _loss(pred, z, valid, term, auxiliary, coefficient):
    l1 = base.log_l1(pred, z, valid)
    grad = base.grad_loss(pred, z, valid)
    loss = l1 + 0.5 * grad + coefficient * auxiliary
    return loss, {'log_l1': float(l1.detach()), 'grad': float(grad.detach()),
                  term: float(auxiliary.detach())}


def _centred(enc):
    x = enc['layers'][1].float()
    return x - x.mean(1, keepdim=True)


def _cosine(x, y):
    return F.normalize(x, dim=2).bmm(F.normalize(y, dim=2).transpose(1, 2).contiguous())


def _coordinates(enc, units):
    """Patch centres and squared separations, in patch or normalized image coordinates."""
    h, w = enc['grid']
    device = enc['cls'].device
    x = torch.arange(w, device=device, dtype=torch.float32) + 0.5
    y = torch.arange(h, device=device, dtype=torch.float32) + 0.5
    if units == 'image':
        x, y = 2 * x / w - 1, 2 * y / h - 1
    x = x[None, :].expand(h, w).reshape(1, -1).contiguous()
    y = y[:, None].expand(h, w).reshape(1, -1).contiguous()
    d2 = (x[:, :, None] - x[:, None, :]).square() + (y[:, :, None] - y[:, None, :]).square()
    return x, y, d2


class ExtentVote(base.DenseDepth):
    name = 'extent_vote'
    protocol = 'K'
    notes = 'Predict metric widths of soft DINO regions; pool robust scale corrections using their apparent widths in K.'

    def __init__(self, encoder: Encoder):
        super().__init__(encoder)
        self.width = nn.Sequential(nn.Linear(encoder.dim, 96), nn.GELU(), nn.Linear(96, 2))
        nn.init.normal_(self.width[-1].weight, std=1e-3)
        nn.init.zeros_(self.width[-1].bias)

    def _parts(self, image, K):
        enc = self.encoder(image)
        raw = self.depth_from(enc, image.shape[-2:])
        with torch.no_grad():
            tokens = _centred(enc)
            _, _, d2 = _coordinates(enc, 'patch')
            affinity = torch.sigmoid((_cosine(tokens, tokens) - 0.45) / 0.07)
            area = (affinity * torch.exp(-d2 / 32)).sum(2).clamp_min(1)
            # Area of one patch on the normalized z=1 image plane.
            f2 = (K[:, 0, 0] * K[:, 1, 1]).clamp_min(1)
            extent = config.PATCH * (area / f2[:, None]).sqrt()

        width, spread = self.width(tokens).unbind(2)
        vote = width + (0.4 / extent).log()
        log_b = (spread - 0.7).clamp(-3, 1)
        shift = vote - _patch(raw.log())
        # Temper duplicate votes from large regions and discount outliers to the raw map.
        weight = ((-log_b).exp() / (area.sqrt() * (1 + (shift / 0.5).square()))).detach()
        correction = (weight * shift).sum(1) / weight.sum(1).clamp_min(1e-6)
        pred = raw * (0.4 * correction.clamp(-1, 1)).exp()[:, None, None]
        return pred, vote, log_b

    def supervised_loss(self, batch):
        pred, vote, log_b = self._parts(batch['image'], batch['K'])
        z, valid = _labels(batch)
        coverage = _patch(valid.float())
        target = _patch(z.log()) / coverage.clamp_min(1e-6)  # log(placeholder) = 0
        nll = (vote - target).abs() * (-log_b).exp() + log_b + 3
        return _loss(pred, z, valid, 'width_nll', _mean(nll, coverage), 0.1)

    @torch.no_grad()
    def predict(self, batch):
        pred, _, _ = self._parts(batch['image'], batch['K'])
        return pred.clamp(config.MIN_DEPTH, config.MAX_DEPTH)


class PlaneTransfer(base.Arm):
    name = 'plane_transfer'
    protocol = 'U'
    notes = 'Leave each patch out of a learned local plane fit; supervise its extrapolation and gate a coarse correction.'

    def __init__(self, encoder: Encoder):
        super().__init__(encoder)
        self.decoder = Decoder(encoder.dim)
        self.head = nn.Conv2d(self.decoder.ch, 2, 3, padding=1)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.zeros_(self.head.bias)
        self.key = nn.Linear(encoder.dim, 32, bias=False)

    def _fit(self, enc, q):
        """Fit inverse depth as an affine function of position, one regression per query."""
        x, y, d2 = _coordinates(enc, 'image')
        keys = self.key(_centred(enc))
        scores = 6 * _cosine(keys, keys) - d2 / 0.32
        weights = scores.masked_fill(d2 == 0, -1e4).softmax(2)
        x, y = x.expand_as(q), y.expand_as(q)
        moments = torch.stack((x, y, q, x*x, y*y, x*y, x*q, y*q), 2)
        u, v, m, xx, yy, xy, xq, yq = weights.bmm(moments).unbind(2)
        # Centring eliminates the intercept. Solve the 2x2 ridge system explicitly on MPS.
        a, b, c = xx - u*u + 0.0025, xy - u*v, yy - v*v + 0.0025
        dx, dy = xq - u*m, yq - v*m
        det = (a*c - b*b).clamp_min(1e-6)
        sx, sy = (c*dx - b*dy) / det, (a*dy - b*dx) / det
        return m + sx*(x - u) + sy*(y - v), m

    def _parts(self, image):
        size = image.shape[-2:]
        enc = self.encoder(image)
        maps = self.head(self.decoder(enc, size).contiguous())
        log_z, gate = F.interpolate(maps, size=size, mode='bilinear', align_corners=False).unbind(1)
        log_z = (log_z + 0.7).clamp(-4, 4)
        q = _patch((-log_z).exp())
        fit, mean = self._fit(enc, q)
        # Keep the signed fit for supervision even when extrapolation goes behind the camera.
        delta = (q.log() - torch.maximum(fit, 0.25 * mean).log()).clamp(-0.5, 0.5)
        h, w = enc['grid']
        field = delta.reshape(image.shape[0], 1, h, w).contiguous()
        change = F.interpolate(field, size=size, mode='bilinear', align_corners=False)[:, 0]
        return (log_z + (gate - 1).sigmoid() * change).exp(), fit, mean

    def supervised_loss(self, batch):
        pred, fit, mean = self._parts(batch['image'])
        z, valid = _labels(batch)
        coverage = _patch(valid.float())
        target = _patch(valid.float() / z) / coverage.clamp_min(1e-6)
        err = (fit - target).abs() / (target + mean.detach()).clamp_min(0.05)
        held_out = _mean(err, coverage * (coverage >= 0.5))
        return _loss(pred, z, valid, 'plane_error', held_out, 0.35)

    @torch.no_grad()
    def predict(self, batch):
        return self._parts(batch['image'])[0].clamp(config.MIN_DEPTH, config.MAX_DEPTH)


class AnalogueRatios(base.DenseDepth):
    name = 'analogue_ratios'
    protocol = 'U'
    notes = 'Match lookalike patches across labelled photos; supervise both the shared and local errors in log depth ratios.'

    @staticmethod
    @torch.no_grad()
    def _weights(enc, z, valid):
        coverage = _patch(valid.float())
        denom = coverage.clamp_min(1e-6)
        log_z = z.log()
        var = _patch(log_z.square()) / denom - (_patch(log_z) / denom).square()
        clean = (coverage >= 0.5) & (var <= 0.12 ** 2)
        x = _centred(enc)
        score = _cosine(x, x.roll(1, 0)) / 0.06
        # Compute mutuality before masking so that sparse labels cannot force a match.
        mutual = score.softmax(1) * score.softmax(2)
        keep = clean[:, :, None] & clean.roll(1, 0)[:, None, :]
        return keep * mutual / (1 + 4 * mutual), denom

    def supervised_loss(self, batch):
        image = batch['image']
        enc = self.encoder(image)
        pred = self.depth_from(enc, image.shape[-2:])
        z, valid = _labels(batch)
        if image.shape[0] == 1:
            ratio = pred.new_zeros(())
        else:
            w, denom = self._weights(enc, z, valid)
            r = _patch((pred.log() - z.log()) * valid.float()) / denom
            diff = r[:, :, None] - r.roll(1, 0)[:, None, :]
            mass = w.sum((1, 2))
            bias = (w * diff).sum((1, 2)) / mass.clamp_min(1e-6)
            local = (w * (diff - bias[:, None, None]).abs()).sum((1, 2))
            ratio = ((mass * bias.abs() + local) / mass.clamp_min(4)).mean()
        return _loss(pred, z, valid, 'analogue_ratio', ratio, 0.25)

    @torch.no_grad()
    def predict(self, batch):
        image = batch['image']
        pred = self.depth_from(self.encoder(image), image.shape[-2:])
        return pred.clamp(config.MIN_DEPTH, config.MAX_DEPTH)


ARMS = {arm.name: arm for arm in (ExtentVote, PlaneTransfer, AnalogueRatios)}
