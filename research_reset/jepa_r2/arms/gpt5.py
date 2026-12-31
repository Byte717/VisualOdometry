"""Third round of pair signals, written by GPT-6.3 Astra (OpenCode, 2026-12-27), reviewed before use: detached epipolar sweeps
as targets for the dense depth.  Hypotheses: campaigns/jepa_mac_20261227/external_ideas3_gpt63.md."""

import torch

from research_reset.jepa_r2 import config, geometry
from research_reset.jepa_r2.arms.base import DenseDepth


F = torch.nn.functional


def _tokens(enc, layer):
    x = enc['layers'][layer].detach().float()
    x = x - x.mean(1, keepdim=True)
    if x.shape[0] >= 4:
        x = x - x.mean(0, keepdim=True)  # common position component
    return F.normalize(x, dim=-1, eps=1e-5)


def _grey_code(image, grid):
    """Nine smoothed luminances per site, with offset and gain removed."""
    # Undo ImageNet channel scales. The constant from the means cancels.
    coeff = image.new_tensor([a * b for a, b in zip(config.STD, (0.299, 0.587, 0.114))])
    grey = (image * coeff[None, :, None, None]).sum(1, keepdim=True)
    grey = F.avg_pool2d(grey, 5, stride=1, padding=2)
    sample = F.grid_sample(grey, grid.reshape(len(image), -1, 9, 2).contiguous(),
                           padding_mode='zeros', align_corners=False)
    patch = sample.reshape(*grid.shape[:-1])
    return F.normalize(patch - patch.mean(-1, keepdim=True), dim=-1, eps=0.06)


def _stencil(image, k1, grid):
    """B x N x 9 source rays, with the patch centre at index 4."""
    h, w = grid
    size = image.shape[-2:]
    centre = geometry.rays(k1, h, w, size).flatten(2).transpose(1, 2)
    offset = k1.new_tensor([[x, y] for y in (-4, 0, 4) for x in (-4, 0, 4)])
    focal = torch.stack((k1[:, 0, 0], k1[:, 1, 1]), -1)
    xy = centre[:, :, None, :2] + offset / focal[:, None, None, :]
    rays = torch.cat((xy, torch.ones_like(xy[..., :1])), -1)
    uv = xy * focal[:, None, None, :] + k1[:, None, None, :2, 2]
    extent = k1.new_tensor([size[1], size[0]])
    return rays, _grey_code(image, 2 * uv / extent - 1)


def _distribution(logits, valid):
    # All-invalid rows have exactly zero mass, including in the backward pass.
    return logits.masked_fill(~valid, -1e4).softmax(-1) * valid.float()


def _observe(x, rays, grey, dst, image, k, rot, t, bins, step):
    """One detached sweep. All sampling is forward-only, including on MPS."""
    b, n = x.shape[:2]
    h, w = dst['grid']
    extent = k.new_tensor([image.shape[-1], image.shape[-2]])
    focal = torch.stack((k[:, 0, 0], k[:, 1, 1]), -1)
    a = rays.reshape(b, -1, 3).bmm(rot.transpose(1, 2)).float().reshape(b, n, 9, 3)
    depth = bins.exp()
    xyz = a[:, :, None] * depth[None, None, :, None, None] + t[:, None, None, None, :]
    z = xyz[..., 2]
    uv = (xyz[..., :2] / z.clamp_min(0.05)[..., None] * focal[:, None, None, None, :]
          + k[:, None, None, None, :2, 2])
    grid = 2 * uv / extent - 1
    # All 5x5 filters and the centre's bilinear token neighbours must fit.
    valid = (z.amin(-1) > 0.05) & (grid.abs().amax(-2) <= 1 - 5 / extent).all(-1)
    at = grid[..., 4, :].contiguous()
    valid = valid & (at.abs() <= 1 - config.PATCH / extent).all(-1)
    photo = (grey[:, :, None] * _grey_code(image, grid.clamp(-2, 2))).sum(-1)

    # Interpolate inner products, avoiding a B x N x depths x channels volume.
    sim = x.bmm(_tokens(dst, 1).transpose(1, 2).contiguous()).float()
    cosine = F.grid_sample(sim.reshape(b * n, 1, h, w), at.clamp(-2, 2).reshape(b * n, 1, -1, 2),
                           padding_mode='zeros', align_corners=False).reshape(b, n, -1)
    q = _distribution(cosine / 0.085 + photo / 0.18, valid)
    mu = (q * bins).sum(-1)
    var = (q * (bins - mu[..., None]).square()).sum(-1)

    # Pixels per unit log Z: no signal at the epipole or under pure rotation.
    centre = a[:, :, 4]
    d = focal[:, None] * (centre[..., :2] * t[:, None, 2:] - centre[..., 2:] * t[:, None, :2])
    speed = d.norm(dim=-1, keepdim=True) * depth / z[..., 4].clamp_min(0.05).square()
    quality = ((cosine - 0.10) / 0.32).clamp(0, 1) * ((photo - 0.35) / 0.50).clamp(0, 1)
    quality = quality * speed.square() / (speed.square() + 12 ** 2)
    mass = (q * quality).sum(-1) / (1 + var / 0.22 ** 2)
    mass = mass * (valid.float().sum(-1) >= 5).float()
    progress = min(1.0, max(0.0, 2 * step / config.STEPS))
    wide = ((t.norm(dim=-1, keepdim=True) - 0.25) / 0.45).clamp(0, 1)
    curriculum = 1 - 0.65 * (1 - progress) * wide
    return dict(q=q, mean=mu, mass=mass, curriculum=curriculum, at=at, valid=valid)


def _combine(views):
    """Give conflicting views less say. Keep curriculum outside the mass denominator."""
    total = sum(v['mass'] for v in views)
    denom = total.clamp_min(1e-7)
    centre = sum(v['mass'] * v['mean'] for v in views) / denom
    between = sum(v['mass'] * (v['mean'] - centre).square() for v in views) / denom
    scale = (1 + between / 0.12 ** 2) * total.sum(1, keepdim=True).clamp_min(4)
    for v in views:
        v['weight'] = v['mass'] * v['curriculum'] / scale
    weight = sum(v['weight'] for v in views)
    q = sum(v['weight'][..., None] * v['q'] for v in views) / weight.clamp_min(1e-12)[..., None]
    return weight, q


def _robust(x):
    return (x.square() + 0.08 ** 2).sqrt() - 0.08


def _transport(delta, at, code, grid):
    """Apply the difference of two depth distributions to a target token field.
    Only delta is live. Accumulate bilinear weights before multiplying by the codes.
    """
    b, n, _ = delta.shape
    h, w = grid
    x = ((at[..., 0] + 1) * (w / 2) - 0.5).clamp(0, w - 1)
    y = ((at[..., 1] + 1) * (h / 2) - 0.5).clamp(0, h - 1)
    x0, y0 = x.floor(), y.floor()
    x1, y1 = (x0 + 1).clamp_max(w - 1), (y0 + 1).clamp_max(h - 1)
    u, v = x - x0, y - y0
    index = torch.stack((y0*w + x0, y0*w + x1, y1*w + x0, y1*w + x1), -1).long()
    alpha = torch.stack(((1-u)*(1-v), u*(1-v), (1-u)*v, u*v), -1)
    values = (delta[..., None] * alpha).flatten(2)
    mix = delta.new_zeros(b, n, h*w).scatter_add(2, index.flatten(2), values)
    return mix.bmm(code)


class _Sweep(DenseDepth):
    needs_pairs = True
    default_weight = 0.1
    masked = False

    def __init__(self, encoder, weight=None):
        super().__init__(encoder)
        self.weight = self.default_weight if weight is None else float(weight)
        self.register_buffer('bins', (0.25 * 2 ** (torch.arange(73).float() / 12)).log(), persistent=False)

    @torch.no_grad()
    def _targets(self, pairs, src, step):
        image = pairs['image1'].float()
        rays, grey = _stencil(image, pairs['K1'].float(), src['grid'])
        x = _tokens(src, 1)
        edges = [('image2', 'K2', 'R', 't')]
        if 'image3' in pairs:
            edges.append(('image3', 'K3', 'R13', 't13'))
        views = []
        for im, k, r, t in edges:
            dst = self.encoder(pairs[im])
            v = _observe(x, rays, grey, dst, pairs[im].float(), pairs[k].float(),
                         pairs[r].float(), pairs[t].float(), self.bins, step)
            if self.masked:
                v['code'] = _tokens(dst, 2)
            views.append(v)
        weight, q = _combine(views)
        return views, weight, q

    def pair_loss(self, pairs, step):
        image = pairs['image1']
        if self.masked:
            with torch.no_grad():
                src = self.encoder(image)
        else:
            src = self.encoder(image)
        h, w = src['grid']
        views, weight, q = self._targets(pairs, src, step)
        mask = None
        if self.masked:
            # Cycle 2x2 holes through a 4x4 tile. No sampler or RNG changes.
            phase = (torch.arange(len(image), device=image.device) + step) % 16
            row = torch.arange(h, device=image.device)[None, :, None]
            col = torch.arange(w, device=image.device)[None, None, :]
            hidden_y = (row + (phase // 4)[:, None, None]) % 4 < 2
            hidden_x = (col + phase[:, None, None]) % 4 < 2
            mask = (hidden_x & hidden_y).flatten(1)
            src = self.encoder(image, patch_mask=mask)
        depth = self.depth_from(src, image.shape[-2:]).float()
        ell = F.avg_pool2d(depth.log()[:, None].contiguous(), config.PATCH).flatten(1)
        error = (q * _robust(ell[..., None] - self.bins)).sum(-1)
        anchor = (weight * error).sum(1).mean()
        extra = self._extra(ell, weight, q, views, mask, (h, w))
        loss = anchor + extra
        mean = (q * self.bins).sum(-1, keepdim=True)
        width = (q * (self.bins - mean).square()).sum(-1).sqrt()
        stats = torch.stack((loss.detach(), anchor.detach(), extra.detach(),
                             sum(v['mass'] for v in views).sum(1).mean(), weight.sum(1).mean(),
                             (weight * width).sum() / weight.sum().clamp_min(1e-7))).tolist()
        keys = ('pair', 'anchor', 'aux', 'pair_mass', 'effective_mass', 'log_width')
        return self.weight * loss, dict(zip(keys, stats))


class SweepAgree(_Sweep):
    name = 'sweep_agree'
    notes = 'Predict DINO and local contrast matches in metres, including log-depth gaps at the same site across images.'

    def _extra(self, ell, weight, q, views, mask, grid):
        residual = ell - (q * self.bins).sum(-1)
        diff = residual[:, None] - residual[None, :]
        # Each location has total comparison weight at most its absolute weight.
        joint = weight[:, None] * weight[None, :] / weight.sum(0).clamp_min(1e-12)
        return 0.5 * (joint * _robust(diff)).sum() / len(ell)


class MaskedTransport(_Sweep):
    name = 'masked_transport'
    notes = 'Predict third-tap target embeddings by transporting masked-source depth along metric epipolar sweeps.'
    masked = True

    def _extra(self, ell, weight, q, views, mask, grid):
        logits = -0.5 * ((self.bins - ell[..., None]) / 0.15).square()
        loss = ell.new_zeros(())
        for v in views:
            p = _distribution(logits, v['valid'])
            delta = _transport(p - v['q'], v['at'], v['code'], grid)
            emphasis = 0.5 + 2 * mask.float()
            loss = loss + (v['weight'] * emphasis * delta.square().sum(-1)).sum(1).mean()
        return 0.10 * loss


ARMS = {arm.name: arm for arm in (SweepAgree, MaskedTransport)}
