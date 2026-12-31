"""Second round of pair signals by GPT-6.3 Astra (OpenCode, 2026-12-27), reviewed before use: fixed geometric predictors of
cross-view feature layout from the single-photo depth.  Hypotheses: campaigns/jepa_mac_20261227/external_ideas2_gpt63.md."""

import torch
from torch.nn import functional as F

from research_reset.jepa_r2 import config, geometry
from research_reset.jepa_r2.arms.base import DenseDepth


def _unit(x):
    return F.normalize(x, dim=-1, eps=1e-6)


def _tokens(enc):
    x = enc['layers'][1].detach().float()
    return _unit(x - x.mean(1, keepdim=True))


def _dot(x, y):
    return (x * y).sum(-1)


def _mean(error, mass, floor=4.0):
    """Per image, with attenuation when only a few observations survive."""
    return ((error * mass).sum(1) / mass.sum(1).clamp_min(floor)).mean()


def _rho(x, width):
    return (x.square() + width ** 2).sqrt() - width


class _PairDepth(DenseDepth):
    needs_pairs = True
    decode_second = False

    def __init__(self, encoder, weight=None):
        super().__init__(encoder)
        self.weight = self.default_weight if weight is None else float(weight)

    def _patch_log_z(self, enc, size):
        z = self.depth_from(enc, size).float()
        return F.avg_pool2d(z.log().unsqueeze(1).contiguous(), config.PATCH).flatten(1)

    def pair_loss(self, pairs, step):
        size = pairs['image1'].shape[-2:]
        src = self.encoder(pairs['image1'])
        h, w = src['grid']
        with torch.no_grad():
            dst = self.encoder(pairs['image2'])
            x, y = _tokens(src), _tokens(dst)
            z2 = self._patch_log_z(dst, size).exp() if self.decode_second else None
            k1, k2, rot, t = (pairs[k].float() for k in ('K1', 'K2', 'R', 't'))
            # B x N x 3, both expressed in the axes of camera 2, still scaled for planar Z.
            a = rot.bmm(geometry.rays(k1, h, w, size).flatten(2)).transpose(1, 2).contiguous()
            b = geometry.rays(k2, h, w, size).flatten(2).transpose(1, 2).contiguous()
        log_z = self._patch_log_z(src, size)
        loss, stats = self._objective(log_z, x, y, a, b, t[:, None, :], k2, (h, w), z2)
        return self.weight * loss, {self.name: float(loss.detach()), **stats}


class RayClosure(_PairDepth):
    name = 'ray_closure'
    notes = 'Lift reciprocal DINO tracks in both photos; predict range change and transverse baseline separately.'
    default_weight = 0.15
    decode_second = True

    def _objective(self, log_z, x, y, a, b, t, k2, grid, z2):
        scores = x.bmm(y.transpose(1, 2).contiguous()) / 0.07
        best = scores.argmax(2)
        back = scores.argmax(1).gather(1, best)
        mutual = back == torch.arange(x.shape[1], device=x.device)[None, :]
        joint = scores.softmax(2) * scores.softmax(1)
        confidence = joint.gather(2, best[..., None]).squeeze(2).sqrt()
        ray = b.gather(1, best[..., None].expand(-1, -1, 3))
        u, v = _unit(a), _unit(ray)
        mid = (u + v) * 0.5
        axis = _unit(mid)
        axial = _dot(t, axis)
        side = t - axial[..., None] * axis
        length = side.norm(dim=-1)
        transverse = _unit(side)
        chord = v - u
        angle = _dot(chord, transverse)
        off = (chord - angle[..., None] * transverse).norm(dim=-1)
        patch = config.PATCH / (k2[:, 0, 0] * k2[:, 1, 1]).sqrt()[:, None]
        ok = mutual & (off < 0.8 * patch) & (angle > -0.5 * patch)
        mass = confidence * ok.float()
        across = mass * ((length > 0.05) & (angle > 0.85 * patch)).float()
        along = mass * (axial.abs() / 0.12).clamp_max(1)

        # t = (r2-r1) mid + (r1+r2)/2 (v-u). Only r1 is live.
        r1 = log_z.exp() * a.norm(dim=-1)
        r2 = z2.gather(1, best) * ray.norm(dim=-1)
        delta = (r2 - r1) * mid.norm(dim=-1) - axial
        ratio = 0.5 * (r1 + r2) * angle.clamp_min(1e-6) / length.clamp_min(1e-6)
        loss = _mean(_rho(ratio.log(), 0.15), across) + 0.35 * _mean(_rho(delta, 0.10), along)
        return loss, {'across_mass': float(across.sum(1).mean()), 'along_mass': float(along.sum(1).mean())}


class FeatureBags(_PairDepth):
    name = 'feature_bags'
    notes = 'Predict directional moments of DINO attention in the second photo via kernel mean embeddings.'
    default_weight = 0.05

    @staticmethod
    def _attention(queries, tokens):
        scores = queries.bmm(tokens.transpose(1, 2).contiguous())
        return (scores / 0.08).softmax(2), scores.max(2).values

    @staticmethod
    def _moments(weights, directions):
        xy = directions[..., :2]
        phase = torch.cat((8 * xy, 24 * xy), -1)
        features = torch.cat((8 * directions, phase.sin(), phase.cos()), -1)
        return weights.bmm(features)

    def _objective(self, log_z, x, y, a, b, t, k2, grid, z2):
        h, w = grid
        maps = x.transpose(1, 2).contiguous().reshape(x.shape[0], -1, h, w).contiguous()
        queries = _unit(F.avg_pool2d(maps, 2).flatten(2).transpose(1, 2).contiguous())
        p, peak1 = self._attention(queries, x)
        q, peak2 = self._attention(queries, y)

        # Test compactness and approximate epipolar consistency of the two bags.
        # All gates depend on observations alone, including for off-screen predictions.
        c1, c2 = p.bmm(_unit(a)), q.bmm(_unit(b))
        compact = (_dot(c1, c1) > 0.91) & (_dot(c2, c2) > 0.91)
        u, v = _unit(c1), _unit(c2)
        side = t - _dot(t, u)[..., None] * u
        line = _unit(side)
        shift = _dot(v - u, line)
        off = (v - u - shift[..., None] * line).norm(dim=-1)
        ok = compact & (side.norm(dim=-1) > 0.05) & (shift > -0.04) & (off < 0.12)
        spread = (1 - _dot(p, p)).clamp_min(0)
        strength = ((torch.minimum(peak1, peak2) - 0.25) / 0.25).clamp(0, 1)
        mass = ok.float() * spread * strength

        observed = self._moments(q, _unit(b))
        xyz = a * log_z.exp()[..., None] + t
        predicted = self._moments(p, F.normalize(xyz, dim=-1, eps=0.05))
        error = ((predicted - observed).square().sum(-1) + 0.2 ** 2).sqrt() - 0.2
        return _mean(error, mass), {'bag_mass': float(mass.sum(1).mean())}


class PlaneVotes(_PairDepth):
    name = 'plane_votes'
    notes = 'Predict which side of metric planes wins symmetric DINO probes; balance opposite votes at the same pixel.'
    default_weight = 0.06

    @staticmethod
    def _votes(x, y, a, t, k2, grid):
        batch, n = x.shape[:2]
        h, w = grid
        planes = 0.5 * 2.0 ** (0.5 * torch.arange(8, device=x.device, dtype=x.dtype))
        f = torch.stack((k2[:, 0, 0], k2[:, 1, 1]), 1)[:, None, :] / config.PATCH
        c = k2[:, None, :2, 2] / config.PATCH
        xyz = a[:, :, None, :] * planes[None, None, :, None] + t[:, :, None, :]
        z = xyz[..., 2].clamp_min(0.05)
        centre = c[:, :, None, :] + f[:, :, None, :] * xyz[..., :2] / z[..., None]
        # Positive probe points toward increasing Z, even under forward motion.
        d = f * (a[..., :2] * t[..., 2:] - a[..., 2:] * t[..., :2])
        sensitivity = d.norm(dim=-1)[..., None] * planes / z.square()
        offset = 0.60 * _unit(d)[:, :, None, :]
        probes = torch.stack((centre - offset, centre + offset), dim=3)
        extent = x.new_tensor([w, h])
        inside = ((probes >= 0.5) & (probes <= extent - 0.5)).all(-1).all(-1)
        sample_grid = (2 * probes / extent - 1).clamp(-2, 2)

        # Interpolate scalar inner products, never a B x N x planes x channels volume.
        sim = x.bmm(y.transpose(1, 2).contiguous())
        values = F.grid_sample(sim.reshape(batch * n, 1, h, w).contiguous(),
                               sample_grid.reshape(batch * n, -1, 2, 2).contiguous(),
                               mode='bilinear', padding_mode='zeros', align_corners=False)   # MPS has no 'border'; counted probes are inside
        near, far = values.reshape(batch, n, -1, 2).contiguous().unbind(-1)
        peak = torch.maximum(near, far)
        gap = far - near
        good = inside & (xyz[..., 2] > 0.10) & (sensitivity > 0.5)
        mass = good.float() * ((gap.abs() - 0.025) / 0.18).clamp(0, 1)
        mass = mass * ((peak - 0.20) / 0.25).clamp(0, 1)
        mass = mass * ((peak - sim.max(2, keepdim=True).values + 0.25) / 0.20).clamp(0, 1)
        return planes.log(), gap > 0, mass

    def _objective(self, log_z, x, y, a, b, t, k2, grid, z2):
        cuts, farther, mass = self._votes(x, y, a, t, k2, grid)
        logits = (log_z[..., None] - cuts) / 0.20
        error = F.softplus(torch.where(farther, -logits, logits))
        # At each (source position, cut), give the two camps identical total weight.
        pos = (mass * farther.float()).sum(0, keepdim=True)
        neg = (mass * (~farther).float()).sum(0, keepdim=True)
        balanced = mass * torch.where(farther, neg, pos) / (pos + neg).clamp_min(1e-6)
        batch = x.shape[0]
        absolute = (mass * error).sum() / mass.sum().clamp_min(8 * batch)
        contrast = (balanced * error).sum() / balanced.sum().clamp_min(2 * batch)
        return absolute + contrast, {'vote_mass': float(mass.sum() / batch),
                                     'opposed_mass': float(balanced.sum() / batch)}


ARMS = {arm.name: arm for arm in (RayClosure, FeatureBags, PlaneVotes)}
