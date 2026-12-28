"""Two pair signals written by GPT-6.3 Astra (OpenCode, 2026-12-27), reviewed before use: metric scale from the camera motion and
DINO patch matches, no depth labels.  Ideas and critique: campaigns/jepa_mac_20261227/external_ideas_gpt63.md."""

import torch

from research_reset.jepa_r2 import config, geometry
from research_reset.jepa_r2.arms.base import DenseDepth


class _FeaturePairs(DenseDepth):
    needs_pairs = True
    default_weight = 0.1

    def __init__(self, encoder, weight=None):
        super().__init__(encoder)
        self.weight = self.default_weight if weight is None else weight

    @staticmethod
    def _features(enc):
        x = enc['layers'][1].detach().float()
        return torch.nn.functional.normalize(x - x.mean(1, keepdim=True), dim=-1)

    def pair_loss(self, pairs, step):
        image = pairs['image1']
        size = image.shape[-2:]
        enc = self.encoder(image)
        h, w = enc['grid']
        with torch.no_grad():
            target = self._features(self.encoder(pairs['image2']))
            sim = self._features(enc).bmm(target.transpose(1, 2).contiguous()).float()
            logits = sim / 0.05
            joint = logits.softmax(2) * logits.softmax(1)
            confidence, index = joint.max(2)
            k1, k2, rot, t = (pairs[key].float() for key in ('K1', 'K2', 'R', 't'))
            a = rot.bmm(geometry.rays(k1, h, w, size).flatten(2)).float()
            rays2 = geometry.rays(k2, h, w, size).flatten(2)
            b = rays2.gather(2, index[:, None].expand(-1, 3, -1))
            # In target patch units, reprojection residual = (d Z + e) / Z2.
            scale = torch.stack((k2[:, 0, 0] * w / size[1],
                                 k2[:, 1, 1] * h / size[0]), 1).unsqueeze(2)
            d = (a[:, :2] - b[:, :2] * a[:, 2:]) * scale
            e = (t[:, :2, None] - b[:, :2] * t[:, 2:, None]) * scale
            dd = d.square().sum(1)
            z = -(d * e).sum(1) / dd.clamp_min(1e-6)
            z2 = a[:, 2] * z + t[:, 2, None]
            err2 = (d * z[:, None] + e).square().sum(1)
            # Sensitivity to log depth, not raw displacement (intended): a pair and its reverse are not selected alike.
            parallax2 = dd * z.square() / z2.clamp_min(0.01).square()
            good = ((z >= config.MIN_DEPTH) & (z <= config.MAX_DEPTH) &
                    (z2 > 0.05) & (err2 < (0.75 * z2).square()) &
                    (parallax2 > 1.0))
            mass = confidence * good.float()
        depth = self.depth_from(enc, size).float()
        log_z = torch.nn.functional.avg_pool2d(depth.log(), config.PATCH).flatten(1)
        loss = self._objective(log_z, z, mass, joint, a, t, rays2, scale)
        return self.weight * loss, {self.name: float(loss.detach()),
                                    'pair_mass': float(mass.sum(1).mean())}


class MatchScale(_FeaturePairs):
    name = 'match_scale'
    notes = 'Triangulate DINO matches; robust image scale correction inspired by sparse SfM.'
    default_weight = 0.25

    def _objective(self, log_z, z, mass, joint, a, t, rays2, scale):
        residual = log_z - z.clamp_min(config.MIN_DEPTH).log()
        total = mass.sum(1)
        # One robust location update about the detached weighted mean.
        center = (mass * residual.detach()).sum(1) / total.clamp_min(1e-6)
        weights = mass / (1 + ((residual.detach() - center[:, None]) / 0.35).square())
        shift = (weights * residual).sum(1) / weights.sum(1).clamp_min(1e-6)
        return ((total / 4).clamp_max(1) * shift.abs()).mean()


class AffinityPrediction(_FeaturePairs):
    name = 'affinity_pred'
    notes = 'Predict detached dual-softmax DINO relations with a fixed geometric classifier.'
    default_weight = 0.05
    front = 0.1                                    # metres before camera 2 from which a predicted point is projected

    def _objective(self, log_z, z, mass, joint, a, t, rays2, scale):
        xyz = a * log_z.exp()[:, None] + t[:, :, None]
        # Behind camera 2 (or almost) the projection's gradient can point the wrong way, so those rays are pulled to the
        # triangulated depth instead.  In front the division is exact: a softened one bends the sign near the camera too.
        ahead = xyz[:, 2] >= self.front
        xy = xyz[:, :2] / xyz[:, 2:].clamp_min(self.front)
        dx = (xy[:, 0, :, None] - rays2[:, 0, None, :]) * scale[:, 0:1]
        dy = (xy[:, 1, :, None] - rays2[:, 1, None, :]) * scale[:, 1:2]
        scores = -(0.25 + dx.square() + dy.square()).sqrt() / 0.6
        teacher = joint / joint.sum(2, keepdim=True).clamp_min(1e-12)
        ce = -(teacher * scores.log_softmax(2)).sum(2)
        back = (log_z - z.clamp_min(config.MIN_DEPTH).log()).abs()
        return ((mass * torch.where(ahead, ce, back)).sum(1) / mass.sum(1).clamp_min(4)).mean()


ARMS = {arm.name: arm for arm in (MatchScale, AffinityPrediction)}
