"""Parameter-matched RGB feature readouts for the gated natural-image pilot."""

import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .depth_distributions import mixture_intervals, mixture_nll


DEPTH_MIN, DEPTH_MAX = .20, 120.
LOG_MIN, LOG_MAX = math.log(DEPTH_MIN), math.log(DEPTH_MAX)
LEVELS = 6
BINS = 1 << LEVELS
BIN_STEP = (LOG_MAX-LOG_MIN)/BINS
READOUTS = {'E020': 3, 'E021': BINS-1}
EVAL_CHUNK = 8192


def leaf_nll(nodes, pixels):
    """Gather only the six terms on each labeled ray's observed path."""
    depth = torch.arange(LEVELS, device=nodes.device)
    shifts = LEVELS - depth - 1
    children = (pixels[:, None] >> shifts) & 1
    positions = (1 << depth) - 1 + (pixels[:, None] >> (shifts + 1))
    logits = nodes.gather(1, positions)
    return F.softplus(torch.where(children == 0, -logits, logits)).sum(-1)


def leaf_distribution(nodes):
    mass = torch.zeros_like(nodes[:, :1])
    for level in range(LEVELS):
        width = 1 << level
        split = nodes[:, width-1:2*width-1]
        mass = torch.stack((mass + F.logsigmoid(split), mass + F.logsigmoid(-split)), dim=-1).flatten(1)
    return mass.exp()


class NaturalDepthDecoder(nn.Module):
    def __init__(self, feature_channels, mechanism):
        super().__init__()
        self.mechanism = mechanism
        self.context = nn.Sequential(
            nn.Conv2d(feature_channels, 48, 1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 24, 3, padding=1), nn.SiLU(),
        )
        self.rgb_skip = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.SiLU())
        self.fusion = nn.Sequential(nn.Conv2d(32, 24, 3, padding=1), nn.SiLU())
        self.head = nn.Linear(24, READOUTS[mechanism])
        if mechanism == 'E020':
            with torch.no_grad():
                self.head.bias[:2] += torch.tensor([.65, 1.05])

    def decode_map(self, features, rgb):
        context = self.context(features)
        context = F.interpolate(context, rgb.shape[-2:], mode='bilinear', align_corners=False)
        return self.fusion(torch.cat((context, self.rgb_skip(rgb)), dim=1))

    def routing(self, spatial):
        height, width = spatial.shape[-2:]
        padded = F.pad(spatial, (0, -width % 4, 0, -height % 4), mode='replicate')
        pooled = F.avg_pool2d(padded, 4)
        coarse = F.linear(pooled.permute(0, 2, 3, 1), self.head.weight[:3], self.head.bias[:3])
        aligned = F.interpolate(coarse.permute(0, 3, 1, 2), padded.shape[-2:],
                                mode='bilinear', align_corners=False)
        return aligned[..., :height, :width]

    def sampled_head(self, spatial, ids, coarse=None):
        vectors = spatial[0].flatten(1).transpose(0, 1).index_select(0, ids)
        if coarse is None:
            return self.head(vectors)
        splits = coarse[0].flatten(1).transpose(0, 1).index_select(0, ids)
        fine = F.linear(vectors, self.head.weight[3:], self.head.bias[3:])
        return torch.cat((splits, fine), dim=-1)

    def mixture_weight(self, spatial):
        logit = self.head(spatial.mean(dim=(2, 3)))[:, 2]
        return torch.stack((logit, torch.zeros_like(logit)), dim=-1)

    def training_loss(self, features, rgb, ids, truth_log, ordinary):
        spatial = self.decode_map(features, rgb)
        coarse = self.routing(spatial) if self.mechanism == 'E021' and not ordinary else None
        raw = self.sampled_head(spatial, ids, coarse)
        if self.mechanism == 'E020':
            logits = self.mixture_weight(spatial)
            centres = raw[:, :2].T.unsqueeze(0)
            if ordinary:
                point = (centres * logits.softmax(-1).unsqueeze(-1)).sum(1)[0]
                return F.smooth_l1_loss(point, truth_log, beta=.10)
            return mixture_nll(centres, logits, truth_log[None], joint=True).mean()
        if ordinary:
            point = 1.1 + raw.sum(-1)/math.sqrt(BINS-1)
            return F.smooth_l1_loss(point, truth_log, beta=.10)
        targets = ((truth_log-LOG_MIN)/BIN_STEP).floor().long().clamp(0, BINS-1)
        return leaf_nll(raw, targets).mean()

    @torch.inference_mode()
    def predict(self, features, rgb, ordinary):
        spatial = self.decode_map(features, rgb)
        height, width = rgb.shape[-2:]
        if self.mechanism == 'E020':
            raw = self.head(spatial.permute(0, 2, 3, 1))[0, :, :, :2]
            weight = self.mixture_weight(spatial).softmax(-1)[0]
            point = (raw*weight).sum(-1).exp().cpu().numpy()
            if ordinary:
                return dict(point=point)
            centres = raw.permute(2, 0, 1).cpu().numpy()
            low, high = mixture_intervals(centres, weight.cpu().numpy())
            return dict(point=point, mode=np.exp(centres[int(weight.argmax())]),
                        low=low, high=high, probability=weight.cpu().numpy().tolist())
        if ordinary:
            raw = self.head(spatial.permute(0, 2, 3, 1))[0]
            point = 1.1 + raw.sum(-1)/math.sqrt(BINS-1)
            return dict(point=point.exp().cpu().numpy())
        coarse = self.routing(spatial)
        bins = LOG_MIN + (torch.arange(BINS, device=spatial.device) + .5)*BIN_STEP
        chunks = []
        for first in range(0, height*width, EVAL_CHUNK):
            ids = torch.arange(first, min(height*width, first+EVAL_CHUNK), device=spatial.device)
            probs = leaf_distribution(self.sampled_head(spatial, ids, coarse))
            cdf = probs.cumsum(-1)
            chunks.append(torch.stack(((probs*bins).sum(-1).exp(), bins[probs.argmax(-1)].exp(),
                                       LOG_MIN + BIN_STEP*(cdf < .05).sum(-1),
                                       LOG_MIN + BIN_STEP*(1+(cdf < .95).sum(-1)),
                                       -(probs*probs.clamp_min(1e-20).log()).sum(-1)), dim=0).cpu().numpy())
        fields = np.concatenate(chunks, axis=1).reshape(5, height, width)
        return dict(zip(('point', 'mode', 'low', 'high', 'entropy'), fields))
