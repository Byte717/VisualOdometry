"""Reconcile learned regional log-depth differences with RGB-derived metric anchors."""

import torch
from torch import nn
import torch.nn.functional as F


MAX_DEGREE = .65
MIN_CONFIDENCE = .25
ROUNDS = 16
ARMS = ('ordinary', 'one_round', 'graph')


def edge_weights(logits, symmetric):
    if symmetric:
        logits = (logits + logits.transpose(-1, -2)) / 2
    nodes = logits.shape[-1]
    off_diagonal = 1 - torch.eye(nodes, dtype=logits.dtype, device=logits.device)
    return logits.sigmoid() * off_diagonal * (MAX_DEGREE / (nodes - 1))


def reconcile(anchors, confidence, edges, differences, rounds=ROUNDS):
    """Jacobi iterations for (diag(confidence) + graph Laplacian) @ z = rhs."""
    diagonal = confidence + edges.sum(dim=-1)
    rhs = confidence * anchors + (edges * differences).sum(dim=-1)
    depth = anchors
    for _ in range(rounds):
        depth = (rhs + (edges @ depth.unsqueeze(-1)).squeeze(-1)) / diagonal
    return depth


class RelationalDecoder(nn.Module):
    """All arms use the same local features, directed pair head and metric head."""

    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f'Unknown regional depth readout: {arm}')
        self.arm = arm
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
        )
        self.pixel = nn.Conv2d(24, 1, 1)
        self.context = nn.Sequential(
            nn.Conv2d(24, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
        )
        self.anchors = nn.Linear(32, 2)
        self.pairs = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, rgb):
        local = self.features(rgb)
        tokens = self.context(F.adaptive_avg_pool2d(local, (4, 4))).flatten(2).transpose(1, 2)
        anchors, confidence = self.anchors(tokens).unbind(-1)
        anchors = anchors + 1.1
        confidence = MIN_CONFIDENCE + confidence.sigmoid()
        num_tokens = tokens.shape[1]
        source = tokens[:, :, None].expand(-1, -1, num_tokens, -1)
        target = tokens[:, None, :].expand(-1, num_tokens, -1, -1)
        difference, affinity = self.pairs(torch.cat((source, target), dim=-1)).unbind(-1)
        edges = edge_weights(affinity, symmetric=self.arm != 'ordinary')
        if self.arm == 'ordinary':
            regional_depth = anchors + (edges * difference).sum(-1) / (confidence + edges.sum(-1))
        else:
            signed = (difference - difference.transpose(-1, -2)) / 2
            regional_depth = reconcile(anchors, confidence, edges, signed,
                                       rounds=1 if self.arm == 'one_round' else ROUNDS)
        baseline = F.interpolate(regional_depth.reshape(-1, 1, 4, 4), rgb.shape[-2:],
                                 mode='bilinear', align_corners=False)
        return (baseline + self.pixel(local)).squeeze(1)
