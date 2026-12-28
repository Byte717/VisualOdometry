"""The contract between the trainer and an arm.

Batches (tensors on the device, images already ImageNet-normalised, size (H, W) = config.H, config.W):
  labelled: image (B,3,H,W); depth (B,H,W) metres, planar z, 0 where unknown; valid (B,H,W) bool; K (B,3,3) pixels of (H,W)
  pairs:    image1, image2 (B,3,H,W); K1, K2 (B,3,3); R (B,3,3); t (B,3) metres, with X2 = R @ X1 + t
            (X1, X2 are the same point in camera 1 and camera 2 coordinates: x right, y down, z forward).  No depth.
Pixel convention: integer index + 0.5 is a pixel centre, K maps camera coordinates to those continuous coordinates.

An arm owns every trainable module except the encoder (register them as attributes so .parameters() finds them).
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn

from research_reset.jepa_r2 import config
from research_reset.jepa_r2.model import Decoder, Encoder


class Arm(nn.Module):
    name = 'base'
    needs_pairs = False          # True: the trainer also calls pair_loss with a pose-pair batch each step
    protocol = 'U'               # 'U': predict() may not read K.  'K': predict() reads batch['K']
    notes = ''                   # one line: what it is, and what published structure it imitates (if any)

    def __init__(self, encoder: Encoder):
        super().__init__()
        self.encoder = encoder

    def supervised_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        raise NotImplementedError

    def pair_loss(self, pairs: Dict[str, torch.Tensor], step: int) -> Tuple[torch.Tensor, Dict[str, float]]:
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Metric depth (B,H,W) in metres from batch['image'] (and batch['K'] only if protocol == 'K')."""
        raise NotImplementedError

    def after_step(self, step: int) -> None:
        """EMA updates and the like, after the optimiser step."""

    def trainable(self):
        """(encoder parameters, all other trainable parameters). Frozen or EMA copies must have requires_grad False."""
        enc = [p for p in self.encoder.parameters() if p.requires_grad]
        ids = {id(p) for p in self.encoder.parameters()}
        return enc, [p for p in self.parameters() if p.requires_grad and id(p) not in ids]


# ------------------------------------------------ shared pieces, so that arms do not each invent their own
def log_l1(pred: torch.Tensor, depth: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean over images of mean |ln pred - ln depth| over valid pixels."""
    v = valid.float()
    err = (torch.log(pred.clamp_min(1e-3)) - torch.log(depth.clamp_min(1e-3))).abs() * v
    n = v.flatten(1).sum(1)
    return (err.flatten(1).sum(1) / n.clamp_min(1)).sum() / (n > 0).sum().clamp_min(1)


def grad_loss(pred: torch.Tensor, depth: torch.Tensor, valid: torch.Tensor, scales: int = 3) -> torch.Tensor:
    """Gradient matching on the ln-depth residual at several scales."""
    r = (torch.log(pred.clamp_min(1e-3)) - torch.log(depth.clamp_min(1e-3))) * valid.float()
    v = valid.float()
    total = r.new_zeros(())
    for s in range(scales):
        rs, vs = r[:, ::2 ** s, ::2 ** s], v[:, ::2 ** s, ::2 ** s]
        dx = (rs[:, :, 1:] - rs[:, :, :-1]).abs() * vs[:, :, 1:] * vs[:, :, :-1]
        dy = (rs[:, 1:] - rs[:, :-1]).abs() * vs[:, 1:] * vs[:, :-1]
        total = total + (dx.sum() + dy.sum()) / vs.sum().clamp_min(1)
    return total / scales


class DenseDepth(Arm):
    """Plain control: shared decoder, ln depth, L1 in ln plus gradient matching. Other arms may subclass it."""

    name = 'plain'
    notes = 'DINOv2 + small DPT neck, exp head, L1 on ln depth + gradient loss'

    def __init__(self, encoder: Encoder):
        super().__init__(encoder)
        self.decoder = Decoder(encoder.dim)
        self.head = nn.Conv2d(self.decoder.ch, 1, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, 0.7)                  # about 2 m

    def depth_from(self, enc: dict, size) -> torch.Tensor:
        y = self.head(self.decoder(enc, size))
        y = nn.functional.interpolate(y, size=size, mode='bilinear', align_corners=False)
        return torch.exp(y[:, 0].clamp(-4.0, 4.0))

    def supervised_loss(self, batch):
        pred = self.depth_from(self.encoder(batch['image']), batch['image'].shape[-2:])
        l1, gm = log_l1(pred, batch['depth'], batch['valid']), grad_loss(pred, batch['depth'], batch['valid'])
        return l1 + 0.5 * gm, {'log_l1': float(l1.detach()), 'grad': float(gm.detach())}

    @torch.no_grad()
    def predict(self, batch):
        return self.depth_from(self.encoder(batch['image']), batch['image'].shape[-2:]).clamp(config.MIN_DEPTH, config.MAX_DEPTH)
