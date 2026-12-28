"""Shared encoder wrapper and dense decoder. Every arm uses these, so arms differ only in heads, targets and losses."""
from __future__ import annotations

import math
from typing import List, Optional

import torch
from torch import nn
from torch.nn import functional as F

from research_reset.jepa_r2 import config

HF_NAMES = {'dinov2-small': 'facebook/dinov2-small', 'dinov2-base': 'facebook/dinov2-base'}


class Encoder(nn.Module):
    """DINOv2 ViT. forward(images) -> {'layers': 4 x (B, N, C) patch tokens, 'cls': (B, C), 'grid': (h, w)}.

    images are (B, 3, H, W), ImageNet-normalised, H and W multiples of `patch`.  `patch_mask` (B, N) bool replaces the
    marked patch embeddings with the learned mask token (for masked-prediction arms)."""

    patch = config.PATCH

    def __init__(self, name: str = config.ENCODER, pretrained: bool = True):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model
        source = HF_NAMES[name]
        local = config.WEIGHTS / name
        if pretrained:
            self.vit = Dinov2Model.from_pretrained(str(local) if local.exists() else source)
        else:                                               # tests: tiny random network, no files
            self.vit = Dinov2Model(Dinov2Config(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, intermediate_size=128, image_size=518, patch_size=14))
        self.dim = self.vit.config.hidden_size
        n = self.vit.config.num_hidden_layers
        self.taps = [n // 4, n // 2, 3 * n // 4, n]

    def forward(self, images: torch.Tensor, patch_mask: Optional[torch.Tensor] = None) -> dict:
        h, w = images.shape[-2] // self.patch, images.shape[-1] // self.patch
        out = self.vit(images, bool_masked_pos=patch_mask, output_hidden_states=True)
        norm = self.vit.layernorm
        layers: List[torch.Tensor] = [norm(out.hidden_states[i])[:, 1:] for i in self.taps]
        return {'layers': layers, 'cls': out.last_hidden_state[:, 0], 'grid': (h, w)}


class _Fuse(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.body = nn.Sequential(nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class Decoder(nn.Module):
    """Small DPT-style neck. forward(encoder output, size=(H, W), extra=None) -> features (B, ch, H // 2, W // 2).

    `extra_channels` lets an arm concatenate its own maps (for example camera rays) at the patch grid."""

    def __init__(self, dim: int, ch: int = 64, extra_channels: int = 0):
        super().__init__()
        self.ch = ch
        self.project = nn.ModuleList([nn.Conv2d(dim + extra_channels, ch, 1) for _ in range(4)])
        self.fuse = nn.ModuleList([_Fuse(ch) for _ in range(4)])
        self.out = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.GELU())

    def forward(self, enc: dict, size, extra: Optional[torch.Tensor] = None) -> torch.Tensor:
        h, w = enc['grid']
        scales = (4.0, 2.0, 1.0, 0.5)
        maps = []
        for i, tokens in enumerate(enc['layers']):
            x = tokens.transpose(1, 2).contiguous().reshape(tokens.shape[0], -1, h, w)      # contiguous: MPS conv needs it
            if extra is not None:
                x = torch.cat([x, F.interpolate(extra, size=(h, w), mode='bilinear', align_corners=False)], 1)
            x = self.project[i](x)
            s = scales[i]                               # sizes, not scale factors: an odd grid rounds up and keeps its last row
            maps.append(F.interpolate(x, size=(math.ceil(h * s), math.ceil(w * s)), mode='bilinear', align_corners=False))
        y = self.fuse[3](maps[3])
        for i in (2, 1, 0):
            y = F.interpolate(y, size=maps[i].shape[-2:], mode='bilinear', align_corners=False)
            y = self.fuse[i](y + maps[i])
        y = F.interpolate(y, size=(size[0] // 2, size[1] // 2), mode='bilinear', align_corners=False)
        return self.out(y)


def device(name: Optional[str] = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
