"""Pretrained dense-view encoders. All inputs cover the same image rectangle."""
from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from research_reset.models import moge_adapter as ma


def verify_moge(path, name):
    checks = Path(__file__).parents[1] / 'deploy/checksums.txt'
    expected = next(line.split()[0] for line in checks.read_text().splitlines()
                    if f'moge-2-{name}-normal/model.pt' in line)
    if ma.sha256_file(path) != expected:
        raise ValueError(f'Expected official MoGe-2 {name} weights: {path}')


def load_encoder(name):
    from moge.model.v2 import MoGeModel
    path = ma.CHECKPOINTS[f'moge2_{name}']
    verify_moge(path, name)
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    model = MoGeModel(**ckpt['model_config'])
    model.load_state_dict(ckpt['model'], strict=True)
    return model.encoder.eval().requires_grad_(False)


def tiled(encoder, image, h, w):
    """Four token-aligned crops; discard the overlap rather than duplicating border cells."""
    rgb = F.interpolate(image, (28*h, 28*w), mode='bilinear', align_corners=False, antialias=True)
    dy, dx = max(1, h//8), max(1, w//8)
    rows = []
    for y in (0, h):
        cols = []
        for x in (0, w):
            i, j = max(y-dy, 0), max(x-dx, 0)
            crop = rgb[..., i*14:(i+h+dy)*14, j*14:(j+w+dx)*14]
            feat = encoder(crop, h+dy, w+dx)
            cols.append(feat[..., y-i:y-i+h, x-j:x-j+w])
        rows.append(torch.cat(cols, dim=-1))
    return torch.cat(rows, dim=-2)


class DA3Features(nn.Module):
    """DA3METRIC-LARGE @ 3d835ec. Use pre-DPT tokens, never a focal-conditioned prediction."""

    def __init__(self):
        super().__init__()
        from research_reset.models.foundation_adapters import DA3_SHA256
        path = Path(os.environ['RR_DA3_WEIGHTS'])
        if ma.sha256_file(path) != DA3_SHA256:
            raise ValueError('DA3METRIC-LARGE checkpoint checksum mismatch')
        from safetensors.torch import load_file
        from depth_anything_3 import cfg
        spec = Path(cfg.__file__).parent / 'configs/da3metric-large.yaml'
        net = cfg.create_object(cfg.load_config(str(spec)))
        net.load_state_dict({k.removeprefix('model.'): v for k, v in load_file(str(path)).items()},
                            strict=True)
        self.backbone = net.backbone.eval().requires_grad_(False)
        self.register_buffer('mean', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('std', torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, image, h, w):
        x = F.interpolate(image, (h*14, w*14), mode='bilinear', align_corners=False, antialias=True)
        taps, _ = self.backbone(((x-self.mean)/self.std)[:, None])
        maps = [tokens[:, 0].transpose(1, 2).unflatten(-1, (h, w)) for tokens, _ in taps]
        return torch.stack(maps).mean(0)
