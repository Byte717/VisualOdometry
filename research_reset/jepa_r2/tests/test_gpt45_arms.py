"""Known answer for the outside batches 4 and 5: a textured flat wall 2 m away, seen from two places 0.2545 m apart."""
import math

import torch
from torch.nn import functional as F

from research_reset.jepa_r2 import config
from research_reset.jepa_r2.arms import gpt4, gpt5
from research_reset.jepa_r2.model import Encoder

FX, Z, SHIFT = 220.0, 2.0, 28
TX = SHIFT * Z / FX


def _pairs(batch=4):
    g = torch.Generator().manual_seed(0)
    noise = torch.rand(batch, 3, config.H // 6, (config.W + SHIFT) // 6, generator=g)
    tex = F.interpolate(noise, size=(config.H, config.W + SHIFT), mode='bicubic', align_corners=False).clamp(0, 1)
    mean, std = torch.tensor(config.MEAN)[:, None, None], torch.tensor(config.STD)[:, None, None]
    tex = (tex - mean) / std
    K = torch.tensor([[FX, 0, config.W / 2], [0, FX, config.H / 2], [0, 0, 1.0]]).expand(batch, -1, -1)
    return {'image1': tex[..., SHIFT:].contiguous(), 'image2': tex[..., :config.W].contiguous(), 'K1': K, 'K2': K,
            'R': torch.eye(3).expand(batch, -1, -1), 't': torch.tensor([[TX, 0.0, 0.0]]).expand(batch, -1)}


def _constant(arm, depth):
    torch.nn.init.zeros_(arm.head.weight)
    torch.nn.init.constant_(arm.head.bias, math.log(depth))
    return arm


def test_stereo_targets_recover_the_wall():
    arm = gpt4.ARMS['stereo_pseudo_depth'](Encoder(pretrained=False))
    target, keep = arm._targets(_pairs(), (config.H // 14, config.W // 14), (config.H, config.W))
    assert keep.float().mean() > 0.2, keep.float().mean()
    assert float((target[keep] - math.log(Z)).abs().median()) < 0.05


def test_teacher_agreement_keeps_right_depth_and_drops_wrong_depth():
    pairs, kept = _pairs(), {}
    for depth in (Z, 1.2 * Z, 2 * Z):
        arm = _constant(gpt4.ARMS['ema_view_depth'](Encoder(pretrained=False)), depth)
        arm.after_step(0)                                    # the teacher becomes an exact copy
        kept[depth] = float(arm._targets(pairs)[1].float().mean())
    assert kept[Z] > 0.3 and kept[2 * Z] < 0.5 * kept[Z], kept


def test_sweep_arms_point_at_the_wall_and_prefer_it():
    pairs = _pairs()
    for name, ctor in gpt5.ARMS.items():
        arm = ctor(Encoder())
        with torch.no_grad():
            views, weight, q = arm._targets(pairs, arm.encoder(pairs['image1']), 0)
        mean = (q * arm.bins).sum(-1)
        used = weight > 0
        assert int(used.sum()) > 100, (name, int(used.sum()))
        assert float((mean[used] - math.log(Z)).abs().median()) < 0.15, (name, float((mean[used] - math.log(Z)).abs().median()))
        losses = {}
        for f in (0.5, 1.0, 2.0):
            losses[f] = float(_constant(arm, Z * f).pair_loss(pairs, 0)[1]['anchor'])
        assert min(losses, key=losses.get) == 1.0, (name, losses)
