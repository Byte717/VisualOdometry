"""Known-answer test of the two externally written arms: with perfect patch matches, their loss must be smallest at the true depth."""
import math

import pytest
import torch

from research_reset.jepa_r2 import config, geometry
from research_reset.jepa_r2.arms import gpt
from research_reset.jepa_r2.model import Encoder

FX, TX, SHIFT = 220.0, 0.3, 2                      # camera-2 sees the scene 2 patches to the right
TRUE_Z = FX * TX / (SHIFT * config.PATCH)          # 2.357 m


def _pairs():
    K = torch.tensor([[FX, 0, config.W / 2], [0, FX, config.H / 2], [0, 0, 1.0]])[None]
    return {'image1': torch.zeros(1, 3, config.H, config.W), 'image2': torch.ones(1, 3, config.H, config.W), 'K1': K, 'K2': K,
            'R': torch.eye(3)[None], 't': torch.tensor([[TX, 0.0, 0.0]])}


def _perfect_features():
    """Photo-1 patch (r, c) and photo-2 patch (r, c + SHIFT) get the same one-hot code; unmatched ones get their own."""
    h, w = config.H // config.PATCH, config.W // config.PATCH
    calls = []

    def features(enc):
        first = not calls                          # the arm asks for the target first, then the source
        calls.append(1)
        code = torch.zeros(h, w, h * (w + SHIFT))
        for r in range(h):
            for c in range(w):
                code[r, c, r * (w + SHIFT) + (c if first else c + SHIFT)] = 1.0
        return code.reshape(1, h * w, -1)

    return features


def _loss_at(name, depth_m):
    arm = gpt.ARMS[name](Encoder(pretrained=False))
    arm._features = _perfect_features()
    torch.nn.init.zeros_(arm.head.weight)
    torch.nn.init.constant_(arm.head.bias, math.log(depth_m))
    loss, logs = arm.pair_loss(_pairs(), 0)
    return float(loss), logs


def test_both_arms_prefer_the_true_depth():
    for name in gpt.ARMS:
        losses = {f: _loss_at(name, TRUE_Z * f)[0] for f in (0.5, 0.8, 1.0, 1.25, 2.0)}
        assert min(losses, key=losses.get) == 1.0, (name, losses)
    assert _loss_at('match_scale', TRUE_Z)[0] < 1e-3
    assert _loss_at('match_scale', TRUE_Z)[1]['pair_mass'] > 100


@pytest.mark.parametrize('depth_m,sign', [(0.05, -1), (0.12, -1), (0.5, -1), (0.85, -1), (0.92, -1), (1.2, -1), (1.7, -1),
                                          (1.9, 1), (2.5, 1), (5.0, 1), (15.0, 1)])
def test_affinity_gradient_is_right_on_both_sides_of_camera_2(depth_m, sign):
    """Camera 2 is 0.8 m ahead; patch column 12 matches column 14, so the true depth is 1.8 m and below 0.8 m a point is behind it."""
    h, w, size = 15, 20, (config.H, config.W)
    K = torch.tensor([[280.0, 0, 140], [0, 280.0, 105], [0, 0, 1]])[None]
    ray, t = geometry.rays(K, h, w, size).flatten(2), torch.tensor([[0.0, 0.0, -0.8]])
    source, match = 7 * w + 12, 7 * w + 14
    joint = torch.zeros(1, h * w, h * w)
    joint[0, source, match] = 1
    mass, z = torch.zeros(1, h * w), torch.full((1, h * w), -1.0)                    # unmatched rays: any z, no mass
    mass[0, source], z[0, source] = 1, 1.8
    log_z = torch.full((1, h * w), math.log(depth_m), requires_grad=True)
    arm = gpt.ARMS['affinity_pred'](Encoder(pretrained=False))
    arm._objective(log_z, z, mass, joint, ray, t, ray, torch.full((1, 2, 1), 20.0)).backward()
    assert torch.isfinite(log_z.grad).all() and log_z.grad[0, source] * sign > 1e-3
    assert log_z.grad.abs().sum() == log_z.grad[0, source].abs()
