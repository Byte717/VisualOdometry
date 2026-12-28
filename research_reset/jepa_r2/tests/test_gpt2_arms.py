"""Known-answer test of the second outside batch: with perfect patch matches each loss must be lowest at the true depth."""
import math

import torch

from research_reset.jepa_r2 import config
from research_reset.jepa_r2.arms import gpt2
from research_reset.jepa_r2.model import Encoder

FX, TX, SHIFT = 220.0, 0.3, 2
TRUE_Z = FX * TX / (SHIFT * config.PATCH)          # 2.357 m
FACTORS = (0.5, 0.8, 1.0, 1.25, 2.0)


def _pairs(batch=2):
    K = torch.tensor([[FX, 0, config.W / 2], [0, FX, config.H / 2], [0, 0, 1.0]]).expand(batch, -1, -1)
    return {'image1': torch.zeros(batch, 3, config.H, config.W), 'image2': torch.ones(batch, 3, config.H, config.W), 'K1': K, 'K2': K,
            'R': torch.eye(3).expand(batch, -1, -1), 't': torch.tensor([[TX, 0.0, 0.0]]).expand(batch, -1)}


def _perfect_tokens(batch=2):
    """Photo-1 patch (r, c) and photo-2 patch (r, c + SHIFT) share a one-hot code.  The arms ask for photo 1 first."""
    h, w = config.H // config.PATCH, config.W // config.PATCH
    calls = []

    def tokens(enc):
        first = not calls
        calls.append(1)
        code = torch.zeros(h, w, h * (w + SHIFT))
        for r in range(h):
            for c in range(w):
                code[r, c, r * (w + SHIFT) + (c + SHIFT if first else c)] = 1.0
        return code.reshape(1, h * w, -1).expand(batch, -1, -1).contiguous()

    return tokens


def _run(monkeypatch, name, depth_m):
    arm = gpt2.ARMS[name](Encoder(pretrained=False))
    monkeypatch.setattr(gpt2, '_tokens', _perfect_tokens())
    torch.nn.init.zeros_(arm.head.weight)
    torch.nn.init.constant_(arm.head.bias, math.log(depth_m))
    _, logs = arm.pair_loss(_pairs(), 0)
    return logs


def test_each_arm_prefers_the_true_depth(monkeypatch):
    for name in gpt2.ARMS:
        runs = {f: _run(monkeypatch, name, TRUE_Z * f) for f in FACTORS}
        losses = {f: r[name] for f, r in runs.items()}
        assert min(losses, key=losses.get) == 1.0, (name, losses)
        assert all(v > 1 for k, v in runs[1.0].items() if k.endswith('_mass') and k != 'opposed_mass'), (name, runs[1.0])
