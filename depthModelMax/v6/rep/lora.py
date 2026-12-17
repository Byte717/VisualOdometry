"""Identity-initialised low-rank adapters (LoRA, Hu et al. 2021). Out = W x + (alpha / r) B A x with B = 0 at initialisation, so the adapted
network reproduces the pretrained network exactly before the first update. Adapters can be switched off to obtain the frozen teacher."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 8.0):
        super().__init__()
        self.base, self.r, self.scale, self.enabled = base, r, alpha / r, True
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            y = y + (x @ self.A.t()) @ self.B.t() * self.scale
        return y


def inject_lora(blocks, r=8, alpha=8.0, targets=('attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2')):
    """Wrap the named Linear layers of each transformer block. Returns the list of created adapters."""
    made = []
    for blk in blocks:
        for t in targets:
            parent = blk
            *path, leaf = t.split('.')
            for p in path:
                parent = getattr(parent, p)
            lin = getattr(parent, leaf)
            assert isinstance(lin, nn.Linear), t
            ad = LoRALinear(lin, r, alpha)
            setattr(parent, leaf, ad)
            made.append(ad)
    return made


def set_lora_enabled(module: nn.Module, flag: bool):
    for m in module.modules():
        if isinstance(m, LoRALinear):
            m.enabled = flag
