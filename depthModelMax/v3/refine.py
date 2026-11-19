"""Component D (high-resolution refinement) and E (optional uncertainty).

Stride-2 log-depth -> x2 convex upsampling guided by the stride-2 features (edges: pick one side, no blur)
-> edge-aware bounded residual at full resolution from the image, full-resolution RGB features and the
upsampled decoder features. The residual is tanh-bounded (|rho| <= ``refine_max``), zero-initialised (the
refiner starts as the identity), and centred over the image for the factorised models (so it cannot move the
global scale). Texture copy is discouraged structurally (bounded, residual, sees the coarse depth) and by the
multi-scale gradient-matching loss, which penalises depth gradients where the ground truth has none; no
image-gradient smoothness prior is used (that prior *creates* depth edges at texture edges).

Optional edge-adaptive gate (``ModelConfig.refine_edge_gate``, default OFF; experiment ``direct_edgegate``):

    rho = refine_max * tanh( g(x) * raw(x) ),     g(x) = 2 * sigmoid( w . [h(x), e(x)] + b ),  w = b = 0 at init

h are the refiner's hidden features and e(x) = max-pooled tanh(|grad log z_coarse| / 0.05) is a DETACHED depth-edge
cue computed from the coarse prediction (log-depth gradients are scale-free; detached so the gate cannot teach the
coarse branch to invent edges). At initialisation g == 1.0 exactly, so the gated model reproduces the ungated one
bit for bit (also when warm-started from a trained ungated checkpoint). g lies in (0, 2): it can switch the residual
off in flat regions or double its slope at depth edges, but the tanh bound |rho| <= refine_max is applied AFTER the
gate, so the gate cannot widen the range of the residual (the same bound the baseline has). Cost: 34 parameters, one
1x1 convolution and a few element-wise ops at full resolution (< 0.1% of the refiner's FLOPs).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .layers import ConvexUpsample, F32Conv2d, conv_block, masked_mean


EDGE_CUE_SCALE = 0.05      # log-depth change per pixel at which the edge cue is tanh(1) (a 5% depth step)


def edge_cue(log_depth: torch.Tensor) -> torch.Tensor:
    """(B,1,H,W) depth-edge evidence in [0, 1) from the log-depth gradient magnitude, widened by one pixel. Detached."""
    c = log_depth.detach().float()
    gx = F.pad((c[..., :, 1:] - c[..., :, :-1]).abs(), (0, 1, 0, 0))
    gy = F.pad((c[..., 1:, :] - c[..., :-1, :]).abs(), (0, 0, 0, 1))
    return F.max_pool2d(torch.tanh(torch.maximum(gx, gy) / EDGE_CUE_SCALE), 3, 1, 1)


class Refiner(nn.Module):
    def __init__(self, cfg: ModelConfig, centre: bool) -> None:
        super().__init__()
        self.cfg = cfg
        self.centre = centre
        self.up = ConvexUpsample(cfg.fine_ch) if cfg.convex_upsample else None
        self.rgb_full = conv_block(3, 16)
        self.feat_reduce = nn.Conv2d(cfg.fine_ch, 16, 1)
        hid = cfg.refine_hidden
        self.body = nn.Sequential(conv_block(1 + 3 + 32, hid), conv_block(hid, hid, dilation=2),
                                  conv_block(hid, hid, dilation=4), conv_block(hid, hid))
        self.correction = F32Conv2d(hid, 1, 3, padding=1)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)
        self.gate = None
        if cfg.refine_edge_gate:
            self.gate = F32Conv2d(hid + 1, 1, 1)           # [hidden features, edge cue] -> gate logit; zero init: g = 1
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def upsample(self, log_half: torch.Tensor, f2: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        if self.up is not None and tuple(log_half.shape[-2:]) == (hw[0] // 2, hw[1] // 2) and hw[0] % 2 == 0 and hw[1] % 2 == 0:
            return self.up(log_half, f2)
        return F.interpolate(log_half.float(), hw, mode='bilinear', align_corners=False)

    def forward(self, x: torch.Tensor, f2: torch.Tensor, log_half: torch.Tensor,
                image_mask: torch.Tensor | None) -> dict[str, torch.Tensor]:
        H, W = x.shape[-2:]
        coarse = self.upsample(log_half, f2, (H, W)).float()                      # (B, 1, H, W)
        mean = masked_mean(coarse, image_mask).detach()
        feats = torch.cat((F.interpolate(self.feat_reduce(f2), (H, W), mode='bilinear', align_corners=False),
                           self.rgb_full(x)), 1)
        h = self.body(torch.cat((((coarse - mean) / 2.0).to(feats.dtype), x.to(feats.dtype), feats), 1))
        raw = self.correction(h).float()
        out: dict[str, torch.Tensor] = {}
        if self.gate is not None:
            gate = 2.0 * torch.sigmoid(self.gate(torch.cat((h.float(), edge_cue(coarse)), 1)).float())
            raw = raw * gate
            out['refine_gate'] = gate
        rho = self.cfg.refine_max * torch.tanh(raw)
        if self.centre:
            rho = rho - masked_mean(rho, image_mask)
        return {'coarse_log_depth': coarse, 'refine_residual': rho, 'log_depth': coarse + rho, **out}


class UncertaintyHead(nn.Module):
    """Per-pixel Laplace scale b(x) of the log-depth error (log b in [-5, 1]); trained on the detached residual."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.body = nn.Sequential(conv_block(cfg.fine_ch + 1, 32), F32Conv2d(32, 1, 3, padding=1))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.constant_(self.body[-1].bias, -2.0)

    def forward(self, f2: torch.Tensor, log_half: torch.Tensor, hw: tuple[int, int],
                mask_half: torch.Tensor | None = None) -> torch.Tensor:
        z = (log_half.detach() - masked_mean(log_half.detach(), mask_half)).to(f2.dtype)
        lb = self.body(torch.cat((f2, z), 1)).float().clamp(-5.0, 1.0)
        return F.interpolate(lb, hw, mode='bilinear', align_corners=False)
