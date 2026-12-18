"""Candidate modules for MoGe-family metric geometry models (research_reset prototypes).

All modules are identity-preserving at initialisation (the modified model reproduces the pretrained predictions
exactly) and still receive non-zero gradients at step 0 through a zero-initialised output projection (the
LoRA/ControlNet construction: dL/dW_out = (dL/dy) x^T != 0 although W_out = 0).

Insertion point (MoGe-2 / FoundationGeo-style models): the fused encoder feature map F (B, C, h, w) at 1/14
resolution, between the ViT encoder and the convolutional neck, plus the CLS token c (B, C) that feeds the
metric-scale MLP.

* ``GLX``  (candidate A, "global-local exchange"):  K global tokens (CLS projection + K-1 learned queries) gather
  evidence from all patch tokens by cross-attention (local -> global), are refined by an MLP, and are broadcast
  back to every patch by a second cross-attention (global -> local).  F' = F + W_out(X'),  W_out = 0 at init.
  Optional scale readout: log s = MLP_cls(c) + MLP_g(G_0), last layer of MLP_g zero-initialised.
* ``LocalControl`` (control B2): a parameter-matched stack of residual 3x3 convolutions at the same insertion
  point, zero-initialised output; adds capacity without any global exchange.
* ``RegionalField`` (candidate B, hierarchical metric field): a bounded, zero-mean low-resolution log-scale field
  r(u) predicted from neck features;  D(u) = s * exp(r(u)) * (z(u) + t).  The weighted mean of r over the
  predicted-valid region is removed so r cannot duplicate the global scale (identifiability), and
  |r| <= r_max (tanh bound) so it cannot arbitrarily distort relative geometry.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def uv_grid(h: int, w: int, device, dtype) -> torch.Tensor:
    """Normalised view-plane coordinates in [-1, 1] x [-a, a] style (aspect-aware), shape (h*w, 2)."""
    ys = torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=device, dtype=dtype) * (h / max(h, w))
    xs = torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=device, dtype=dtype) * (w / max(h, w))
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')
    return torch.stack([gx, gy], dim=-1).reshape(-1, 2)


class CrossAttention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        self.nq = nn.LayerNorm(d)
        self.nk = nn.LayerNorm(d)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        b, nq, d = q.shape
        h = self.heads
        Q = self.q(self.nq(q)).view(b, nq, h, d // h).transpose(1, 2)
        K, V = self.kv(self.nk(kv)).chunk(2, dim=-1)
        K = K.view(b, -1, h, d // h).transpose(1, 2)
        V = V.view(b, -1, h, d // h).transpose(1, 2)
        out = F.scaled_dot_product_attention(Q, K, V)
        return self.o(out.transpose(1, 2).reshape(b, nq, d))


class GLX(nn.Module):
    def __init__(self, dim: int, d: int = 256, n_global: int = 8, heads: int = 8, scale_readout: bool = True,
                 bidirectional: bool = True):
        super().__init__()
        self.dim, self.d, self.n_global = dim, d, n_global
        self.scale_readout, self.bidirectional = scale_readout, bidirectional
        self.inp = nn.Linear(dim, d)
        self.pos = nn.Linear(2, d)
        self.cls_in = nn.Linear(dim, d)
        self.queries = nn.Parameter(torch.randn(n_global - 1, d) * 0.02)
        self.l2g = CrossAttention(d, heads)
        self.g_mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        if bidirectional:
            self.g2l = CrossAttention(d, heads)
            self.out = nn.Linear(d, dim)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        if scale_readout:
            self.scale_mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
            nn.init.zeros_(self.scale_mlp[-1].weight)
            nn.init.zeros_(self.scale_mlp[-1].bias)

    def forward(self, feat: torch.Tensor, cls: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, c, h, w = feat.shape
        x = feat.flatten(2).transpose(1, 2)                       # (B, N, C)
        X = self.inp(x) + self.pos(uv_grid(h, w, feat.device, feat.dtype))[None]
        G = torch.cat([self.cls_in(cls)[:, None], self.queries[None].expand(b, -1, -1)], dim=1)
        G = G + self.l2g(G, X)                                    # local -> global
        G = G + self.g_mlp(G)
        out = {'global_tokens': G}
        if self.bidirectional:
            delta = self.out(self.g2l(X, G))                      # global -> local, (B, N, C), zero at init
            out['features'] = feat + delta.transpose(1, 2).reshape(b, c, h, w)
        else:
            out['features'] = feat
        if self.scale_readout:
            out['delta_log_scale'] = self.scale_mlp(G[:, 0]).squeeze(-1)
        return out


class LocalControl(nn.Module):
    """Parameter-matched local control: residual 3x3 conv blocks at the insertion point, zero-initialised output."""

    def __init__(self, dim: int, hidden: int = 128, blocks: int = 2):
        super().__init__()
        self.inp = nn.Conv2d(dim, hidden, 1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.GroupNorm(8, hidden), nn.GELU(), nn.Conv2d(hidden, hidden, 3, padding=1, padding_mode='replicate'),
                                                   nn.GELU(), nn.Conv2d(hidden, hidden, 3, padding=1, padding_mode='replicate'))
                                     for _ in range(blocks)])
        self.out = nn.Conv2d(hidden, dim, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feat: torch.Tensor, cls: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.inp(feat)
        for blk in self.blocks:
            x = x + blk(x)
        return {'features': feat + self.out(x)}


class RegionalField(nn.Module):
    """Bounded zero-mean low-resolution log-scale field from the neck's coarsest-but-one level."""

    def __init__(self, in_ch: int, grid: int = 8, r_max: float = 0.25, hidden: int = 64):
        super().__init__()
        self.grid, self.r_max = grid, r_max
        self.net = nn.Sequential(nn.Conv2d(in_ch, hidden, 3, padding=1), nn.GELU(), nn.Conv2d(hidden, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, neck_feat: torch.Tensor, out_hw, valid_prob: Optional[torch.Tensor] = None) -> torch.Tensor:
        b = neck_feat.shape[0]
        h, w = out_hw
        gh = self.grid
        gw = max(1, round(self.grid * w / h))
        # integer average pooling then bilinear resampling (non-divisible adaptive pooling and antialiased
        # interpolation backward are not implemented on MPS)
        k = max(1, min(neck_feat.shape[-2] // gh, neck_feat.shape[-1] // gw))
        coarse = F.interpolate(F.avg_pool2d(neck_feat, k, k, ceil_mode=True), (gh, gw), mode='bilinear', align_corners=False)
        r = self.r_max * torch.tanh(self.net(coarse) / self.r_max)          # (B,1,gh,gw), |r| < r_max
        r = F.interpolate(r, (h, w), mode='bilinear', align_corners=False)[:, 0]
        wgt = torch.ones_like(r) if valid_prob is None else valid_prob.detach().clamp(0, 1)
        mean = (r * wgt).sum((1, 2), keepdim=True) / wgt.sum((1, 2), keepdim=True).clamp_min(1e-6)
        return r - mean                                                       # weighted mean exactly 0


def count_params(m: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in m.parameters() if (p.requires_grad or not trainable_only))


class ModifiedMoGe(nn.Module):
    """MoGe-2 + optional candidate module, operating on (possibly cached) encoder outputs.

    ``variant``: 'base' | 'local' | 'glx' | 'glx_noscale' | 'glx_oneway' | 'field'
    """

    def __init__(self, base: nn.Module, variant: str = 'base', glx_dim: int = 256, n_global: int = 8,
                 local_hidden: Optional[int] = None, field_grid: int = 8):
        super().__init__()
        self.base, self.variant = base, variant
        C = base.encoder.output_projections[0].out_channels
        self.module = None
        self.field = None
        if variant in ('glx', 'glx_noscale', 'glx_oneway'):
            self.module = GLX(C, glx_dim, n_global, scale_readout=(variant != 'glx_noscale'),
                              bidirectional=(variant != 'glx_oneway'))
        elif variant == 'local':
            self.module = LocalControl(C, hidden=local_hidden or 128)
        elif variant == 'field':
            self.field = RegionalField(in_ch=base.neck.input_blocks[1].out_channels, grid=field_grid)
        elif variant != 'base':
            raise ValueError(variant)

    def new_parameters(self):
        mods = [m for m in (self.module, self.field) if m is not None]
        return [p for m in mods for p in m.parameters()]

    def forward_features(self, enc: Dict, need_neck: bool = False) -> Dict[str, torch.Tensor]:
        from research_reset.models import moge_adapter as MA
        feat, cls = enc['features'], enc['cls']
        extra = {}
        if self.module is not None:
            o = self.module(feat, cls)
            feat = o['features']
            if 'delta_log_scale' in o:
                extra['delta_log_scale'] = o['delta_log_scale']
        dec = MA.decode(self.base, enc, features=feat, return_neck=(self.field is not None or need_neck))
        if 'delta_log_scale' in extra:
            dec['log_scale'] = dec['log_scale'] + extra['delta_log_scale']
        if self.field is not None:
            h, w = enc['image_hw']
            dec['log_field'] = self.field(dec['neck'][1], (h, w), dec.get('mask'))
        return dec
