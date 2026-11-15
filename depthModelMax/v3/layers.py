"""Building blocks: attention (PyTorch scaled_dot_product_attention), transformer layers, conv blocks,
top-down fusion, convex upsampling, positional embeddings. V3's own implementations."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(cin: int, cout: int, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, padding=dilation, dilation=dilation, bias=False),
                         nn.GroupNorm(min(8, cout), cout), nn.GELU())


class F32Linear(nn.Linear):
    """Linear layer evaluated in float32 even under bf16 autocast. Used for the scalar outputs that become
    log-depth or log-scale: bf16 has ~3 significant digits, i.e. up to ~0.8% depth quantisation at |log z| ~ 3."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            return F.linear(x.float(), self.weight.float(), None if self.bias is None else self.bias.float())


class F32Conv2d(nn.Conv2d):
    """Conv2d evaluated in float32 under autocast (final 1-channel depth / gate / residual outputs)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            return self._conv_forward(x.float(), self.weight.float(), None if self.bias is None else self.bias.float())


def zero_(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


class ResidualConv(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class Fuse(nn.Module):
    """Refine a pyramid level and add the upsampled coarser path (DPT / RefineNet style, resolution-explicit)."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.skip = ResidualConv(ch)
        self.out = ResidualConv(ch)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, level: torch.Tensor, coarse: torch.Tensor | None = None) -> torch.Tensor:
        x = self.skip(level)
        if coarse is not None:
            x = x + F.interpolate(coarse, x.shape[-2:], mode='bilinear', align_corners=False)
        return self.proj(self.out(x))


class Attention(nn.Module):
    """Multi-head attention through F.scaled_dot_product_attention (flash / memory-efficient kernels when the
    inputs allow it). Optional positional terms are added to queries and keys only, never to values."""

    def __init__(self, dim: int, heads: int, kv_dim: int | None = None) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f'dim {dim} not divisible by heads {heads}')
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(kv_dim or dim, dim)
        self.v = nn.Linear(kv_dim or dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None, q_pos: torch.Tensor | None = None,
                k_pos: torch.Tensor | None = None, mask: torch.Tensor | None = None) -> torch.Tensor:
        """x (B, N, C); ctx (B, M, Ck) (default x); mask (B, M) bool, True = may attend."""
        ctx = x if ctx is None else ctx
        B, N, C = x.shape
        M = ctx.shape[1]
        h = self.heads
        q = self.q(x if q_pos is None else x + q_pos).view(B, N, h, C // h).transpose(1, 2)
        k = self.k(ctx if k_pos is None else ctx + k_pos).view(B, M, h, C // h).transpose(1, 2)
        v = self.v(ctx).view(B, M, h, C // h).transpose(1, 2)
        attn_mask = None
        if mask is not None:
            attn_mask = mask[:, None, None, :].expand(B, 1, N, M)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj(out.transpose(1, 2).reshape(B, N, C))


class MLP(nn.Sequential):
    def __init__(self, dim: int, ratio: int = 4) -> None:
        super().__init__(nn.Linear(dim, dim * ratio), nn.GELU(), nn.Linear(dim * ratio, dim))


class SelfBlock(nn.Module):
    """Pre-norm transformer layer: self-attention + MLP."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.mlp = MLP(dim)

    def forward(self, x: torch.Tensor, pos: torch.Tensor | None = None, mask: torch.Tensor | None = None) -> torch.Tensor:
        y = self.n1(x)
        x = x + self.attn(y, q_pos=pos, k_pos=pos, mask=mask)
        return x + self.mlp(self.n2(x))


class QueryBlock(nn.Module):
    """Learned-query decoder layer (DETR / Mask2Former style): queries cross-attend to image tokens, then
    self-attend among themselves together with optional context tokens (e.g. camera / scale tokens), then MLP."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.nq, self.nkv, self.ns, self.nm = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.cross = Attention(dim, heads)
        self.self_attn = Attention(dim, heads)
        self.mlp = MLP(dim)

    def forward(self, q: torch.Tensor, kv: torch.Tensor, k_pos: torch.Tensor | None = None,
                mask: torch.Tensor | None = None, extra: torch.Tensor | None = None) -> torch.Tensor:
        q = q + self.cross(self.nq(q), self.nkv(kv), k_pos=k_pos, mask=mask)
        seq = q if extra is None else torch.cat((q, extra), 1)
        y = self.ns(seq)
        q = q + self.self_attn(y[:, :q.shape[1]], y)
        return q + self.mlp(self.nm(q))


def sincos_2d(h: int, w: int, dim: int, device=None) -> torch.Tensor:
    """Fixed 2-D sine/cosine positional embedding (1, h*w, dim) of normalised grid coordinates (camera-free)."""
    if dim % 4:
        raise ValueError('dim must be a multiple of 4')
    y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=device), torch.linspace(-1, 1, w, device=device), indexing='ij')
    k = dim // 4
    omega = 1.0 / (100.0 ** (torch.arange(k, device=device, dtype=torch.float32) / max(1, k - 1)))
    parts = []
    for c in (x, y):
        a = c.flatten()[:, None] * omega[None] * math.pi
        parts += [torch.sin(a), torch.cos(a)]
    return torch.cat(parts, 1)[None]


class ConvexUpsample(nn.Module):
    """x2 convex upsampling (RAFT): every fine pixel is a learned convex combination of its 3x3 coarse
    neighbourhood. Edges are reproduced by choosing one side of a discontinuity instead of blending both, and
    the output stays within the local range of the input (no overshoot)."""

    def __init__(self, in_ch: int, hidden: int = 64, factor: int = 2) -> None:
        super().__init__()
        self.f = factor
        self.mask = nn.Sequential(nn.Conv2d(in_ch, hidden, 3, padding=1), nn.GELU(), nn.Conv2d(hidden, 9 * factor * factor, 1))
        zero_(self.mask[-1])   # uniform weights at init = a smooth 3x3 average

    def forward(self, x: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        """x (B, C, h, w) values to upsample; feats (B, Cf, h, w) guidance at the same resolution."""
        B, C, h, w = x.shape
        f = self.f
        m = self.mask(feats).float().view(B, 1, 9, f, f, h, w).softmax(2)
        patches = F.unfold(x.float(), 3, padding=1).view(B, C, 9, 1, 1, h, w)
        # replicate padding for borders: unfold zero-pads, so renormalise by the weight on in-image neighbours
        ones = F.unfold(torch.ones(1, 1, h, w, device=x.device), 3, padding=1).view(1, 1, 9, 1, 1, h, w)
        m = m * ones
        m = m / m.sum(2, keepdim=True).clamp_min(1e-6)
        up = (m * patches).sum(2)                                    # (B, C, f, f, h, w)
        return up.permute(0, 1, 4, 2, 5, 3).reshape(B, C, h * f, w * f)


def masked_mean(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Mean over (H, W) per image and channel, (B, C, 1, 1); ``mask`` (B, 1, H, W) weights (None = all pixels)."""
    if mask is None:
        return x.mean((-2, -1), keepdim=True)
    m = mask.to(x.dtype)
    return (x * m).sum((-2, -1), keepdim=True) / m.sum((-2, -1), keepdim=True).clamp_min(1.0)


def resize_mask(mask: torch.Tensor | None, hw: tuple[int, int]) -> torch.Tensor | None:
    """Image-area mask (B, 1, H, W) -> (B, 1, h, w) float (area-weighted coverage > 0.5)."""
    if mask is None:
        return None
    if tuple(mask.shape[-2:]) == tuple(hw):
        return mask.float()
    return (F.adaptive_avg_pool2d(mask.float(), hw) > 0.5).float()
