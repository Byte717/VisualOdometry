"""Shared visual foundation: DINOv2 (cached timm weights) -> multiscale feature pyramid + global context.

    RGB (B,3,H,W), H, W multiples of 14
      -> DINOv2 blocks (4 taps, normalised) + class token readout             (ViT-L: blocks 5, 12, 18, 24)
      -> reassemble at strides 3.5 / 7 / 14 / 28 (x4, x2, x1, x0.5 of the patch grid)
      -> top-down fusion: 28 -> 14 -> [context transformer: 2 self-attention layers over the stride-14 level]
                          -> 7 -> 3.5 -> stride-2 fine features (+ stride-2 RGB skip)

Outputs ``p14`` / ``p7`` / ``p3`` (width C) and ``f2`` (``fine_ch``, H/2 x W/2), the final class token
``cls``. Identical for all three experiments; only the heads that consume it differ.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .layers import Fuse, SelfBlock, conv_block, sincos_2d

BACKBONES = {
    # name: (timm id, intermediate block indices (0-based), extra timm kwargs)
    'small': ('vit_small_patch14_dinov2.lvd142m', (2, 5, 8, 11), {}),
    'base': ('vit_base_patch14_dinov2.lvd142m', (2, 5, 8, 11), {}),
    'large': ('vit_large_patch14_dinov2.lvd142m', (4, 11, 17, 23), {}),
    'giant': ('vit_giant_patch14_dinov2.lvd142m', (9, 19, 29, 39), {}),
    # unit tests only: a 4-block, 64-dim randomly initialised ViT with the DINOv2 patch-14 layout
    'test_tiny': ('vit_small_patch14_dinov2.lvd142m', (0, 1, 2, 3), {'depth': 4, 'embed_dim': 64, 'num_heads': 2}),
}


class DinoPyramid(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        import timm  # lazily: data-only and pure-Python tools never need it

        if cfg.backbone not in BACKBONES:
            raise ValueError(f'backbone must be one of {list(BACKBONES)}')
        timm_id, indices, extra = BACKBONES[cfg.backbone]
        if cfg.backbone == 'test_tiny' and cfg.pretrained:
            raise ValueError('test_tiny has no pretrained weights')
        self.timm_id = timm_id
        self.vit = timm.create_model(timm_id, pretrained=cfg.pretrained, dynamic_img_size=True, num_classes=0,
                                     **{**extra, **cfg.backbone_overrides})
        depth = len(self.vit.blocks)
        self.indices = [min(i, depth - 1) for i in indices]
        self.patch = self.vit.patch_embed.patch_size[0]
        self.embed = self.vit.embed_dim
        # Activation checkpointing is done here (non-reentrant, per block), not with timm's switch: a reentrant
        # checkpoint returns outputs without grad when the block's INPUT does not require grad, which is exactly
        # the situation of the first trainable block during gradual unfreezing (lower blocks frozen).
        self.ckpt = bool(cfg.grad_checkpointing)
        C = cfg.width
        self.readout = nn.ModuleList(nn.Linear(2 * self.embed, self.embed) for _ in range(4))
        self.reassemble = nn.ModuleList()
        for scale in (4, 2, 1, 0.5):
            layers = [nn.Conv2d(self.embed, C, 1)]
            if scale == 4:
                layers.append(nn.ConvTranspose2d(C, C, 4, 4))
            elif scale == 2:
                layers.append(nn.ConvTranspose2d(C, C, 2, 2))
            elif scale == 0.5:
                layers.append(nn.Conv2d(C, C, 3, 2, 1))
            layers.append(nn.Conv2d(C, C, 3, padding=1, bias=False))
            self.reassemble.append(nn.Sequential(*layers))
        self.fuse28, self.fuse14, self.fuse7, self.fuse3 = Fuse(C), Fuse(C), Fuse(C), Fuse(C)
        self.context = nn.ModuleList(SelfBlock(C, cfg.heads) for _ in range(cfg.context_layers))
        self.context_norm = nn.LayerNorm(C)
        self.rgb_half = nn.Sequential(conv_block(3, 32, stride=2), conv_block(32, 32))
        self.fine = nn.Sequential(conv_block(C + 32, cfg.fine_ch), conv_block(cfg.fine_ch, cfg.fine_ch))

    # ------------------------------------------------------------------
    def block_count(self) -> int:
        return len(self.vit.blocks)

    def set_trainable_blocks(self, last: int) -> int:
        """Freeze the ViT except its top ``last`` blocks (-1 = everything, 0 = nothing). Returns trainable count."""
        blocks = self.vit.blocks
        n = len(blocks) if last < 0 else min(last, len(blocks))
        for p in self.vit.parameters():
            p.requires_grad_(last < 0)
        for b in list(blocks)[len(blocks) - n:]:
            for p in b.parameters():
                p.requires_grad_(True)
        if n and hasattr(self.vit, 'norm'):
            for p in self.vit.norm.parameters():
                p.requires_grad_(True)
        return sum(p.numel() for p in self.vit.parameters() if p.requires_grad)

    def vit_trainable(self) -> bool:
        return any(p.requires_grad for p in self.vit.parameters())

    def vit_intermediates(self, x: torch.Tensor, checkpointed: bool) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Normalised NCHW features and prefix tokens at ``self.indices``. ``checkpointed`` runs the blocks
        through torch.utils.checkpoint (use_reentrant=False) when they have trainable parameters; otherwise timm's
        own ``forward_intermediates``. Both follow timm's forward_features (patch_embed, _pos_embed, patch_drop,
        norm_pre, blocks, norm); tests/test_model.py checks that they agree."""
        v = self.vit
        if not checkpointed:
            feats, prefix = zip(*v.forward_intermediates(
                x, indices=self.indices, norm=True, output_fmt='NCHW', intermediates_only=True, return_prefix_tokens=True))
            return list(feats), list(prefix)
        from torch.utils.checkpoint import checkpoint
        B, _, H, W = x.shape
        t = v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(x))))
        npre = int(getattr(v, 'num_prefix_tokens', 1))
        feats, prefix = [], []
        want = sorted(set(self.indices))
        for i, blk in enumerate(list(v.blocks)[:want[-1] + 1]):
            if any(p.requires_grad for p in blk.parameters()):
                t = checkpoint(blk, t, use_reentrant=False)
            else:
                t = blk(t)
            if i in want:
                y = v.norm(t)
                prefix.append(y[:, :npre])
                feats.append(y[:, npre:].reshape(B, H // self.patch, W // self.patch, -1).permute(0, 3, 1, 2).contiguous())
        order = [want.index(i) for i in self.indices]
        return [feats[k] for k in order], [prefix[k] for k in order]

    def encode(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        grad = self.vit_trainable() and torch.is_grad_enabled()
        with torch.set_grad_enabled(grad):
            feats, prefix = self.vit_intermediates(x, checkpointed=self.ckpt and grad and self.training)
        out = []
        for i, (f, pre) in enumerate(zip(feats, prefix)):
            cls = pre[:, 0][:, :, None, None].expand_as(f)
            f = self.readout[i](torch.cat((f, cls), 1).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            out.append(self.reassemble[i](F.gelu(f)))
        return out, prefix[-1][:, 0]

    def forward(self, x: torch.Tensor, token_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """``token_mask`` (B, h14*w14) bool: stride-14 positions inside the (unpadded) image, or None."""
        B, _, H, W = x.shape
        if H % self.patch or W % self.patch:
            raise ValueError(f'input H, W must be multiples of {self.patch}; use SGTT.predict for arbitrary sizes')
        (l3, l7, l14, l28), cls = self.encode(x)
        p28 = self.fuse28(l28)
        p14 = self.fuse14(l14, p28)
        h, w = p14.shape[-2:]
        t = p14.flatten(2).transpose(1, 2)                       # (B, h*w, C)
        pos = sincos_2d(h, w, t.shape[-1], t.device).to(t.dtype)
        for blk in self.context:
            t = blk(t, pos, token_mask)
        p14 = p14 + self.context_norm(t).transpose(1, 2).reshape(B, -1, h, w)
        p7 = self.fuse7(l7, p14)
        p3 = self.fuse3(l3, p7)
        up = F.interpolate(p3, (H // 2, W // 2), mode='bilinear', align_corners=False)
        f2 = self.fine(torch.cat((up, self.rgb_half(x)), 1))
        return {'p14': p14, 'p7': p7, 'p3': p3, 'f2': f2, 'cls': cls}
