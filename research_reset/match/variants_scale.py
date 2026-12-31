"""A shape-only auxiliary loss, more encoder tokens and a ViT-B variant, each with its matched control.

Drafted by an outside job (GPT-6.2-sol-pro) on 2026-12-28, reviewed and checked.  Run with train.py's arguments:
python -m research_reset.match.variants_scale --model detail12_affine --run ...
The ViT-B models need the plain DINOv2-B/14 weights through --encoder.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from research_reset.match import candidates as c
from research_reset.match import variants as v


class _MoreTokens(v._FullEncoder):
    def forward(self, image, size):
        maps, pooled = super().forward(image, c._grid(image, 1600))
        return c._resize(maps, size), pooled


class Detail12Tokens1600(v._Wrapped):
    """Increase the encoder's sampling density while keeping the decoder grid fixed."""
    name = 'detail12_tokens1600'

    def __init__(self):
        super().__init__()
        self.encoder = _MoreTokens(self.encoder)


class _ViTBase(c.DinoVisionTransformer):
    """Full DINOv2 ViT-B/14, with the same taps and resize as Detail12."""

    def __init__(self, checkpoint_blocks):
        super().__init__(img_size=518, patch_size=14, embed_dim=768, num_heads=12,
                         depth=12, block_chunks=0, init_values=1.)
        self.checkpoint_blocks = checkpoint_blocks
        self.mask_token.requires_grad_(False)
        self.register_buffer('mean', torch.tensor([.485, .456, .406])[None, :, None, None],
                             persistent=False)
        self.register_buffer('std', torch.tensor([.229, .224, .225])[None, :, None, None],
                             persistent=False)

    def interpolate_pos_encoding(self, x, h, w):
        side = math.isqrt(self.pos_embed.shape[1] - 1)
        grid = self.pos_embed[:, 1:].transpose(1, 2).reshape(1, self.embed_dim, side, side)
        grid = c._resize(grid, (h // 14, w // 14)).flatten(2).transpose(1, 2)
        return torch.cat((self.pos_embed[:, :1], grid), 1).to(x.dtype)

    def forward(self, image, size):
        rows, cols = size
        rgb = c._resize(image, (14 * rows, 14 * cols))
        x = self.prepare_tokens_with_masks((rgb - self.mean) / self.std)
        maps = []
        recompute = self.checkpoint_blocks and self.training and torch.is_grad_enabled()
        for index, block in enumerate(self.blocks, 1):
            x = checkpoint(block, x, use_reentrant=False) if recompute else block(x)
            if index in (2, 4, 6, 12):
                tokens = self.norm(x)
                maps.append(tokens[:, 1:].transpose(1, 2).reshape(
                    image.shape[0], self.embed_dim, rows, cols))
        pooled = torch.cat((tokens[:, 0], tokens[:, 1:].mean(1)), 1)
        return torch.cat(maps, 1), pooled


class DetailViTB(c.DetailDepth):
    """Scaled control: full ViT-B, unchanged decoder, camera and metric loss."""
    name = 'detail_vitb'
    encoder_name = 'dinov2_vitb14'

    def __init__(self, checkpoint_blocks=True):
        super().__init__()
        self.encoder = _ViTBase(checkpoint_blocks)
        width = self.encoder.embed_dim
        self.project = c._conv(4 * width, 128, 1)
        self.scene = nn.Sequential(nn.LayerNorm(2 * width), c.MLP([2 * width, 128, 5]))
        nn.init.normal_(self.scene[-1][-1].weight, std=.001)
        nn.init.zeros_(self.scene[-1][-1].bias)

    def load_encoder(self, state_dict):
        self.encoder.load_state_dict(state_dict, strict=True)


def _standardize(values, weights, count):
    mean = (values * weights).sum((2, 4), keepdim=True) / count
    centered = values - mean
    variance = (centered.square() * weights).sum((2, 4), keepdim=True) / count
    # A relative floor keeps flat or nearly flat tiles from amplifying noise.
    floor = .02 * mean.clamp_min(1e-4)
    return centered * (variance + floor.square()).rsqrt()


def _affine_tiles(prediction, target, valid, tile_size, shift):
    """One per-photo residual and support flag after local linear-Z standardization."""
    batch, height, width = target.shape
    rows, cols = (height, width) if tile_size is None else (tile_size, tile_size)
    top, left = (0, 0) if tile_size is None else (shift[0] % rows, shift[1] % cols)
    pad = (left, -(left + width) % cols, top, -(top + height) % rows)

    def tiles(x):
        x = F.pad(x, pad)
        return x.reshape(batch, x.shape[1] // rows, rows, x.shape[2] // cols, cols)

    weights = tiles(valid.float())
    count = weights.sum((2, 4), keepdim=True)
    keep = weights * (count >= 32)
    safe_count = count.clamp_min(1)
    pred_z = _standardize(tiles(prediction), weights, safe_count)
    true_z = _standardize(tiles(target), weights, safe_count)
    pixels = keep.sum((1, 2, 3, 4))
    loss = (c._robust(pred_z - true_z) * keep).sum((1, 2, 3, 4))
    return loss / pixels.clamp_min(1), pixels > 0


def _affine_shape(field, target, valid, sharp, step):
    # Remove the predicted scene log scale before converting to positive Z.
    # The camera factor would also be a per-image constant, so it is unnecessary.
    relative_z = (field - field.mean((-2, -1), keepdim=True)).clamp(-8., 8.).exp()
    shift = (step * 37, step * 53)
    terms, support = zip(
        _affine_tiles(relative_z, target, valid, None, shift),
        _affine_tiles(relative_z, target, valid, 120, shift),
        _affine_tiles(relative_z, target, valid & sharp, 40, shift),
    )
    scales = torch.stack(support).sum(0).clamp_min(1)
    return (torch.stack(terms).sum(0) / scales).mean()


class _AffineShapeLoss:
    shape_weight = .25

    def loss(self, batch, step):
        if not self.shape_weight:
            return super().loss(batch, step)

        image, K = batch['image'], batch['K']
        target = batch['depth'].float()
        valid = batch['valid'].bool() & torch.isfinite(target) & (target > 0)
        target = torch.where(valid, target, 1.)
        log_z = target.log()
        field, estimate, _ = self(image)
        error = self._log_z(image, field, estimate) - log_z
        known = self._log_z(image, field, K) - log_z
        metric = c._masked(c._robust(error), valid)
        calibrated = c._masked(c._robust(known), valid)
        sharp = batch['sharp'].bool()[:, None, None]
        edge = c._edges(error, valid & sharp)
        f, center = c._intrinsics(estimate)
        ft, ct = c._intrinsics(K)
        camera = c._robust((f / ft).log()).mean() + 2 * c._robust((center - ct) / image.shape[-1]).mean()
        shape = _affine_shape(field, target, valid, sharp, step)
        total = metric + .5 * calibrated + .4 * camera + .5 * edge + self.shape_weight * shape
        stats = dict(loss=total, metric=metric, calibrated=calibrated, camera=camera, edge=edge, shape=shape)
        return total, {key: value.detach().item() for key, value in stats.items()}


class Detail12Affine(_AffineShapeLoss, v.Detail12):
    """Full ViT-S with the linear-Z shape auxiliary."""
    name = 'detail12_affine'


class DetailViTBAffine(_AffineShapeLoss, DetailViTB):
    """Full ViT-B with the same shape auxiliary and decoder as the ViT-S arm."""
    name = 'detail_vitb_affine'


BUILDERS = {model.name: model for model in (
    Detail12Tokens1600, Detail12Affine, DetailViTB, DetailViTBAffine,
)}


def main(argv=None):
    from research_reset.match import train

    original_build = train.build

    def build(name):
        if name in BUILDERS:
            return BUILDERS[name]()
        return original_build(name)

    train.build = build
    try:
        return train.main(argv)
    finally:
        train.build = original_build


if __name__ == '__main__':
    raise SystemExit(main())
