"""A middle/late ViT readout and an RGB-guided pyramid of canonical log-depth residuals.

Drafted by an outside job (GPT-6.2-astra-pro) on 2026-12-28, reviewed and checked.  Run with train.py's arguments:
python -m research_reset.match.variants_arch --model detail_pyramid --run ...
"""
from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from research_reset.match import candidates as c
from research_reset.match import variants


class _TapEncoder(nn.Module):
    """Keep official DINO key names inside backbone; taps are one-based here."""

    def __init__(self, backbone, depth=12):
        super().__init__()
        self.backbone = backbone
        # As in Detail12: allocate distinct slots, strictly loaded before training.
        for i in range(len(backbone.blocks), depth):
            backbone.blocks.append(deepcopy(backbone.blocks[i - 4]))

    def forward(self, image, size):
        return self.backbone(image, size, taps=(6, len(self.backbone.blocks)))


class DetailPair(variants._Wrapped):
    """Bridge: Detail12's RGB decoder, convex head and joint scene readout, but just taps 6/12."""

    name = 'detail_pair'

    def __init__(self):
        super().__init__()
        self.encoder = _TapEncoder(self.encoder)
        self.project = c._conv(2 * 384, 128, 1)


class _SceneHeads(nn.Module):
    """Maintain the candidate scene interface: [log scale, log fx/fy, centre offsets]."""

    def __init__(self, camera):
        super().__init__()
        self.camera = camera
        self.scale = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 192), nn.SiLU(), nn.Linear(192, 1))
        nn.init.normal_(self.scale[-1].weight, std=.001)
        nn.init.zeros_(self.scale[-1].bias)

    def forward(self, pooled):
        return torch.cat((self.scale(pooled[:, :384]), self.camera(pooled)), dim=1)


class _Refine(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.delta = nn.Sequential(c._conv(width, width), nn.Conv2d(width, width, 3, padding=1))

    def forward(self, x):
        return x + self.delta(x)


def _shape_head(width, phases=1):
    # The canonical field removes the spatial mean. Start all subpixel phases
    # with the same filter, but a nonzero one so the neck trains on step one.
    head = nn.Conv2d(width, phases ** 2, 1, bias=False)
    with torch.no_grad():
        nn.init.normal_(head.weight, std=.01)
        if phases > 1:
            head.weight[1:].copy_(head.weight[:1].clone().expand_as(head.weight[1:]))
    return head


class DetailPyramid(c._MetricMixin, c.MetricModel):
    """One global pass. Late patches establish layout; earlier patches and RGB refine it."""

    name = 'detail_pyramid'
    depth = 12
    encoder_tokens = 1200
    middle_skip = True
    use_uv = True
    use_rgb = True
    multilevel_depth = True
    output_phases = 2
    separate_scale = True

    def __init__(self):
        super().__init__(4 if self.separate_scale else 5)
        self.encoder = _TapEncoder(self.encoder, self.depth)
        if self.separate_scale:
            self.scene = _SceneHeads(self.scene)

        widths = (256, 160, 96, 48)
        self.layout = c._conv(384, widths[0], 1)
        self.skip = nn.Conv2d(384, widths[1], 1)
        self.transitions = nn.ModuleList(c._conv(a, b, 1) for a, b in zip(widths, widths[1:]))
        self.refine = nn.ModuleList(_Refine(width) for width in widths)
        self.uv = nn.ModuleList(nn.Conv2d(2, width, 1, bias=False) for width in widths) if self.use_uv else None
        self.rgb = nn.Conv2d(12, widths[-1], 1) if self.use_rgb else None
        self.coarse_heads = nn.ModuleList(_shape_head(width) for width in widths[:-1] if self.multilevel_depth)
        self.fine_head = _shape_head(widths[-1], self.output_phases)

    def load_encoder(self, state_dict):
        # The eight-block control discards only blocks that don't exist.
        # _MetricMixin.param_groups assigns the entire wrapper to the encoder LR.
        backbone = self.encoder.backbone
        omitted = tuple(f'blocks.{i}.' for i in range(len(backbone.blocks), 12))
        backbone.load_state_dict({k: v for k, v in state_dict.items() if not k.startswith(omitted)}, strict=True)

    def forward(self, image):
        # Keep output sampling and the RGB skip fixed during the encoder-token ablation.
        h, w = c._grid(image, 1200)
        maps, pooled = self.encoder(image, c._grid(image, self.encoder_tokens))
        middle, late = maps.chunk(2, dim=1)
        features = c._resize(self.layout(late), (h, w))
        skip = self.skip(middle if self.middle_skip else late)
        shape = None
        for level, block in enumerate(self.refine):
            size = (h * 2 ** level, w * 2 ** level)
            if level:
                features = c._resize(self.transitions[level - 1](features), size)
            if level == 1:
                features = features + c._resize(skip, size)
            if level == len(self.refine) - 1 and self.rgb is not None:
                rgb = c._resize(image, (2 * size[0], 2 * size[1]))
                features = features + self.rgb(F.pixel_unshuffle(rgb - .5, 2))
            if self.uv is not None:
                # Singleton batch broadcasts across photos with the same aspect.
                features = features + self.uv[level](c._uv(image, size).to(features.dtype))
            features = block(features)
            if level < len(self.coarse_heads):
                delta = self.coarse_heads[level](features)
                shape = delta if shape is None else c._resize(shape, size) + delta

        raw = F.pixel_shuffle(self.fine_head(features), self.output_phases)
        if shape is not None:
            raw = raw + c._resize(shape, raw.shape[-2:])
        return self._canonical(image, raw, pooled)


class DetailPyramidJoint(DetailPyramid):
    name, separate_scale = 'detail_pyramid_joint', False


class DetailPyramidLast(DetailPyramid):
    name, middle_skip = 'detail_pyramid_last', False


class DetailPyramid8(DetailPyramid):
    name, depth = 'detail_pyramid8', 8


class DetailPyramidOneHead(DetailPyramid):
    name, multilevel_depth = 'detail_pyramid_one_head', False


class DetailPyramidHalf(DetailPyramid):
    name, output_phases = 'detail_pyramid_half', 1


class DetailPyramidNoRGB(DetailPyramid):
    name, use_rgb = 'detail_pyramid_no_rgb', False


class DetailPyramidNoUV(DetailPyramid):
    name, use_uv = 'detail_pyramid_no_uv', False


class DetailPyramidNative(DetailPyramid):
    name, encoder_tokens = 'detail_pyramid_native', 1568


BUILDERS = {cls.name: cls for cls in (
    DetailPair, DetailPyramid, DetailPyramidJoint, DetailPyramidLast, DetailPyramid8,
    DetailPyramidOneHead, DetailPyramidHalf, DetailPyramidNoRGB, DetailPyramidNoUV, DetailPyramidNative,
)}


if __name__ == '__main__':
    from research_reset.match import train

    variants.BUILD.update(BUILDERS)
    raise SystemExit(train.main())
