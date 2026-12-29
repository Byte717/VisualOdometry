"""Variants of the 12-block design: the loss designs of variants_loss.py, and two for the camera guess.

The loss classes add nothing but a name: the loss comes from the variants_loss class, the constructor, the encoder
loading and the parameter groups from Detail12.  Soft blurs training photos; Detail12Metric predicts metres directly.

    python -m research_reset.match.variants_twelve --run NAME --model detail12_patches ...
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from research_reset.match import variants, variants_loss

SOFT_SHARE, SOFT_SIZE = 0.75, (0.35, 0.9)


def soften(images):
    """Most photos are shrunk and enlarged again, with a random filter, so that sharpness says nothing about the lens.

    The training data teaches otherwise: upright phone photos were cut to landscape and enlarged 1.33x (long lens), as
    is every training zoom above 1, so there a soft photo is a long lens."""
    h, w = images.shape[-2:]
    out = images.clone()
    for i in range(len(images)):
        if float(torch.rand(())) >= SOFT_SHARE:
            continue
        keep = float(torch.empty(()).uniform_(*SOFT_SIZE))
        down = ('area', 'bilinear', 'bicubic')[int(torch.randint(3, ()))]
        up = ('bilinear', 'bicubic')[int(torch.randint(2, ()))]
        corners = {} if down == 'area' else {'align_corners': False}
        small = F.interpolate(images[i:i + 1].float(), size=(round(h * keep), round(w * keep)), mode=down, **corners)
        out[i:i + 1] = F.interpolate(small, size=(h, w), mode=up, align_corners=False).clamp(0, 1)
    return out


class Soft:
    """Training photos blurred at random; prediction is unchanged."""

    def loss(self, batch, step):
        return super().loss(dict(batch, image=soften(batch['image'])), step)


class Detail12Patches(variants_loss.DetailPatches, variants.Detail12):
    name = 'detail12_patches'


class Detail12Split(variants_loss.DetailSplit, variants.Detail12):
    name = 'detail12_split'


class Detail12Blur(Soft, variants.Detail12):
    name = 'detail12_blur'


class Detail12Metric(variants.DetailMetric, variants.Detail12):
    """No focal length multiplied into the depth, so a wrong camera guess cannot resize the picture."""

    name = 'detail12_metric'


BUILDERS = {cls.name: cls for cls in (Detail12Patches, Detail12Split, Detail12Blur, Detail12Metric)}


if __name__ == '__main__':
    from research_reset.match import train

    variants.BUILD.update(BUILDERS)
    raise SystemExit(train.main())
