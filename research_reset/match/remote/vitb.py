"""Our current model on DINOv2-B instead of DINOv2-S (PREREG stage 13): is the encoder what limits shape?

    python -m research_reset.match.remote.vitb --run NAME --model detail12_moge5_blur_vitb \
        --encoder ../weights/dinov2_vitb14_pretrain.pth ...        # otherwise train.py's own arguments

Decoder, losses, blurred training photos and camera head are unchanged; the encoder and the two layers that read it are
wider, as in variants_scale.DetailViTB.  Trains on the photo lists of train_tilt.  This file lives in remote/ so that it
does not change the code fingerprint of the other runs.
"""
from __future__ import annotations

from torch import nn

from research_reset.match import candidates as c
from research_reset.match import variants, variants_moge, variants_scale
from research_reset.match.remote import train_tilt


class Detail12Moge5BlurViTB(variants_moge.Detail12Moge5Blur):
    name = 'detail12_moge5_blur_vitb'
    encoder_name = 'dinov2_vitb14'

    def __init__(self, checkpoint_blocks: bool = True):
        super().__init__()
        self.encoder = variants_scale._ViTBase(checkpoint_blocks)
        width = self.encoder.embed_dim
        self.project = c._conv(4 * width, 128, 1)
        self.scene = nn.Sequential(nn.LayerNorm(2 * width), c.MLP([2 * width, 128, 5]))
        nn.init.normal_(self.scene[-1][-1].weight, std=.001)
        nn.init.zeros_(self.scene[-1][-1].bias)

    def load_encoder(self, state_dict):
        self.encoder.load_state_dict(state_dict, strict=True)

    def param_groups(self):
        return c.DetailDepth.param_groups(self)          # the encoder is the ViT itself, not a wrapper around one


BUILDERS = {Detail12Moge5BlurViTB.name: Detail12Moge5BlurViTB}


def main(argc: int, *argv: str) -> int:
    variants.BUILD.update(BUILDERS)
    return train_tilt.main(argc, *argv)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
