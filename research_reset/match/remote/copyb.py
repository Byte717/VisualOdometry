"""MoGe-2 with the settings of the released ViT-B model, trained from DINOv2-B only: the copy one size up (PREREG stage 15).

Settings as recorded from the release in research_reset/experiments/E001_foundation_diagnostics/model_moge2_vitb.json
(104,743,592 parameters).  Losses, loss grid, blurred training photos, data, steps and learning rates are those of the
ViT-S copy, so it stands to our ViT-B model as that one stands to our ViT-S model.  This file lives in remote/ so that it
does not change the code fingerprint of the other runs.

    python -m research_reset.match.remote.copyb --run NAME --model moge_b_blur \
        --encoder ../weights/dinov2_vitb14_pretrain.pth ...                      # otherwise train.py's own arguments
    python -m research_reset.match.remote.copyb --run NAME --source TRAINED_RUN  # its fitted read-out, as reference_fit
"""
from __future__ import annotations

from research_reset.match import moge_s, variants, variants_loss, variants_twelve
from research_reset.match.base import MetricModel
from research_reset.match.remote import rescore_fit, train_tilt

_STACK = dict(dim_res_blocks=[768, 256, 128, 64, 32], num_res_blocks=[0, 1, 1, 1, 0], res_block_in_norm='none',
              res_block_hidden_norm='none', resamplers=['conv_transpose'] * 3 + ['bilinear'])


def config():
    head = lambda c: dict(dim_in=[768, 256, 128, 64, 32], dim_out=[None, None, None, None, c], **_STACK)
    return dict(encoder=dict(backbone='dinov2_vitb14', intermediate_layers=[5, 11], dim_out=768),
                neck=dict(dim_in=[770, 2, 2, 2, 2], dim_out=None, **_STACK), points_head=head(3), normal_head=head(3),
                mask_head=head(1), scale_head=dict(dims=[768, 768, 768, 1]), remap_output='exp', num_tokens_range=[1200, 3600])


class MoGeB(moge_s.MoGeS):
    name = 'moge_b'

    def __init__(self, num_tokens: int = 1200, checkpointing: bool = False):
        MetricModel.__init__(self)                                  # not MoGeS's, which builds the ViT-S
        self.num_tokens = num_tokens
        self.model = moge_s.MoGeModel(**config())
        self.model.encoder.onnx_compatible_mode = True              # as the ViT-S copy
        self.model.encoder.backbone.onnx_compatible_mode = False
        self.model.points_head.fp32_output_projection = False
        self.model.normal_head.fp32_output_projection = False
        # Off by default: alone on the card it peaks at 7.3 GB of 16 and recomputing would only slow it (same result).
        if checkpointing:
            self.model.enable_gradient_checkpointing()


class MoGeBBlur(variants_twelve.Soft, MoGeB):
    name = 'moge_b_blur'


class ReferenceFitB(MoGeB):
    """The ViT-B copy's weights read through reference_fit's camera fit."""
    name = 'reference_fit_b'
    _readout = variants_loss.ReferenceFit.__dict__['_readout']
    predict = variants_loss.ReferenceFit.predict


BUILDERS = {MoGeBBlur.name: MoGeBBlur}


def main(argc: int, *argv: str) -> int:
    variants.BUILD.update(BUILDERS)
    if '--source' in argv:
        variants_loss.ReferenceFit = ReferenceFitB                  # this process only: rescore_fit builds its model so
        return rescore_fit.main(argc, *argv)
    return train_tilt.main(argc, *argv)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
