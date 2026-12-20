"""MoGe-compatible forwards and feature cache boundary. Run through training.trainer.build_model."""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from research_reset.models import moge_adapter as ma
from research_reset.training import compat
from .branches import DA3Features, DepthProFeatures, load_encoder, tiled
from .decoders import OrderedDecoder, SplitFusion

compat.install()
from moge.model.v2 import MoGeModel


class Architecture(MoGeModel):
    """Reuse the complete pretrained module tree, parameter names, and RGB-only infer()."""

    def __init__(self, base, mode, source='vitl', width=96, tune_blocks=0,
                 tune_heads=False, **options):
        nn.Module.__init__(self)
        for name, module in base.named_children():
            self.add_module(name, module)
        self.remap_output = base.remap_output
        self.num_tokens_range = base.num_tokens_range
        self.requires_grad_(tune_heads)
        self.encoder.requires_grad_(False)
        if not 0 <= tune_blocks <= len(self.encoder.backbone.blocks):
            raise ValueError('Bad number of unfrozen blocks')
        if tune_blocks:
            self.encoder.output_projections.requires_grad_(True)
            self.encoder.backbone.norm.requires_grad_(True)
            for block in self.encoder.backbone.blocks[-tune_blocks:]:
                block.requires_grad_(True)
        self.checkpoint_decoder = False
        dim = self.encoder.output_projections[0].out_channels
        self.source = None if mode == 'ordered' else source
        self.dense_encoder = None
        if mode == 'ordered':
            self.adapter = OrderedDecoder(dim, width, **options)
        else:
            # Initialize before loading optional towers: their constructors consume different
            # amounts of RNG even though every pretrained parameter is replaced from disk.
            self.adapter = SplitFusion(dim, 1024, width, mode, **options)
            if source in ('vitl', 'vitb'):
                self.dense_encoder = load_encoder(source)
            elif source == 'da3':
                self.dense_encoder = DA3Features()
            elif source == 'pro':
                self.dense_encoder = DepthProFeatures()
            elif source not in ('interpolate', 'shared'):
                raise ValueError(source)
        self.train(base.training)

    def train(self, mode=True):
        super().train(mode)
        if not any(p.requires_grad for p in self.encoder.parameters()):
            self.encoder.eval()
        if self.dense_encoder is not None:
            self.dense_encoder.eval()
        return self

    def enable_gradient_checkpointing(self):
        if not self.checkpoint_decoder:
            super().enable_gradient_checkpointing()
            self.checkpoint_decoder = True

    def enable_mixed_precision(self, dtype=torch.bfloat16):
        super().enable_mixed_precision(dtype)
        if self.dense_encoder is not None:
            from moge.model.utils import wrap_module_with_autocast
            self._autocast_handles.append(wrap_module_with_autocast(
                self.dense_encoder, device_type='cuda', dtype=dtype))

    def encode(self, image, num_tokens):
        enc = ma.encode(self, image, num_tokens)
        h, w = enc['base_h'], enc['base_w']
        dense = self.dense_features(image, enc['features'], h, w)
        return {**enc, 'dense': dense, 'source': self.source}

    def dense_features(self, image, features, h, w):
        dense = None
        if self.source == 'interpolate':
            # Give the detail and attention weights nonconstant subcells without new image evidence.
            dense = nn.functional.interpolate(features, scale_factor=2., mode='bilinear', align_corners=False)
        elif self.source == 'pro':
            dense = self.dense_encoder(image, h, w)
        elif self.source is not None:
            branch = self.encoder if self.source == 'shared' else self.dense_encoder
            dense = tiled(branch, image, h, w)
        if self.source in ('interpolate', 'shared', 'vitb') and dense.shape[1] < 1024:
            # Matched controls reuse channels cyclically (no extra learned projection).
            dense = torch.cat((dense, dense[:, :1024-dense.shape[1]]), 1)
        return dense

    @torch.no_grad()
    def cache(self, image, num_tokens):
        if any(p.requires_grad for p in self.encoder.parameters()):
            raise ValueError('Caching would bypass trainable encoder parameters')
        return self.encode(image, num_tokens)

    def forward_features(self, enc):
        if enc['source'] != self.source:
            raise ValueError('Feature source mismatch')
        inputs = (enc['features'].float(), enc['cls'].float(),
                  enc['dense'].float() if enc['dense'] is not None else None)
        if self.training and self.checkpoint_decoder:
            feat, cls, fine, extra = checkpoint(self.adapter, *inputs, use_reentrant=False)
        else:
            feat, cls, fine, extra = self.adapter(*inputs)
        out = ma.decode(self, enc, features=feat, cls=cls, inject=[None, fine, None, None, None])
        out['metric_scale'] = out.pop('log_scale').exp()
        return {**out, **extra}

    def forward(self, image, num_tokens):
        return self.forward_features(self.encode(image, num_tokens))
