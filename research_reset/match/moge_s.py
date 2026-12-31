"""MoGe-2 with the settings of the released ViT-S model, trained from DINOv2-S only: the level-field copy.

Architecture: the pinned `MoGeModel` with the model_config of microsoft/moge-2-vits-normal (35,103,656 parameters).  Losses:
the pinned `moge.train.losses`, called as train_moge12.py calls them.  Frames with sharp dense labels (synthetic) use the
upstream "A" term set, LiDAR frames the "C" set (global + level-4 patches + scale + mask).  Trained at 1200 tokens
(upstream starts there).  No upstream data mixing, camera warps or EMA: the shared trainer decides data and schedule.
First drafted by an outside job (GPT-6.3-astra) against a partial source tree; rewritten here onto the full pinned source.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch

from research_reset.training import compat

compat.install()                                                    # pinned moge / utils3d on Python 3.9
import utils3d  # noqa: E402
from moge.model.v2 import MoGeModel  # noqa: E402
from moge.train import losses  # noqa: E402
from moge.utils.geometry_torch import recover_focal_shift  # noqa: E402

from research_reset.match import fast_align  # noqa: E402
from research_reset.match.base import MetricModel  # noqa: E402

# The exact solvers are unusable on this GPU: see fast_align.py (their objective is matched within 1 % on test problems).
losses.align_points_scale_z_shift = fast_align.align_points_scale_z_shift
losses.align_points_scale_xyz_shift = fast_align.align_points_scale_xyz_shift
# MPS segfaults in multinomial over tens of thousands of categories (the patch-anchor draw): that one draw runs on the CPU.
_multinomial = torch.multinomial


def _multinomial_off_mps(p, num_samples, replacement=False, **kw):
    if p.device.type == 'mps':
        return _multinomial(p.cpu(), num_samples, replacement, **kw).to(p.device)
    return _multinomial(p, num_samples, replacement, **kw)


torch.multinomial = _multinomial_off_mps
STRIDE = 2      # losses on every second pixel (240 x 320: the decoder's finest level), a quarter of upstream's cost

_STACK = dict(dim_res_blocks=[384, 256, 128, 64, 32], num_res_blocks=[0, 1, 1, 1, 0], res_block_in_norm='none',
              res_block_hidden_norm='none', resamplers=['conv_transpose'] * 3 + ['bilinear'])


def config():
    head = lambda c: dict(dim_in=[384, 256, 128, 64, 32], dim_out=[None, None, None, None, c], **_STACK)
    return dict(encoder=dict(backbone='dinov2_vits14', intermediate_layers=[5, 11], dim_out=384),
                neck=dict(dim_in=[386, 2, 2, 2, 2], dim_out=None, **_STACK), points_head=head(3), normal_head=head(3),
                mask_head=head(1), scale_head=dict(dims=[384, 384, 384, 1]), remap_output='exp', num_tokens_range=[1200, 3600])


# (name, weight, parameters) exactly as research_reset/configs/upstream_moge2_train_v2.json
PATCHES = {'patch_4': dict(level=4, align_resolution=24, num_patches=16),
           'patch_16': dict(level=16, align_resolution=12, num_patches=256),
           'patch_64': dict(level=64, align_resolution=6, num_patches=4096)}
LEVELS = {'A': ('patch_4', 'patch_16', 'patch_64'), 'C': ('patch_4',)}


class MoGeS(MetricModel):
    name = 'moge_s'

    def __init__(self, num_tokens: int = 1200, checkpointing: bool = False):
        super().__init__()
        self.num_tokens = num_tokens
        self.model = MoGeModel(**config())
        self.model.encoder.onnx_compatible_mode = True              # plain bilinear resize of the photo (MPS)
        self.model.encoder.backbone.onnx_compatible_mode = False    # DINOv2's own position-grid interpolation
        self.model.points_head.fp32_output_projection = False       # everything is float32 here
        self.model.normal_head.fp32_output_projection = False
        if checkpointing:
            self.model.enable_gradient_checkpointing()

    def load_encoder(self, state_dict):
        self.model.encoder.backbone.load_state_dict(state_dict, strict=True)

    def param_groups(self):
        encoder = list(self.model.encoder.backbone.parameters())
        ids = {id(p) for p in encoder}
        return encoder, [p for p in self.parameters() if id(p) not in ids]

    def forward(self, image):
        return self.model(image, num_tokens=self.num_tokens)

    def loss(self, batch, step):
        output = self(batch['image'])
        h, w = batch['depth'].shape[-2:]
        K = batch['K']
        depth, valid = batch['depth'][:, STRIDE // 2::STRIDE, STRIDE // 2::STRIDE], batch['valid'][:, STRIDE // 2::STRIDE, STRIDE // 2::STRIDE]
        output = {k: v if k == 'metric_scale' else v[:, STRIDE // 2::STRIDE, STRIDE // 2::STRIDE] for k, v in output.items()}
        norm = K.new_tensor([1 / w, 1 / h, 1.0])[:, None]
        K_n = K * norm                                              # intrinsics in image widths / heights, as upstream
        gt_depth = torch.where(valid, depth, float('nan'))
        raw = utils3d.pt.depth_map_to_point_map(gt_depth, intrinsics=K_n)
        mask = torch.isfinite(raw).all(dim=-1)
        points = torch.where(mask[..., None], raw, 1)
        focal = 1 / (1 / K_n[..., 0, 0] ** 2 + 1 / K_n[..., 1, 1] ** 2) ** 0.5
        sharp = batch['sharp'].tolist()
        usable = (mask.flatten(1).sum(1) >= 32).tolist()

        total, seen, logs = output['points'].sum() * 0, 0, {}
        for i in range(len(depth)):
            if not usable[i]:
                continue
            kind = 'A' if sharp[i] else 'C'
            terms, weights = {}, {}
            terms['global'], _, scale, _ = losses.affine_invariant_global_loss(output['points'][i], points[i], mask[i], align_resolution=48)
            scale = scale.detach()
            weights['global'] = 1.0
            for name in LEVELS[kind]:
                terms[name], _ = losses.affine_invariant_local_loss(output['points'][i], points[i], mask[i], focal[i], scale, **PATCHES[name])
                weights[name] = 1.0
            terms['mask'], _ = losses.mask_bce_loss(output['mask'][i], mask[i], torch.zeros_like(mask[i]))     # no labelled sky indoors
            weights['mask'] = 0.1
            terms['metric_scale'], _ = losses.metric_scale_loss(output['metric_scale'][i], scale)
            weights['metric_scale'] = 0.1
            if kind == 'A':
                terms['edge'], _ = losses.edge_loss(output['points'][i], points[i], mask[i])
                weights['edge'] = 1.0
                # the upstream dataloader's own (CPU, numpy) normal targets
                normal, normal_mask = utils3d.np.depth_map_to_normal_map(depth[i].cpu().numpy(), intrinsics=K_n[i].cpu().numpy(),
                                                                         mask=mask[i].cpu().numpy(), edge_threshold=88)
                normal = torch.from_numpy(np.where(normal_mask[..., None], normal, np.nan).astype(np.float32)).to(depth.device)
                terms['normal'], _ = losses.normal_map_loss(output['normal'][i], normal)
                weights['normal'] = 0.1
            one = sum(weights[k] * terms[k] for k in terms)
            total = total + one
            seen += 1
            for k, v in terms.items():
                logs[k] = logs.get(k, 0) + v.detach()
        total = total / max(seen, 1)
        logs = {k: float(v) / max(seen, 1) for k, v in logs.items()}
        logs['loss'] = float(total.detach())
        return total, logs

    @torch.no_grad()
    def predict(self, image, K: Optional[torch.Tensor] = None):
        out = self(image)
        points = out['points']
        h, w = points.shape[1:3]
        half_diagonal = math.hypot(w, h) / 2
        mask = out['mask'] > 0.5
        if K is None:
            focal, shift = recover_focal_shift(points, mask)        # focal in half-diagonals, centred camera assumed
            K = torch.eye(3, device=image.device).repeat(len(image), 1, 1)
            K[:, 0, 0] = K[:, 1, 1] = focal * half_diagonal
            K[:, 0, 2], K[:, 1, 2] = w / 2, h / 2
        else:
            _, shift = recover_focal_shift(points, mask, focal=K[:, 0, 0] / half_diagonal)
        depth = (points[..., 2] + shift[:, None, None]).clamp_min(1e-6) * out['metric_scale'][:, None, None]
        return {'depth': depth, 'K': K}
