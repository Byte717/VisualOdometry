"""Indoor metric depth challengers. Supply the plain Facebook DINOv2-S/14
state dict to load_encoder before training. No checkpoint lookup or downloads.

Three smaller challengers to the two copies, each on the first eight blocks of ViT-S (about 16 M parameters, 45 % of the
MoGe-2 ViT-S).  Written by an outside job (GPT-6.3-astra, design notes in the campaign folder) and reviewed before use.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

import sys
from pathlib import Path

from research_reset.training import compat

compat.install()                                                    # pinned moge / utils3d on Python 3.9
from moge.model.modules.conv_stack import ConvStack  # noqa: E402
from moge.model.modules.dinov2.models.vision_transformer import DinoVisionTransformer  # noqa: E402
from moge.model.modules.mlp import MLP  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'third_party' / 'depth_pro_s'))
from depth_pro_s.network.decoder import MultiresConvDecoder  # noqa: E402

from research_reset.match.base import MetricModel  # noqa: E402

__all__ = ["DetailDepth", "RayRange", "TileDepth"]


def _resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def _grid(image, budget):
    h, w = image.shape[-2:]
    ratio = min(3., max(1 / 3, w / h))
    return round(math.sqrt(budget / ratio)), round(math.sqrt(budget * ratio))


def _uv(ref, size):
    """Pixel indices in units of input width, centred on the image."""
    h, w = size
    aspect = ref.shape[-2] / ref.shape[-1]
    u = (torch.arange(w, device=ref.device, dtype=torch.float32) + .5) / w - .5
    v = ((torch.arange(h, device=ref.device, dtype=torch.float32) + .5) / h - .5) * aspect
    return torch.stack((u.expand(h, w), v[:, None].expand(h, w)), 0).unsqueeze(0)


def _conv(cin, cout, k=3):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
        nn.GroupNorm(1, cout), nn.SiLU(),
    )


def _decoder(dims):
    net = MultiresConvDecoder(dims_encoder=dims, dim_decoder=64)
    # No skip enters the coarsest fusion. Remove its otherwise unused branch.
    net.fusions[-1].resnet1 = nn.Identity()
    return net


class _Prefix(DinoVisionTransformer):
    """Unchunked prefix, with an optional early exit for local crops."""

    def __init__(self):
        super().__init__(img_size=518, patch_size=14, embed_dim=384, num_heads=6,
                         depth=8, block_chunks=0, init_values=1.)
        self.mask_token.requires_grad_(False)  # retained for strict loading
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None],
                             persistent=False)
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None],
                             persistent=False)

    def interpolate_pos_encoding(self, x, h, w):
        # Preserve the class position and train through rectangular resampling.
        grid = self.pos_embed[:, 1:].transpose(1, 2).reshape(1, 384, 37, 37)
        grid = _resize(grid, (h // 14, w // 14)).flatten(2).transpose(1, 2)
        return torch.cat((self.pos_embed[:, :1], grid), 1).to(x.dtype)

    def forward(self, image, size, taps=(2, 4, 6, 8)):
        h, w = size
        rgb = _resize(image, (14 * h, 14 * w))
        x = self.prepare_tokens_with_masks((rgb - self.mean) / self.std)
        maps = []
        for i, block in enumerate(self.blocks, 1):
            x = block(x)
            if i in taps:
                tokens = self.norm(x)
                maps.append(tokens[:, 1:].transpose(1, 2).reshape(-1, 384, h, w))
            if i == taps[-1]:
                break
        pooled = torch.cat((tokens[:, 0], tokens[:, 1:].mean(1)), 1)
        return torch.cat(maps, 1), pooled


def _camera(image, focal, offset):
    """Convert Bx2 focal and principal offsets (both /W) to pixel K."""
    h, w = image.shape[-2:]
    fx, fy = (w * focal).unbind(1)
    dx, dy = (w * offset).unbind(1)
    z = torch.zeros_like(fx)
    return torch.stack((fx, z, dx + (w - 1) / 2,
                        z, fy, dy + (h - 1) / 2,
                        z, z, z + 1), 1).reshape(-1, 3, 3)


def _intrinsics(K):
    focal = torch.stack((K[:, 0, 0], K[:, 1, 1]), 1).float().clamp_min(1e-4)
    return focal, K[:, :2, 2].float()


def _rays(image, K):
    h, w = image.shape[-2:]
    focal, center = _intrinsics(K)
    mid = center.new_tensor([(w - 1) / 2, (h - 1) / 2])
    xy = w * _uv(image, (h, w)) - (center - mid)[:, :, None, None]
    return xy / focal[:, :, None, None]


def _masked(x, mask):
    """Per-image spatial averages, followed by a mean over nonempty images."""
    counts = mask.float().sum((-2, -1))
    totals = torch.where(mask, x, 0.).sum((-2, -1))
    return (totals / counts.clamp_min(1)).sum() / (counts > 0).float().sum().clamp_min(1)


def _robust(x):
    return (x.square() + 1e-4).sqrt() - .01


def _edges(error, mask):
    # Differences of log residuals = predicted minus true log-depth gradients.
    values = []
    for d in (1, 4, 16):
        if error.shape[-1] > d:
            values.append(_masked(_robust(error[:, :, d:] - error[:, :, :-d]),
                                  mask[:, :, d:] & mask[:, :, :-d]))
        if error.shape[-2] > d:
            values.append(_masked(_robust(error[:, d:] - error[:, :-d]),
                                  mask[:, d:] & mask[:, :-d]))
    return sum(values) / max(1, len(values)) if values else error.sum() * 0.


class _MetricMixin:
    """Shared interface; each subclass returns (log field, estimated K, rays or None)."""

    def __init__(self, globals_out):
        super().__init__()
        self.encoder = _Prefix()
        self.scene = nn.Sequential(nn.LayerNorm(768), MLP([768, 128, globals_out]))
        nn.init.normal_(self.scene[-1][-1].weight, std=.001)
        nn.init.zeros_(self.scene[-1][-1].bias)

    def load_encoder(self, state_dict: Dict[str, Tensor]) -> None:
        # Only blocks absent from the architecture may be discarded.
        omitted = tuple("blocks.%d." % i for i in range(8, 12))
        self.encoder.load_state_dict(
            {k: v for k, v in state_dict.items() if not k.startswith(omitted)}, strict=True)

    def param_groups(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        pretrained = list(self.encoder.parameters())
        ids = {id(p) for p in pretrained}
        return pretrained, [p for p in self.parameters() if id(p) not in ids]

    def _field(self, image, raw, pooled):
        # Give the scene head sole control of the spatial mean in log space.
        out = self.scene(pooled).float()
        shape = _resize(raw.float(), image.shape[-2:])[:, 0]
        shape = shape - shape.mean((-2, -1), keepdim=True)
        return shape + math.log(3.) + out[:, :1, None], out[:, 1:]

    def _canonical(self, image, raw, pooled):
        field, camera = self._field(image, raw, pooled)
        focal = .9 * camera[:, :2].clamp(-2., 2.).exp()
        offset = .4 * camera[:, 2:].tanh()
        return field, _camera(image, focal, offset), None

    def _log_z(self, image, field, K):
        # field = log(Z W / fx); Depth Pro's canonical inverse is exp(-field).
        return field + (K[:, 0, 0].float().clamp_min(1e-4) / image.shape[-1]).log()[:, None, None]

    @torch.no_grad()
    def predict(self, image: Tensor, K: Optional[Tensor] = None) -> Dict[str, Tensor]:
        field, estimate, _ = self(image)
        used = estimate if K is None else K
        depth = self._log_z(image, field, used).clamp(-9., 9.).exp()
        return {"depth": depth, "K": used}

    def loss(self, batch: Dict[str, Tensor], step: int) -> Tuple[Tensor, Dict[str, float]]:
        image, K = batch["image"], batch["K"]
        target = batch["depth"].float()
        valid = batch["valid"].bool() & torch.isfinite(target) & (target > 0)
        log_z = torch.where(valid, target, 1.).log()
        field, estimate, rays = self(image)
        error = self._log_z(image, field, estimate) - log_z
        known = self._log_z(image, field, K) - log_z
        metric = _masked(_robust(error), valid)
        calibrated = _masked(_robust(known), valid)
        sharp = valid & batch["sharp"].bool()[:, None, None]
        edge = _edges(error, sharp)
        f, c = _intrinsics(estimate)
        ft, ct = _intrinsics(K)
        camera = _robust((f / ft).log()).mean() + 2 * _robust((c - ct) / image.shape[-1]).mean()
        if rays is not None:
            camera = camera + _robust(rays - _rays(image, K)).mean()
        total = metric + .5 * calibrated + .4 * camera + .5 * edge
        stats = dict(loss=total, metric=metric, calibrated=calibrated, camera=camera, edge=edge)
        return total, {key: value.detach().item() for key, value in stats.items()}


class DetailDepth(_MetricMixin, MetricModel):
    """Single global pass; a subpixel RGB skip steers convex depth upsampling."""
    name = "detail_depth"

    def __init__(self):
        super().__init__(5)
        self.project = _conv(4 * 384, 128, 1)
        self.rgb = _conv(48, 48)
        self.mid = _conv(48, 48)
        self.decoder = _decoder([48, 48, 128])
        self.head = nn.Sequential(_conv(64, 32), nn.Conv2d(32, 1 + 9 * 16, 1))
        # Start near bilinear interpolation, with nonzero mass on all neighbours.
        prior = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for y in range(4):
                    for x in range(4):
                        a = max(0., 1 - abs((x - 1.5) / 4 - dx))
                        b = max(0., 1 - abs((y - 1.5) / 4 - dy))
                        prior.append(math.log(a * b + .005))
        with torch.no_grad():
            self.head[-1].bias[1:].copy_(torch.tensor(prior))
            self.head[-1].weight[1:].mul_(.1)

    def forward(self, image):
        h, w = _grid(image, 1200)
        maps, pooled = self.encoder(image, (h, w))
        rgb = F.pixel_unshuffle(_resize(image, (16 * h, 16 * w)), 4)
        fine = self.rgb(rgb - .5)
        mid = self.mid(F.avg_pool2d(fine, 2))
        features, _ = self.decoder([fine, mid, self.project(maps)])
        out = self.head(features)
        b, _, rows, cols = out.shape
        weights = out[:, 1:].reshape(b, 9, 16, rows, cols).softmax(1)
        z = F.pad(out[:, :1], (1, 1, 1, 1), mode="replicate")
        neighbours = torch.cat([z[:, :, y:y + rows, x:x + cols]
                                for y in range(3) for x in range(3)], 1)
        raw = F.pixel_shuffle((weights * neighbours[:, :, None]).sum(1), 4)
        return self._canonical(image, raw, pooled)


class RayRange(_MetricMixin, MetricModel):
    """Fit a pinhole camera to dense ray slopes and project radial range onto Z."""
    name = "ray_range"

    def __init__(self):
        super().__init__(1)
        self.project = _conv(4 * 384, 128, 1)
        self.neck = ConvStack(
            dim_in=[130, 2, 2, 14], dim_res_blocks=[128, 96, 64, 32],
            dim_out=[None, None, None, 12], resamplers=["bilinear"] * 3,
            res_block_hidden_norm="layer_norm", activation="silu")
        nn.init.normal_(self.neck.output_blocks[-1].weight, std=.005)
        nn.init.zeros_(self.neck.output_blocks[-1].bias)

    def forward(self, image):
        h, w = _grid(image, 1200)
        maps, pooled = self.encoder(image, (h, w))
        levels = [_uv(image, (h * s, w * s)).expand(image.shape[0], -1, -1, -1)
                  for s in (1, 2, 4, 8)]
        levels[0] = torch.cat((self.project(maps), levels[0]), 1)
        rgb = F.pixel_unshuffle(_resize(image, (16 * h, 16 * w)), 2)
        levels[-1] = torch.cat((levels[-1], rgb - .5), 1)
        raw = F.pixel_shuffle(self.neck(levels)[-1], 2)
        field, _ = self._field(image, raw[:, :1], pooled)
        uv = _uv(image, image.shape[-2:])
        rays = uv / .9 + _resize(raw[:, 1:].float(), image.shape[-2:])
        # r = a * uv + b, a = W/f, b = -(c-mid)/f. Weak prior for flat fits.
        var = uv.square().mean((-2, -1))
        cov = (uv * rays).mean((-2, -1))
        slope = ((cov + 1e-5 / .9) / (var + 1e-5)).clamp(.2, 6.)
        offset = (-rays.mean((-2, -1)) / slope).clamp(-.4, .4)
        return field, _camera(image, slope.reciprocal(), offset), rays

    def _log_z(self, image, field, K):
        return field - .5 * _rays(image, K).square().sum(1).log1p()


def _blend(left, right, dim):
    """Linear cross-fade in the four shared token rows or columns."""
    t = torch.arange(1, 5, device=left.device, dtype=left.dtype) / 5
    t = t.view(1, 1, 4, 1) if dim == 2 else t.view(1, 1, 1, 4)
    n = left.shape[dim] - 4
    overlap = left.narrow(dim, n, 4) * (1 - t) + right.narrow(dim, 0, 4) * t
    return torch.cat((left.narrow(dim, 0, n), overlap, right.narrow(dim, 4, n)), dim)


class TileDepth(_MetricMixin, MetricModel):
    """Shared global/local transformer with short local passes and DPT fusion."""
    name = "tile_depth"

    def __init__(self):
        super().__init__(5)
        self.global_proj = _conv(2 * 384, 128, 1)
        self.local_proj = _conv(2 * 384, 96, 1)
        self.rgb = _conv(48, 48)
        self.mid = _conv(48, 64)
        self.decoder = _decoder([48, 64, 96, 128])
        self.head = nn.Sequential(_conv(64, 32), nn.Conv2d(32, 16, 1))
        # Same initial response at every subpixel phase.
        with torch.no_grad():
            for p in self.head[-1].parameters():
                p[1:].copy_(p[:1].clone().expand_as(p[1:]))

    def forward(self, image):
        h, w = _grid(image, 432)
        global_map, pooled = self.encoder(image, (h, w), (6, 8))
        big = _resize(image, (28 * h, 28 * w))
        th, tw = 14 * (h + 2), 14 * (w + 2)
        crops = torch.cat([big[..., y:y + th, x:x + tw]
                           for y in (0, 14 * (h - 2)) for x in (0, 14 * (w - 2))], 0)
        local, _ = self.encoder(crops, (h + 2, w + 2), (2, 4))
        tl, tr, bl, br = self.local_proj(local).chunk(4, 0)
        detail = _blend(_blend(tl, tr, 3), _blend(bl, br, 3), 2)
        rgb = F.pixel_unshuffle(_resize(image, (32 * h, 32 * w)), 4)
        fine = self.rgb(rgb - .5)
        mid = self.mid(F.avg_pool2d(fine, 2))
        features, _ = self.decoder([fine, mid, detail, self.global_proj(global_map)])
        return self._canonical(image, F.pixel_shuffle(self.head(features), 4), pooled)
