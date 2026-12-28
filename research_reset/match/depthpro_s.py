"""The level-field copy of Depth Pro: Apple's classes (research_reset/third_party/depth_pro_s) with DINOv2-S, 35 views of
128 px, 512-px input.  depthpro_s keeps all three ViTs, depthpro_s_nofov drops the field-of-view ViT, depthpro_s_one shares one
ViT for everything.  Training losses are a reconstruction (Apple publishes none): see loss().  Drafted by an outside job
(GPT-6.2-astra-pro) and reviewed."""
from __future__ import annotations

from math import isqrt
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'third_party' / 'depth_pro_s'))
from depth_pro_s.depth_pro import DepthPro  # noqa: E402
from depth_pro_s.network.decoder import MultiresConvDecoder  # noqa: E402
from depth_pro_s.network.encoder import DepthProEncoder  # noqa: E402
from depth_pro_s.network.vit import resample_abs_pos_embed  # noqa: E402
from depth_pro_s.network.vit_factory import VIT_CONFIG_DICT, create_vit  # noqa: E402

from research_reset.match.base import MetricModel  # noqa: E402


PRESET = "dinov2s16_128"


def _resize(x: Tensor, size: Tuple[int, int]) -> Tensor:
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def _masked_mae(error: Tensor, valid: Tensor) -> Tensor:
    """Pixel mean per image, then mean over images with supervision."""
    count = valid.flatten(1).sum(1, dtype=error.dtype)
    absolute = torch.where(valid, error.abs(), 0.0)
    per_image = absolute.flatten(1).sum(1) / count.clamp_min(1)
    return per_image.sum() / (count > 0).sum().clamp_min(1)


def _trim_worst(error: Tensor, valid: Tensor, sharp: Tensor, keep: float = 0.8) -> Tensor:
    """For images without sharp labels, keep only the `keep` fraction of labelled pixels with the smallest error."""
    size = error.detach().abs().flatten(1)
    mask = valid.flatten(1)
    ordered = torch.where(mask, size, float('inf')).sort(dim=1).values
    index = (mask.sum(1).float() * keep).long().clamp_min(1) - 1
    limit = ordered.gather(1, index[:, None])
    kept = mask & ((size <= limit) | sharp.reshape(-1, 1))
    return kept.reshape(valid.shape)


def _surface_normals(inverse: Tensor, camera: Tensor, stride: int) -> Tensor:
    """Perspective normals from an inverse-depth grid; invariant to its global scale."""
    h, w = inverse.shape[-2:]
    # Native pixel coordinates of the pooled cell centers, excluding the boundary.
    u = (torch.arange(1, w - 1, device=inverse.device, dtype=inverse.dtype) + 0.5) * stride - 0.5
    v = (torch.arange(1, h - 1, device=inverse.device, dtype=inverse.dtype) + 0.5) * stride - 0.5
    dx = (inverse[..., 1:-1, 2:] - inverse[..., 1:-1, :-2]) / (2 * stride)
    dy = (inverse[..., 2:, 1:-1] - inverse[..., :-2, 1:-1]) / (2 * stride)
    # Cross product of tangents to the backprojected surface, up to a positive scalar.
    k = camera[:, :, :, None, None]
    nx = k[:, 0:1, 0] * dx
    ny = k[:, 1:2, 1] * dy
    nz = (inverse[..., 1:-1, 1:-1].clamp_min(1e-4)
          - (u - k[:, 0:1, 2]) * dx - (v[:, None] - k[:, 1:2, 2]) * dy)
    return F.normalize(torch.cat((nx, ny, nz), dim=1), dim=1)


def _sharp_losses(predicted: Tensor, target: Tensor, valid: Tensor, camera: Tensor):
    """Match first derivatives, Laplacians and surface orientation on dense, sharp labels."""
    height, width = predicted.shape[-2:]
    gradients, laplacians, normals = [], [], []
    if not valid.any() or min(height, width) < 3:
        zero = predicted.sum() * 0
        return zero, zero, zero
    for stride in (1, 2, 4, 8):
        if min(height, width) // stride < 3:
            break
        if stride == 1:
            p, t, m = predicted, target, valid
        else:
            p, t = F.avg_pool2d(predicted, stride), F.avg_pool2d(target, stride)
            m = F.avg_pool2d(valid.float(), stride) == 1

        e = p - t
        dx = _masked_mae(e[..., 1:] - e[..., :-1], m[..., 1:] & m[..., :-1])
        dy = _masked_mae(e[..., 1:, :] - e[..., :-1, :], m[..., 1:, :] & m[..., :-1, :])
        gradients.append((dx + dy) * 0.5)

        lap = (e[..., 1:-1, :-2] + e[..., 1:-1, 2:]
               + e[..., :-2, 1:-1] + e[..., 2:, 1:-1] - 4 * e[..., 1:-1, 1:-1])
        interior = (m[..., 1:-1, 1:-1] & m[..., 1:-1, :-2] & m[..., 1:-1, 2:]
                    & m[..., :-2, 1:-1] & m[..., 2:, 1:-1])
        laplacians.append(_masked_mae(lap, interior))
        delta = _surface_normals(p, camera, stride) - _surface_normals(t, camera, stride)
        # Half the squared distance of unit normals equals one minus their cosine.
        normals.append(_masked_mae(0.5 * delta.square().sum(1, keepdim=True), interior))

    return torch.stack(gradients).mean(), torch.stack(laplacians).mean(), torch.stack(normals).mean()


class DepthProS(MetricModel):
    """Square 512px Depth Pro. Inputs and returned intrinsics use native image pixels."""

    def __init__(self, variant: str = "depthpro_s", decoder_features: int = 64):
        super().__init__()
        if variant not in ("depthpro_s", "depthpro_s_nofov", "depthpro_s_one"):
            raise ValueError(f"Unknown Depth Pro variant: {variant}")
        if decoder_features < 8 or decoder_features % 8:
            raise ValueError("FOV channel width must be a positive multiple of 8.")
        self.name = variant
        config = VIT_CONFIG_DICT[PRESET]

        def backbone():
            vit = create_vit(PRESET, use_pretrained=False)
            vit.reset_classifier(0)
            return vit

        patch = backbone()
        image = patch if variant == "depthpro_s_one" else backbone()
        fov = backbone() if variant == "depthpro_s" else None
        encoder = DepthProEncoder(
            config.encoder_feature_dims, patch, image,
            config.encoder_feature_layer_ids, decoder_features,
        )
        decoder = MultiresConvDecoder([decoder_features] + encoder.dims_encoder, decoder_features)
        self.net = DepthPro(
            encoder, decoder, last_dims=(min(32, decoder_features // 2), 1),
            fov_encoder=fov, fov_from_image_encoder=fov is None,
        )
        # Train from scratch above DINO: start inside the depth ReLU and
        # near a plausible angle. Both final convolutions remain trainable.
        nn.init.constant_(self.net.head[4].bias, 0.5)
        nn.init.constant_(self.net.fov.head[-1].bias, 60.0)

    def _backbones(self) -> List[nn.Module]:
        encoder = self.net.encoder
        modules = [encoder.patch_encoder]
        if encoder.image_encoder is not encoder.patch_encoder:
            modules.append(encoder.image_encoder)
        if hasattr(self.net.fov, "encoder"):
            modules.append(self.net.fov.encoder[0])
        return modules

    def param_groups(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        pretrained = [p for vit in self._backbones() for p in vit.parameters()]
        ids = {id(p) for p in pretrained}
        return pretrained, [p for p in self.parameters() if id(p) not in ids]

    @torch.no_grad()
    def load_encoder(self, state_dict: Dict[str, Tensor]) -> None:
        """Load the unwrapped, non-register facebookresearch DINOv2-S/14 backbone."""
        backbones = self._backbones()
        target = backbones[0].state_dict()
        # timm uses the same unchunked block/LayerScale/MLP keys. Only the
        # upstream pretraining mask token is absent in its unmasked encoder.
        weights = dict(state_dict)
        weights.pop("mask_token", None)
        missing, extra = target.keys() - weights.keys(), weights.keys() - target.keys()
        if missing or extra:
            raise ValueError(f"DINOv2-S key mismatch: missing={sorted(missing)}, extra={sorted(extra)}")

        key = "patch_embed.proj.weight"
        kernel = weights[key]
        if kernel.ndim != 4 or kernel.shape[:2] != target[key].shape[:2]:
            raise ValueError(f"Incompatible patch projection: {tuple(kernel.shape)}")
        if kernel.shape[-2:] != target[key].shape[-2:]:
            # Match Apple's resize_patch_embed, including its kernel-area correction.
            old_h, old_w = kernel.shape[-2:]
            new_h, new_w = target[key].shape[-2:]
            kernel = F.interpolate(kernel.cpu().float(), size=(new_h, new_w),
                                   mode="bicubic", align_corners=False)
            weights[key] = kernel * ((old_h * old_w) / (new_h * new_w))

        pos = weights["pos_embed"]
        if pos.ndim != 3 or pos.shape[0] != 1 or pos.shape[2] != target["pos_embed"].shape[2]:
            raise ValueError(f"Incompatible position embedding: {tuple(pos.shape)}")
        side = isqrt(max(0, pos.shape[1] - 1))
        if side == 0 or side * side + 1 != pos.shape[1]:
            raise ValueError("Expected one CLS position followed by a square patch grid.")
        weights["pos_embed"] = resample_abs_pos_embed(
            pos.cpu().float(), backbones[0].patch_embed.grid_size, num_prefix_tokens=1,
        )

        # Validate before mutating any branch, then copy into every distinct ViT.
        for key, value in weights.items():
            if value.shape != target[key].shape:
                raise ValueError(f"{key}: expected {tuple(target[key].shape)}, got {tuple(value.shape)}")
        for vit in backbones:
            vit.load_state_dict(weights, strict=True)

    def forward(self, image: Tensor) -> Tuple[Tensor, Tensor]:
        """Return network-resolution canonical 1/z [B,1,S,S] and horizontal FOV [B] in degrees."""
        side = self.net.img_size
        x = _resize(image, (side, side)) * 2 - 1
        canonical, angle = self.net(x)
        return canonical, angle.reshape(image.shape[0])

    def loss(self, batch: Dict[str, Tensor], step: int) -> Tuple[Tensor, Dict[str, float]]:
        image = batch["image"]
        canonical, angle = self(image)
        height, width = image.shape[-2:]
        predicted = _resize(canonical.float(), (height, width))
        depth = batch["depth"].float().unsqueeze(1)
        valid = batch["valid"].bool().unsqueeze(1) & torch.isfinite(depth) & (depth > 0)
        camera = batch["K"].float()
        fx = camera[:, 0, 0]
        target = (fx / width)[:, None, None, None] / torch.where(valid, depth, 1.0)
        error = predicted - target
        sharp = batch["sharp"].bool().reshape(-1, 1, 1, 1)
        metric = _masked_mae(error, _trim_worst(error, valid, sharp))
        gradient, laplacian, normal = _sharp_losses(predicted, target, valid & sharp, camera)

        true_angle = torch.rad2deg(2 * torch.atan(0.5 * width / fx))
        fov = ((angle.float() - true_angle) / 90.0).square().mean()
        total = metric + gradient + 0.5 * laplacian + 0.1 * normal + fov
        names = ("loss", "canonical_mae", "gradient", "laplacian", "normal", "fov")
        values = torch.stack((total, metric, gradient, laplacian, normal, fov)).detach().cpu().tolist()
        return total, dict(zip(names, values))

    @torch.no_grad()
    def predict(self, image: Tensor, K: Optional[Tensor] = None) -> Dict[str, Tensor]:
        canonical, angle = self(image)
        batch, _, height, width = image.shape
        if K is None:
            half_angle = torch.deg2rad(angle.float().clamp(1.0, 179.0)) * 0.5
            fx = (0.5 * width) / torch.tan(half_angle)
            K = fx.new_zeros((batch, 3, 3))
            K[:, 0, 0] = K[:, 1, 1] = fx
            K[:, 0, 2] = (width - 1) / 2
            K[:, 1, 2] = (height - 1) / 2
            K[:, 2, 2] = 1
        else:
            fx = K[:, 0, 0].float()
        inverse = canonical.float() * (width / fx)[:, None, None, None]
        inverse = _resize(inverse, (height, width))
        return {"depth": inverse[:, 0].clamp(1e-4, 1e4).reciprocal(), "K": K}


def depthpro_s() -> DepthProS:
    return DepthProS()


def depthpro_s_nofov() -> DepthProS:
    return DepthProS("depthpro_s_nofov")


def depthpro_s_one() -> DepthProS:
    return DepthProS("depthpro_s_one")
