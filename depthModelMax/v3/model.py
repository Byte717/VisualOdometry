"""SGTT: Scale-Geometry Token Transformer (V3) -- the three experimental architectures in one module.

    RGB -> DinoPyramid (DINOv2-L, multiscale fusion, stride-14 context transformer) -> p14, p7, p3, f2, cls
    head u(x) at stride 2 (2 conv layers on f2)

    Every zero-mean constraint (r, s, the refinement residual) averages over the UNPADDED image only: the mask
    comes from ``prepare`` (padding geometry), never from ground truth, so it is the same at training and
    inference. Training crops are never padded, so there the mask is the whole crop.

    DirectDepth     log z_half = log(init_depth) + u(x)
    ScaleDepth      r(x) = u(x) - mean_x u          (image-only statistic over the unpadded image)
                    log z_half = r(x) + g + s(x)    (ScaleTransformer: g, s, f_hat)
    GeometryFormer  log z_half = (1 - w) [r + g + s] + w log z_surface    (SurfaceTransformer)

    log z = Refiner(convex x2 upsampling of log z_half, edge-aware bounded residual)       (all three)
    depth = exp(log z) in meters (optical-axis Z)

``forward`` takes the network input (ImageNet-normalised, H and W multiples of 14) and intrinsics in ITS
pixels; ``predict`` takes RGB in [0, 1] at any size, resizes to the training pixel scale (intrinsics follow
exactly; depth is a physical quantity and is not changed by resizing), pads to a multiple of 14 and maps the
result back. Without intrinsics the camera-aware models use their unknown-camera token and image-only focal
estimate (reported in the output as ``camera_known`` = False); nothing is invented from labels.
All outputs are computed without ground truth.
"""

from __future__ import annotations

import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import DinoPyramid
from .config import ModelConfig
from .geometry import scale_camera
from .layers import F32Conv2d, conv_block, masked_mean, resize_mask
from .refine import Refiner, UncertaintyHead
from .scale import ScaleTransformer, upsample_local
from .surface import SurfaceTransformer

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
OUT_LOG_MIN, OUT_LOG_MAX = math.log(0.01), math.log(1000.0)
INFER_FORMAT = 'depthmax_v3_infer'
FULL_FORMAT = 'depthmax_v3_full'

COMPONENTS = (('backbone', 'pyramid.vit.'), ('pyramid', 'pyramid.'), ('depth_head', 'depth_head.'),
              ('scale', 'scale.'), ('surface', 'surface.'), ('refiner', 'refiner.'), ('uncertainty', 'uncertainty.'))


def normalize(rgb01: torch.Tensor) -> torch.Tensor:
    mean = rgb01.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = rgb01.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (rgb01 - mean) / std


def canonical_size(h: int, w: int, short_side: int) -> tuple[int, int]:
    s = short_side / min(h, w)
    return max(1, round(h * s)), max(1, round(w * s))


class SGTT(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = cfg = config or ModelConfig()
        self.pyramid = DinoPyramid(cfg)
        self.patch = self.pyramid.patch
        self.depth_head = nn.Sequential(conv_block(cfg.fine_ch, 64), F32Conv2d(64, 1, 3, padding=1))
        nn.init.zeros_(self.depth_head[-1].weight)
        nn.init.zeros_(self.depth_head[-1].bias)
        self.scale = ScaleTransformer(cfg, self.pyramid.embed) if cfg.scale_branch else None
        self.surface = SurfaceTransformer(cfg) if cfg.surface_branch else None
        self.refiner = Refiner(cfg, centre=cfg.scale_branch)
        self.uncertainty = UncertaintyHead(cfg) if cfg.uncertainty else None
        self.log_init = math.log(cfg.init_depth)

    # ------------------------------------------------------------------
    @property
    def uses_camera(self) -> bool:
        return self.config.scale_branch

    def backbone_parameters(self):
        return list(self.pyramid.vit.parameters())

    def forward(self, x: torch.Tensor, camera: torch.Tensor | None = None, known: torch.Tensor | None = None,
                image_mask: torch.Tensor | None = None, valid_hw: tuple[int, int] | None = None) -> dict:
        """x (B,3,H,W) normalised; camera (B,4) (fx, fy, cx, cy) in x's pixels; known (B,) bool (default: camera
        given); image_mask (B,1,H,W) 1 inside the unpadded image (None = no padding); valid_hw unpadded size."""
        B, _, H, W = x.shape
        valid_hw = tuple(valid_hw) if valid_hw is not None else (H, W)
        m14 = resize_mask(image_mask, (H // self.patch, W // self.patch))
        feats = self.pyramid(x, None if m14 is None else m14.flatten(1) > 0.5)
        f2 = feats['f2']
        hw2 = tuple(f2.shape[-2:])
        m2 = resize_mask(image_mask, hw2)
        u = self.depth_head(f2).float()
        out: dict = {}
        if self.scale is None:
            log_half = self.log_init + u
            out['direct_log_depth'] = log_half
        else:
            if known is None:
                known = torch.full((B,), camera is not None, dtype=torch.bool, device=x.device)
            known = known.to(x.device).bool()
            sc = self.scale(feats, camera, known, (H, W), valid_hw, image_mask)
            r = u - masked_mean(u, m2)
            g = sc['global_log_scale']
            s = upsample_local(sc.get('local_log_scale_14'), hw2, image_mask)
            if s is None:
                s = torch.zeros_like(r)
            log_direct = r + g.view(B, 1, 1, 1) + s
            out.update(rel_log_depth=r, global_log_scale=g, local_log_scale=s, focal_est=sc['focal_est'],
                       camera_used=sc['camera_used'], camera_known=known, direct_log_depth=log_direct)
            log_half = log_direct
            if self.surface is not None:
                su = self.surface(feats, g, sc['camera_used'], log_direct, (H, W), image_mask, sc['scale_tokens'])
                log_half = su.pop('fused_log_depth')
                out.update(su)
        out['half_log_depth'] = log_half
        out.update(self.refiner(x, f2, log_half, image_mask))
        out['depth'] = out['log_depth'].clamp(OUT_LOG_MIN, OUT_LOG_MAX).exp()
        if self.uncertainty is not None:
            out['log_b'] = self.uncertainty(f2, log_half, (H, W), m2)
        return out

    # ------------------------------------------------------------------
    def prepare(self, rgb01: torch.Tensor, camera: torch.Tensor | None = None):
        """Resize to the training pixel scale (intrinsics follow), normalise, pad bottom/right to a multiple of 14.
        Returns (x, camera_in_x_pixels or None, image_mask or None, (h, w) unpadded)."""
        B, _, H0, W0 = rgb01.shape
        h, w = canonical_size(H0, W0, self.config.input_short_side)
        x = rgb01.float()
        if (h, w) != (H0, W0):
            x = F.interpolate(x, (h, w), mode='bilinear', align_corners=False, antialias=(h < H0 or w < W0))
        x = normalize(x)
        K = None
        if camera is not None:
            cam = torch.as_tensor(camera, dtype=torch.float32, device=x.device)
            cam = cam.view(1, 4).expand(B, 4) if cam.dim() == 1 else cam
            K = scale_camera(cam, w / W0, h / H0)
        ph, pw = (-h) % self.patch, (-w) % self.patch
        mask = None
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode='reflect' if (ph < h and pw < w) else 'replicate')
            mask = torch.zeros(B, 1, h + ph, w + pw, device=x.device)
            mask[..., :h, :w] = 1.0                       # bottom/right padding leaves the intrinsics unchanged
        return x, K, mask, (h, w)

    @torch.no_grad()
    def predict(self, rgb01: torch.Tensor, camera=None, return_all: bool = False):
        """Metric depth (B, H, W) in meters for RGB in [0, 1] (B, 3, H, W) and optional intrinsics (4,) or (B, 4)
        in the input image's pixels. ``return_all`` also returns the raw output dict (network resolution)."""
        H0, W0 = rgb01.shape[-2:]
        x, K, mask, (h, w) = self.prepare(rgb01, camera)
        out = self(x, K, None, mask, (h, w))
        log_d = out['log_depth'][..., :h, :w]
        log_d = F.interpolate(log_d, (H0, W0), mode='bilinear', align_corners=False)
        depth = log_d.clamp(OUT_LOG_MIN, OUT_LOG_MAX).exp()[:, 0]
        return (depth, out) if return_all else depth


# ----------------------------------------------------------------------------
# Parameter accounting and checkpoints
# ----------------------------------------------------------------------------

def component_of(name: str) -> str:
    for comp, prefix in COMPONENTS:
        if name.startswith(prefix):
            return comp
    return 'other'


def count_parameters(model: nn.Module) -> dict[str, int]:
    out = {'total': 0, 'trainable': 0}
    for n, p in model.named_parameters():
        out['total'] += p.numel()
        out['trainable'] += p.numel() if p.requires_grad else 0
        c = component_of(n)
        out[c] = out.get(c, 0) + p.numel()
    out['new'] = out['total'] - out.get('backbone', 0)
    return out


def clean_state(state: dict) -> dict:
    return {re.sub(r'^(module\.|_orig_mod\.)+', '', k).replace('._orig_mod', ''): v for k, v in state.items()}


def load_inference(path, device='cpu', dtype=torch.float32) -> SGTT:
    """Load ``best_infer.pt`` / a snapshot (format depthmax_v3_infer) for inference. Never needs the network."""
    blob = torch.load(path, map_location='cpu', weights_only=False)
    if blob.get('format') not in (INFER_FORMAT, FULL_FORMAT):
        raise ValueError(f'{path} is not a V3 checkpoint (format {blob.get("format")!r})')
    cfg = ModelConfig.from_dict({**blob['model_config'], 'pretrained': False, 'grad_checkpointing': False})
    model = SGTT(cfg)
    state = blob['state_dict'] if blob.get('format') == INFER_FORMAT else (blob.get('ema') or blob['model'])
    model.load_state_dict({k: (v.to(dtype) if v.is_floating_point() else v) for k, v in clean_state(state).items()})
    return model.to(device).eval()


@torch.no_grad()
def init_from_checkpoint(model: SGTT, path, exclude: tuple[str, ...] = (), log=print) -> dict:
    """Copy same-name, same-shape tensors from a V3 checkpoint (read only); everything else keeps its fresh
    initialisation. Used for extension runs' fallback and tested for cross-architecture initialisation."""
    blob = torch.load(path, map_location='cpu', weights_only=False)
    src = blob.get('state_dict') or blob.get('ema') or blob.get('model')
    if not isinstance(src, dict):
        raise ValueError(f'{path}: no state dict')
    src = clean_state(src)
    own = model.state_dict()
    reused, fresh, mismatched = [], [], []
    for name, cur in own.items():
        if any(re.search(p, name) for p in exclude):
            fresh.append(name)
            continue
        old = src.get(name)
        if old is None:
            fresh.append(name)
        elif tuple(old.shape) == tuple(cur.shape):
            own[name] = old.to(cur.dtype)
            reused.append(name)
        else:
            mismatched.append(f'{name} {tuple(old.shape)} vs {tuple(cur.shape)}')
    model.load_state_dict(own)
    report = {'source': str(path), 'reused': len(reused), 'fresh': len(fresh), 'mismatched': mismatched,
              'reused_by_component': {}, 'fresh_by_component': {}}
    for key, names in (('reused_by_component', reused), ('fresh_by_component', fresh)):
        for n in names:
            c = component_of(n)
            report[key][c] = report[key].get(c, 0) + 1
    log(f'init from {path}: reused {len(reused)} tensors, fresh {len(fresh)}, shape mismatch {len(mismatched)}')
    return report
