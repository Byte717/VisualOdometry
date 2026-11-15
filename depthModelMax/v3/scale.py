"""Component B: camera-aware metric-scale transformer.

    log z(x) = r(x) + g + s(x)

* g (B,)       global scene log-scale. Learned scale tokens cross-attend to the stride-14 visual tokens, whose
               keys carry camera-ray features; they self-attend with a camera token (intrinsics embedding, or a
               learned UNKNOWN-camera token) and the DINOv2 class token. A physically motivated focal prior is
               added: g += beta * log(f / f_ref), beta learned (init 1). Every monocular cue is angular, and
               angle = pixels / f, so at fixed pixels depth grows linearly with f (Metric3D's canonical-camera
               argument); beta lets the data correct this.
* s(x)         local log-scale correction: stride-14 positions (their own features + rays) cross-attend to the
               scale tokens (residual), a bounded tanh
               head, CENTRED over the image (zero mean) and bilinearly upsampled -- low-frequency by
               construction (it cannot represent detail at < 14 px), bounded, and regularised (losses.py).
* f_hat (B,)   image-only focal estimate (no camera input): supervised when K is known; used for the rays and
               the focal prior when K is unknown (never fabricated from labels).

With r(x) zero-mean (model.py) and s(x) zero-mean, mean_x log z = g exactly (before refinement, which is also
centred): the branches cannot trade a global offset, so "shape" and "scale" are identifiable.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .geometry import default_camera, fourier, rays
from .layers import MLP, Attention, F32Linear, QueryBlock, masked_mean, resize_mask, zero_


def camera_features(camera: torch.Tensor, input_hw: tuple[int, int], ref_focal: float) -> torch.Tensor:
    """(B, 6): log fx/f_ref, log fy/f_ref, principal-point offset from the centre (fraction of the size),
    horizontal / vertical half field of view (radians)."""
    H, W = input_hw
    fx, fy, cx, cy = camera.float().unbind(-1)
    return torch.stack((torch.log(fx / ref_focal), torch.log(fy / ref_focal),
                        (cx + 0.5) / W - 0.5, (cy + 0.5) / H - 0.5,
                        torch.atan(W / (2 * fx)), torch.atan(H / (2 * fy))), -1)


class RayEmbed(nn.Module):
    """Per-pixel ray features: Fourier features of the slopes ((u-cx)/fx, (v-cy)/fy) and the unit ray direction."""

    def __init__(self, dim: int, freqs: int) -> None:
        super().__init__()
        self.freqs = freqs
        self.proj = nn.Sequential(nn.Linear(2 * (1 + 2 * freqs) + 3, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, ray: torch.Tensor) -> torch.Tensor:          # (B, 3, h, w) -> (B, h*w, dim)
        slopes = ray[:, :2]
        unit = ray / ray.norm(dim=1, keepdim=True)
        f = torch.cat((fourier(slopes, self.freqs), unit), 1)
        return self.proj(f.flatten(2).transpose(1, 2))


class ScaleTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig, embed_dim: int) -> None:
        super().__init__()
        C = cfg.width
        self.cfg = cfg
        self.queries = nn.Parameter(torch.randn(cfg.scale_tokens, C) * 0.02)
        self.ray_embed = RayEmbed(C, cfg.ray_freqs)
        self.cam_embed = nn.Sequential(nn.Linear(6 * 3, C), nn.GELU(), nn.Linear(C, C))
        self.unknown_cam = nn.Parameter(torch.zeros(1, 1, C))
        self.cls_proj = nn.Linear(embed_dim, C)
        self.layers = nn.ModuleList(QueryBlock(C, cfg.heads) for _ in range(cfg.scale_layers))
        self.out_norm = nn.LayerNorm(C)
        self.g_head = nn.Sequential(nn.Linear(C, C), nn.GELU(), F32Linear(C, 1))
        zero_(self.g_head[-1])
        self.g_bias = nn.Parameter(torch.tensor(math.log(cfg.init_depth)))
        self.beta = nn.Parameter(torch.tensor(float(cfg.focal_prior_init))) if cfg.focal_prior else None
        # image-only focal estimate: class token + mean visual token (no camera input, no rays)
        self.focal_head = nn.Sequential(nn.Linear(embed_dim + C, C), nn.GELU(), F32Linear(C, 1))
        zero_(self.focal_head[-1])
        if cfg.local_scale:
            self.local_norm = nn.LayerNorm(C)
            self.local_attn = Attention(C, cfg.heads)
            self.local_mlp = MLP(C, 2)
            self.local_out = zero_(F32Linear(C, 1))   # s = 0 at initialisation
        else:
            self.local_attn = None

    def estimate_focal(self, cls: torch.Tensor, p14: torch.Tensor, mask14: torch.Tensor | None) -> torch.Tensor:
        pooled = masked_mean(p14, mask14).flatten(1)
        log_ratio = self.focal_head(torch.cat((cls.to(pooled.dtype), pooled), 1))[:, 0].float()
        return self.cfg.ref_focal * torch.exp(log_ratio.clamp(-3.0, 3.0))

    def forward(self, feats: dict[str, torch.Tensor], camera: torch.Tensor | None, known: torch.Tensor,
                input_hw: tuple[int, int], valid_hw: tuple[int, int], image_mask: torch.Tensor | None) -> dict:
        """camera (B, 4) in input pixels (rows with ``known`` False are ignored); known (B,) bool."""
        p14, cls = feats['p14'], feats['cls']
        B, C, h, w = p14.shape
        mask14 = resize_mask(image_mask, (h, w))
        token_mask = None if mask14 is None else mask14.flatten(1) > 0.5
        f_hat = self.estimate_focal(cls, p14, mask14)                               # (B,)
        fallback = default_camera(f_hat.detach(), valid_hw)
        if camera is None:
            camera = fallback
        cam = torch.where(known[:, None], camera.float(), fallback)                 # intrinsics actually used
        with torch.autocast(p14.device.type, enabled=False):
            ray = rays(cam, (h, w), input_hw)
            cf = camera_features(cam, valid_hw, self.cfg.ref_focal)
        k_pos = self.ray_embed(ray).to(p14.dtype)
        kv = p14.flatten(2).transpose(1, 2)
        cam_tok = self.cam_embed(fourier(cf[:, :, None], 1)[:, :, 0].reshape(B, -1).to(p14.dtype))[:, None]
        cam_tok = torch.where(known[:, None, None], cam_tok, self.unknown_cam.to(cam_tok.dtype).expand(B, 1, -1))
        extra = torch.cat((cam_tok, self.cls_proj(cls)[:, None]), 1)
        q = self.queries[None].expand(B, -1, -1).to(p14.dtype)
        for layer in self.layers:
            q = layer(q, kv, k_pos=k_pos, mask=token_mask, extra=extra)
        q = self.out_norm(q)
        g = self.g_bias + self.g_head(q.mean(1))[:, 0].float()
        if self.beta is not None:
            f_used = cam[:, 0]
            g = g + self.beta * torch.log(f_used / self.cfg.ref_focal)
        out = {'global_log_scale': g, 'focal_est': f_hat, 'camera_used': cam, 'scale_tokens': q}
        if self.local_attn is not None:
            # Residual: each stride-14 position keeps its OWN (ray-augmented) features and adds scale-token context.
            # Without it, t(x) is only a convex combination of the scale tokens' values; those tokens start nearly
            # identical, so t(x) is ~constant over the image, centring removes it, and the output layer's gradient
            # sum_x (dL/ds(x) - mean) t(x) is ~0: the local branch would stay inactive (found by tests/test_model.py).
            y = self.local_norm(kv + k_pos)
            t = y + self.local_attn(y, q)
            t = t + self.local_mlp(t)
            s = self.cfg.local_scale_max * torch.tanh(self.local_out(t).float())    # (B, h*w, 1)
            s = s.transpose(1, 2).reshape(B, 1, h, w)
            s = s - masked_mean(s, mask14)
            out['local_log_scale_14'] = s
        return out


def upsample_local(s14: torch.Tensor | None, hw: tuple[int, int], mask: torch.Tensor | None) -> torch.Tensor | None:
    """Bilinear upsampling of the stride-14 local field, re-centred at the target resolution."""
    if s14 is None:
        return None
    s = F.interpolate(s14, hw, mode='bilinear', align_corners=False)
    return s - masked_mean(s, resize_mask(mask, hw))
