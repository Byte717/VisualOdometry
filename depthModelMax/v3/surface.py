"""Component C: learned 3D surface tokens (GeometryFormer).

M learned surface queries cross-attend to the stride-14 and stride-7 visual tokens (keys carry camera-ray
features) and self-attend together with the scale tokens. Each token k predicts

* a unit normal n_k (camera frame; initialised near the optical axis, i.e. fronto-parallel),
* a log offset o_k RELATIVE to the global scene scale g, so its plane is {X : n_k . X = exp(g + o_k)},
* an existence logit c_k, and
* an assignment embedding e_k; pixel embeddings (stride 2) are compared with e_k (mask-transformer style).

At every stride-2 pixel x with ray r(x):

    log z_k(x)  = g + o_k - log(n_k . r(x))          valid iff n_k . r(x) > eps and inside the depth range
    pi_k(x)     = softmax_k(<phi(x), e_k> / sqrt(d) + log sigmoid(c_k)) over VALID planes only
    log z_S(x)  = sum_k pi_k(x) log z_k(x)           (only where some plane is valid)
    w(x)        = sigmoid(gate(x)) * [some plane valid]
    log z_F(x)  = (1 - w(x)) log z_direct(x) + w(x) log z_S(x)

so a pixel is never forced onto a plane: w can be 0 (curved objects, vegetation, people, occlusion borders).
The structured hypothesis is piecewise planar by construction (M planes x 6 numbers per image), so it cannot
become a dense-depth shortcut; the losses (losses.py) train each plane on the pixels it explains (truncated,
assignment-weighted error), the gate toward whichever hypothesis is better, and balance token usage.
Geometry runs in float32 with the autocast disabled; invalid intersections never produce inf/NaN or negative
depth (they are masked out of the softmax and their log-depth is clamped before mixing).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .config import ModelConfig
from .geometry import plane_log_depth, rays
from .layers import F32Conv2d, QueryBlock, conv_block, resize_mask, zero_
from .scale import RayEmbed

NEG = -1e4


class SurfaceTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        C, M, D = cfg.width, cfg.surface_tokens, cfg.assign_dim
        self.cfg = cfg
        self.queries = nn.Parameter(torch.randn(M, C) * 0.5)    # distinct starting hypotheses
        self.ray_embed = RayEmbed(C, cfg.ray_freqs)
        self.level = nn.Parameter(torch.zeros(2, C))
        self.layers = nn.ModuleList(QueryBlock(C, cfg.heads) for _ in range(cfg.surface_layers))
        self.out_norm = nn.LayerNorm(C)
        self.normal_head = nn.Linear(C, 3)
        nn.init.normal_(self.normal_head.weight, std=0.02)
        with torch.no_grad():
            self.normal_head.bias.copy_(torch.tensor([0.0, 0.0, 1.0]))
        self.offset_head = zero_(nn.Linear(C, 1))                # planes start at the scene scale exp(g)
        self.exist_head = nn.Linear(C, 1)
        nn.init.zeros_(self.exist_head.weight)
        nn.init.constant_(self.exist_head.bias, 2.0)
        self.token_embed = nn.Sequential(nn.Linear(C, C), nn.GELU(), nn.Linear(C, D))
        self.pixel_embed = nn.Sequential(conv_block(cfg.fine_ch, D), nn.Conv2d(D, D, 1))
        self.pixel_ray = nn.Sequential(nn.Conv2d(3, D, 1), nn.GELU(), nn.Conv2d(D, D, 1))
        self.gate = nn.Sequential(conv_block(cfg.fine_ch + 4, 32), F32Conv2d(32, 1, 3, padding=1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, cfg.gate_init)

    def tokens(self, feats: dict, cam: torch.Tensor, input_hw, image_mask, scale_tokens: torch.Tensor | None) -> torch.Tensor:
        p14, p7 = feats['p14'], feats['p7']
        B = p14.shape[0]
        kvs, poss, masks = [], [], []
        for lvl, p in enumerate((p14, p7)):
            h, w = p.shape[-2:]
            with torch.autocast(p.device.type, enabled=False):
                r = rays(cam, (h, w), input_hw)
            kvs.append(p.flatten(2).transpose(1, 2))
            poss.append((self.ray_embed(r) + self.level[lvl]).to(p.dtype))
            m = resize_mask(image_mask, (h, w))
            masks.append(None if m is None else m.flatten(1) > 0.5)
        kv, pos = torch.cat(kvs, 1), torch.cat(poss, 1)
        mask = None if masks[0] is None else torch.cat(masks, 1)
        q = self.queries[None].expand(B, -1, -1).to(p14.dtype)
        for layer in self.layers:
            q = layer(q, kv, k_pos=pos, mask=mask, extra=scale_tokens)
        return self.out_norm(q)

    def forward(self, feats: dict, g: torch.Tensor, cam: torch.Tensor, log_direct: torch.Tensor,
                input_hw: tuple[int, int], image_mask: torch.Tensor | None,
                scale_tokens: torch.Tensor | None = None) -> dict:
        """g (B,) global log-scale; cam (B, 4) intrinsics used; log_direct (B, 1, h, w) freeform log-depth at stride 2."""
        cfg = self.cfg
        f2 = feats['f2']
        B, _, h, w = f2.shape
        t = self.tokens(feats, cam, input_hw, image_mask, scale_tokens)            # (B, M, C)
        e = self.token_embed(t)                                                    # (B, M, D)
        with torch.autocast(f2.device.type, enabled=False):
            ray = rays(cam, (h, w), input_hw)                                      # (B, 3, h, w)
        phi = self.pixel_embed(f2) + self.pixel_ray(ray.to(f2.dtype))              # (B, D, h, w)
        with torch.autocast(f2.device.type, enabled=False):
            v = self.normal_head(t.float())
            normals = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)            # (B, M, 3)
            offset = self.offset_head(t.float())[..., 0].clamp(-4.0, 4.0)          # relative to g (x 1/55 .. x 55)
            log_a = g.float()[:, None] + offset                                    # (B, M) = log plane offset
            exist = self.exist_head(t.float())[..., 0]
            log_z, valid = plane_log_depth(normals, log_a, ray, cfg.plane_eps, cfg.log_min, cfg.log_max)
            logits = torch.einsum('bmd,bdhw->bmhw', e.float(), phi.float()) / math.sqrt(e.shape[-1])
            logits = logits + nn.functional.logsigmoid(exist)[..., None, None]
            logits = logits.masked_fill(~valid, NEG)
            any_valid = valid.any(1, keepdim=True)                                 # (B, 1, h, w)
            assign = torch.softmax(logits, 1) * valid                              # exactly 0 on invalid planes
            assign = assign / assign.sum(1, keepdim=True).clamp_min(1e-6)
            log_surf = (assign * log_z).sum(1, keepdim=True)
            log_surf = torch.where(any_valid, log_surf, log_direct.float().detach())
            maxp = assign.max(1, keepdim=True).values
            ent = -(assign * assign.clamp_min(1e-8).log()).sum(1, keepdim=True) / math.log(assign.shape[1])
            disagree = (log_surf - log_direct.float()).abs().detach().clamp(max=2.0)
            gate_in = torch.cat((maxp, ent, disagree, any_valid.float()), 1)
        gate_logit = self.gate(torch.cat((f2, gate_in.to(f2.dtype)), 1)).float()
        w_gate = torch.sigmoid(gate_logit) * any_valid
        img = resize_mask(image_mask, (h, w))
        if img is not None:
            w_gate = w_gate * img
        fused = (1 - w_gate) * log_direct.float() + w_gate * log_surf
        return {'surface_log_depth': log_surf, 'gate': w_gate, 'gate_logit': gate_logit, 'assign': assign,
                'plane_log_depth': log_z, 'plane_valid': valid, 'surface_any_valid': any_valid,
                'plane_normals': normals, 'plane_log_offset': log_a, 'plane_rel_offset': offset,
                'plane_exist': torch.sigmoid(exist), 'fused_log_depth': fused}
