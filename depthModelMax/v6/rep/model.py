"""Representation-learning wrapper around a MoGe-2 model.

Metric depth (identical to the foundation at initialisation, g = 0, l = 0):
    D(u) = (z(u) + t) * exp(log_s_cls + g_r) * exp(l_r(u)),   r in {U, K} (separate decoder outputs per camera regime; the regime selects an output, it is not an input)
  z(u)       affine-invariant depth channel of the (possibly adapted) point map; t = shift solved from the point map (never differentiated, as in MoGe training)
  log_s_cls  the foundation's scale head on the class token
  g          global log-scale correction pooled from a dense decoder over the neck pyramid (levels 0-2)
  l(u)       spatial log-scale field of the same decoder, constrained to zero spatial mean (relative metric structure only)
Architectures: T0 foundation | T2 frozen encoder + dense metric decoder | T2b = T2 + identity-initialised residual adapters on neck levels 0-2 (feed the point/mask heads too)
| T3 = T2 + LoRA on the last encoder blocks | T3u = T2 + full fine-tuning of the last encoder blocks.  Supervision variants (T4 camera-aware, T5 joint camera) are loss flags in train.py.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lora import inject_lora, set_lora_enabled, LoRALinear

ARMS = ('T0', 'T2', 'T2b', 'T3', 'T3u')


class MetricDecoder(nn.Module):
    """Dense decoder on neck levels 0-2 (768/256/128 channels at 1x/2x/4x token resolution). Final layers are zero-initialised."""

    def __init__(self, dims=(768, 256, 128), c=64, max_local=0.35, max_global=0.7, with_cam=False):
        super().__init__()
        self.cam = nn.Sequential(nn.Linear(c, c), nn.SiLU(), nn.Linear(c, 1)) if with_cam else None
        self.proj = nn.ModuleList([nn.Conv2d(d, c, 1) for d in dims])
        self.body = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1))
        self.local = nn.Conv2d(c, 2, 1)                     # channel 0: unknown-camera (U) solve, channel 1: known-camera (K) solve
        self.glob = nn.Sequential(nn.Linear(c, c), nn.SiLU(), nn.Linear(c, 2))
        for m in (self.local, self.glob[-1]):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.max_local, self.max_global = max_local, max_global

    def forward(self, n0, n1, n2):
        x = self.proj[1](n1) + F.interpolate(self.proj[0](n0), size=n1.shape[-2:], mode='bilinear', align_corners=False) + F.avg_pool2d(self.proj[2](n2), 2)
        x = x + self.body(x)
        l = self.max_local * torch.tanh(self.local(x))
        l = l - l.mean((2, 3), keepdim=True)
        pooled = x.mean((2, 3))
        g = self.max_global * torch.tanh(self.glob(pooled))      # (B, 2)
        if self.cam is not None:
            self.last_cam = self.cam(pooled)[:, 0]          # auxiliary log-focal (MoGe convention) prediction; supervision only, never used for depth
        return g, l


class ResidualAdapter(nn.Module):
    """x + W3(SiLU(Conv3x3(SiLU(W1 x)))) with W3 zero-initialised (identity at init)."""

    def __init__(self, c, h=32):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c, h, 1), nn.SiLU(), nn.Conv2d(h, h, 3, padding=1), nn.SiLU(), nn.Conv2d(h, c, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return x + self.net(x)


def load_base(device):
    """Unmodified MoGe-2 ViT-B (the V6 'A.vitb' foundation) as a bare MoGeModel in fp32, weights-only, SHA-256 recorded."""
    from depthModelMax.v5 import backend
    from depthModelMax.v6 import campaign as C
    backend.add_pinned_moge(C.V5_CAMPAIGN)
    from moge.model.v2 import MoGeModel
    path = C.RESEARCH / 'models' / 'v4_a1' / 'pretrained' / 'model.pt'
    blob = torch.load(path, map_location='cpu', weights_only=True)
    base = MoGeModel(**blob['model_config'])
    base.load_state_dict(blob['model'], strict=True)
    return base.to(device).eval(), backend.sha256_file(path)


class RepModel(nn.Module):
    def __init__(self, base, arm='T0', lora_blocks=4, lora_r=8, dec_channels=64, checkpoint=False, with_cam=False, unfreeze_blocks=2):
        super().__init__()
        assert arm in ARMS
        self.base, self.arm = copy.deepcopy(base), arm        # private copy: adapters never leak into a shared foundation
        dev = next(base.parameters()).device
        base = self.base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.teacher_base = copy.deepcopy(base) if arm == 'T3u' else None
        if self.teacher_base is not None:
            for p in self.teacher_base.parameters():
                p.requires_grad_(False)
        self.decoder = MetricDecoder(c=dec_channels, with_cam=with_cam).to(dev) if arm != 'T0' else None
        self.neck_adapters = nn.ModuleList([ResidualAdapter(c) for c in (768, 256, 128)]).to(dev) if arm == 'T2b' else None
        self.adapters = []
        if arm == 'T3':
            blocks = base.encoder.backbone.blocks[-lora_blocks:]
            self.adapters = inject_lora(blocks, r=lora_r, alpha=float(lora_r))
            for a in self.adapters:
                a.to(dev)
        if arm == 'T3u':
            for blk in base.encoder.backbone.blocks[-unfreeze_blocks:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
        if checkpoint:
            base.encoder.enable_gradient_checkpointing()
        self.num_tokens = 1800

    # ---------------------------------------------------------------------------------------------------------- parameters
    def trainable(self):
        return {n: p for n, p in self.named_parameters() if p.requires_grad}

    @staticmethod
    def group_of(n):
        if n.startswith('decoder'):
            return 'decoder.cam' if '.cam.' in n else 'decoder'
        if n.startswith('neck_adapters'):
            return 'neck_adapter'
        if n.endswith('.A'):
            return 'lora_A'
        if n.endswith('.B'):
            return 'lora_B'
        return 'encoder_blocks'

    def param_report(self):
        groups = {}
        for n, p in self.trainable().items():
            k = self.group_of(n)
            groups[k] = groups.get(k, 0) + p.numel()
        total = sum(p.numel() for n, p in self.named_parameters() if not n.startswith(('decoder', 'neck_adapters', 'teacher_base')) and not n.endswith(('.A', '.B')))
        return {**groups, 'trainable': sum(groups.values()), 'foundation_params': total}

    def train_state(self):
        return {n: p.detach().cpu().clone() for n, p in self.trainable().items()}

    def load_train_state(self, sd):
        params = self.trainable()
        assert set(sd) == set(params), 'checkpoint/parameter mismatch'
        with torch.no_grad():
            for n, v in sd.items():
                params[n].copy_(v)

    # ---------------------------------------------------------------------------------------------------------- forward
    def trunk(self, image, num_tokens, teacher=False):
        """Encoder + neck. Returns cls token (B,C) and the neck pyramid list. teacher=True: the frozen foundation (adapters off, no neck adapters)."""
        from moge.utils.geometry_torch import normalized_view_plane_uv
        b = self.teacher_base if (teacher and self.teacher_base is not None) else self.base
        B, _, H, W = image.shape
        ar = W / H
        bh, bw = round((num_tokens / ar) ** 0.5), round((num_tokens * ar) ** 0.5)
        if teacher and self.adapters:
            set_lora_enabled(self, False)
        try:
            feats, cls = b.encoder(image, bh, bw, return_class_token=True)
        finally:
            if teacher and self.adapters:
                set_lora_enabled(self, True)
        fl = [feats, None, None, None, None]
        for lv in range(5):
            uv = normalized_view_plane_uv(width=bw * 2 ** lv, height=bh * 2 ** lv, aspect_ratio=ar, dtype=image.dtype, device=image.device)
            uv = uv.permute(2, 0, 1).unsqueeze(0).expand(B, -1, -1, -1)
            fl[lv] = uv if fl[lv] is None else torch.cat([fl[lv], uv], 1)
        return cls, b.neck(fl)

    def forward(self, image, num_tokens=None, points_grad=False, use_decoder=True, teacher=False):
        """image (B,3,H,W) in [0,1]. points_grad: whether gradients flow through the point/mask heads (needed for point-map supervision and neck adapters).
        teacher=True runs the frozen foundation path (no decoder, adapters off) for drift measurements."""
        b = self.base
        num_tokens = num_tokens or self.num_tokens
        H, W = image.shape[-2:]
        cls, neck = self.trunk(image, num_tokens, teacher=teacher)
        if self.neck_adapters is not None and not teacher:
            neck = [ad(n) for ad, n in zip(self.neck_adapters, neck[:3])] + list(neck[3:])
        hb = self.teacher_base if (teacher and self.teacher_base is not None) else b
        log_s = hb.scale_head(cls).squeeze(1)
        grad_ok = points_grad and not teacher
        with torch.set_grad_enabled(torch.is_grad_enabled() and grad_ok):
            nk = neck if grad_ok else [n.detach() for n in neck]
            pts = b.points_head(nk)[-1]
            msk = b.mask_head(nk)[-1]
            pts = F.interpolate(pts, (H, W), mode='bilinear', align_corners=False, antialias=False).permute(0, 2, 3, 1)
            xy, z = pts.split([2, 1], dim=-1)
            z = torch.exp(z)
            pts = torch.cat([xy * z, z], dim=-1)
            msk = F.interpolate(msk, (H, W), mode='bilinear', align_corners=False, antialias=False).squeeze(1).sigmoid()
        out = {'points': pts, 'mask': msk, 'log_s_cls': log_s, 'cls': cls, 'neck': list(neck[:3])}
        if self.decoder is not None and use_decoder and not teacher:
            out['g'], out['l'] = self.decoder(neck[0], neck[1], neck[2])
            out['cam'] = getattr(self.decoder, 'last_cam', None) if self.decoder.cam is not None else None
        else:
            out['g'], out['l'], out['cam'] = torch.zeros(log_s.shape[0], 2, device=log_s.device, dtype=log_s.dtype), None, None
        return out

    @staticmethod
    def depth_map(out, shift, regime='U'):
        """Metric depth map (B,H,W) from a forward output, a (B,) shift tensor (detached by the caller) and the regime ('U' unknown / 'K' known camera) selecting the decoder output."""
        z = out['points'][..., 2] + shift[:, None, None]
        r = 0 if regime == 'U' else 1
        s = torch.exp(out['log_s_cls'] + out['g'][:, r])[:, None, None]
        d = z * s
        if out['l'] is not None:
            d = d * torch.exp(F.interpolate(out['l'][:, r:r + 1], d.shape[-2:], mode='bilinear', align_corners=False)[:, 0])
        return d


def solve_camera(out, focal=None, solver='lm'):
    """Per-sample (focal, shift) from the (detached) point map and mask; focal=None solves both (unknown camera). Returns two (B,) tensors on the model device."""
    from depthModelMax.v6 import foundations as FD
    pts, m = out['points'].detach(), out['mask'].detach() > 0.5
    fs, ts = [], []
    for i in range(pts.shape[0]):
        f, t = FD.solve(pts[i:i + 1], m[i:i + 1], None if focal is None else float(focal[i]), solver)
        fs.append(f); ts.append(t)
    dev = pts.device
    return torch.tensor(fs, device=dev, dtype=pts.dtype), torch.tensor(ts, device=dev, dtype=pts.dtype)
