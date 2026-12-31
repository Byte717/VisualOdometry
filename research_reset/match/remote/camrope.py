"""Positional encodings and attention changes for the last blocks of the pretrained ViT (PREREG stages 21 and 22), as configuration options.

Everything starts as the identity: a zero-initialised gate on the rotation angle, a zero-initialised distance penalty, identity mixing
matrices, a zero differential weight, a zero-initialised conditioning layer.  So a variant's output at step 0 equals the baseline's
(tests/test_camrope.py), and training decides how much of the new mechanism to use.  New parameters are marked and trained with the
decoder's learning rate; the pretrained weights keep theirs.

Options (Spec), one design per name `detail12_moge5_blur_<key>`:
  p1  gated axial 2D RoPE on patch-index coordinates          p2  the same with learned mixed frequencies (RoPE-Mixed)
  p3  RoPE on camera-normalised coordinates x = (u - cx) / fx, y = (v - cy) / fy (scaled to patch units for the nominal camera)
  p4  RoPE on angles atan(x), atan(y)                          p4s RoPE on spherical ray angles (azimuth, elevation)
  p5  2D ALiBi distance penalty with a slope per head, two heads left unpenalised
  cc  control: the camera rays of p3 reach the tokens through a zero-initialised linear layer instead of through attention
  p3e, p4e  as p3, p4 but trained on the camera the model estimates itself (never the true one)
  a1  talking-heads attention   a2  differential attention   a5  differential attention in three heads only
The camera for p3, p4, p4s, cc: the true K when it is given (training of p3, p4, cc; the known-camera protocol), else the model's own estimate
from its block-8 features (a small head trained on the same camera loss).  CLS never rotates.

    python -m research_reset.match.remote.camrope --run NAME --model detail12_moge5_blur_p3 ...        # train.py's arguments
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from research_reset.match import candidates as c
from research_reset.match import train, variants, variants_moge
from research_reset.match.remote import train_tilt

BASE = 'detail12_moge5_blur'
GAIN = 4.0                         # an angle gate, penalty gate or differential weight of 1 is a parameter of 0.25: the decoder's learning rate reaches it
AXIS_PAIRS = 16                    # per axis, in a head of 64 dimensions (32 rotation pairs)
NOMINAL = 0.9                      # f / W of the model's own camera prior (candidates._canonical): coordinates are scaled so that it gives patch units


@dataclass(frozen=True)
class Spec:
    rope: str = ''                 # '' | 'axial' | 'mixed'
    coords: str = 'patch'          # 'patch' | 'norm' | 'angle' | 'sphere'
    alibi: bool = False
    talking: bool = False
    diff: bool = False
    diff_heads: tuple = (0, 1, 2, 3, 4, 5)
    cond: bool = False
    teacher: bool = True           # train with the true camera in the coordinates (needs coords != 'patch')
    blocks: tuple = (8, 9, 10, 11)

    @property
    def camera(self) -> bool:
        return self.coords != 'patch' or self.cond


SPECS = {
    'p1': Spec(rope='axial'), 'p2': Spec(rope='mixed'),
    'p3': Spec(rope='axial', coords='norm'), 'p4': Spec(rope='axial', coords='angle'), 'p4s': Spec(rope='axial', coords='sphere'),
    'p3e': Spec(rope='axial', coords='norm', teacher=False), 'p4e': Spec(rope='axial', coords='angle', teacher=False),
    'p5': Spec(alibi=True), 'cc': Spec(cond=True, coords='norm'),
    'a1': Spec(talking=True), 'a2': Spec(diff=True), 'a5': Spec(diff=True, diff_heads=(0, 1, 2)),
}


def fresh(module_or_param):
    """Mark new parameters: they train at the decoder's learning rate, not the pretrained weights'."""
    params = [module_or_param] if isinstance(module_or_param, nn.Parameter) else list(module_or_param.parameters())
    for p in params:
        p._fresh = True
    return module_or_param


def frequencies(n: int, base: float = 100.0) -> torch.Tensor:
    return base ** (-torch.arange(n, dtype=torch.float32) / n)


def rotate(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate consecutive dimension pairs of t (..., D) by the angles whose cos and sin are (..., D / 2)."""
    a, b = t[..., 0::2], t[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


class ModAttention(nn.Module):
    """DINOv2's Attention with the options of `Spec`.  Installed in place: the pretrained qkv and proj stay where they were."""

    @staticmethod
    def install(attn: nn.Module, spec: Spec) -> nn.Module:
        attn.__class__ = ModAttention
        attn.spec = spec
        attn.ctx = None                                          # patch coordinates (B, N - 1, 2), set by the encoder for each pass
        heads, dim = attn.num_heads, attn.qkv.in_features
        if spec.rope:
            attn.rope_gate = fresh(nn.Parameter(torch.zeros(heads, 2 * AXIS_PAIRS)))
            if spec.rope == 'mixed':
                gen = torch.Generator().manual_seed(12345)
                phi = torch.rand(heads, 2 * AXIS_PAIRS, generator=gen) * 2 * math.pi
                omega = frequencies(2 * AXIS_PAIRS)[None].expand(heads, -1)
                attn.rope_freq = fresh(nn.Parameter(torch.stack((omega * phi.cos(), omega * phi.sin()), -1)))
            else:
                axis = frequencies(AXIS_PAIRS)
                attn.register_buffer('rope_axis', torch.cat((axis, axis)), persistent=False)
        if spec.alibi:
            attn.alibi_gate = fresh(nn.Parameter(torch.zeros(heads)))
            slopes = torch.tensor([1 / 2, 1 / 4, 1 / 8, 1 / 16, 0.0, 0.0])[:heads]     # the last two heads: no penalty (global)
            attn.register_buffer('alibi_slope', slopes, persistent=False)
        if spec.talking:
            attn.mix_pre = fresh(nn.Parameter(torch.eye(heads)))
            attn.mix_post = fresh(nn.Parameter(torch.eye(heads)))
        if spec.diff:
            attn.qk2 = fresh(nn.Linear(dim, 2 * dim))
            attn.diff_lam = fresh(nn.Parameter(torch.zeros(heads)))
            mask = torch.zeros(heads)
            mask[list(spec.diff_heads)] = 1.0
            attn.register_buffer('diff_mask', mask, persistent=False)
        return attn

    def after_pretrained(self) -> None:
        """Weights that start as copies of the pretrained ones (call after the pretrained file is loaded)."""
        if self.spec.diff:
            dim = self.qkv.in_features
            with torch.no_grad():
                self.qk2.weight.copy_(self.qkv.weight[:2 * dim])
                self.qk2.bias.copy_(self.qkv.bias[:2 * dim] if self.qkv.bias is not None else 0.)
                self.qk2.weight.add_(0.01 * self.qk2.weight.std() * torch.randn_like(self.qk2.weight))

    def _angles(self, dtype) -> torch.Tensor:
        """Rotation angles (B, H, Np, 32) for the patch coordinates in self.ctx, zero while the gate is zero."""
        xy = self.ctx.to(torch.float32)                                       # (B, Np, 2)
        if self.spec.rope == 'mixed':
            base = xy[:, None, :, None, 0] * self.rope_freq[None, :, None, :, 0] + xy[:, None, :, None, 1] * self.rope_freq[None, :, None, :, 1]
        else:
            axis = torch.cat((xy[..., :1].expand(-1, -1, AXIS_PAIRS), xy[..., 1:].expand(-1, -1, AXIS_PAIRS)), -1)   # x pairs, then y pairs
            base = axis[:, None] * self.rope_axis[None, None, None]
        return base * (GAIN * self.rope_gate)[None, :, None, :]

    def forward(self, x: torch.Tensor, attn_bias=None) -> torch.Tensor:
        B, N, C = x.shape
        H = self.num_heads
        q, k, v = self.qkv(x).reshape(B, N, 3, H, C // H).permute(2, 0, 3, 1, 4).unbind(0)
        s = self.spec
        if s.rope:
            ang = self._angles(x.dtype)
            cos, sin = ang.cos().to(q.dtype), ang.sin().to(q.dtype)
            q = torch.cat((q[:, :, :1], rotate(q[:, :, 1:], cos, sin)), 2)    # CLS keeps its place
            k = torch.cat((k[:, :, :1], rotate(k[:, :, 1:], cos, sin)), 2)
        bias = attn_bias
        if s.alibi:
            d = torch.cdist(self.ctx.float(), self.ctx.float())              # (B, Np, Np) in patch units
            pen = -(GAIN * self.alibi_gate * self.alibi_slope)[None, :, None, None] * d[:, None]
            bias = F.pad(pen, (1, 0, 1, 0)).to(q.dtype)                       # CLS row and column unpenalised
        if s.talking:
            logits = (q @ k.transpose(-1, -2)) * self.scale
            if bias is not None:
                logits = logits + bias
            logits = torch.einsum('bhnm,hg->bgnm', logits, self.mix_pre)
            out = torch.einsum('bgnm,gh->bhnm', logits.softmax(-1), self.mix_post) @ v
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            if s.diff:
                q2, k2 = self.qk2(x).reshape(B, N, 2, H, C // H).permute(2, 0, 3, 1, 4).unbind(0)
                out = out - (GAIN * self.diff_lam * self.diff_mask)[None, :, None, None] * F.scaled_dot_product_attention(q2, k2, v, attn_mask=bias)
        return self.proj(out.permute(0, 2, 1, 3).reshape(B, N, C))


def patch_coordinates(image: torch.Tensor, size, K: torch.Tensor, mode: str) -> torch.Tensor:
    """(B, h * w, 2) coordinates of the patch centres, row by row, in patch units for the nominal camera.

    patch  centred patch indices (no camera);   norm  x = (u - cx) / fx;   angle  atan x;   sphere  azimuth atan(x), elevation atan(y / sqrt(1 + x^2)).
    u, v are pixel indices of the photo the model was given (the camera K is in the same pixels), centres of the patches at (j + .5) W / w - .5.
    """
    H, W = image.shape[-2:]
    h, w = size
    B = image.shape[0]
    i, j = torch.meshgrid(torch.arange(h, device=image.device, dtype=torch.float32), torch.arange(w, device=image.device, dtype=torch.float32), indexing='ij')
    if mode == 'patch':
        xy = torch.stack((j + .5 - w / 2, i + .5 - h / 2), -1).reshape(1, h * w, 2).expand(B, -1, -1)
        return xy
    u, v = (j + .5) * (W / w) - .5, (i + .5) * (H / h) - .5
    fx, fy = K[:, 0, 0].float().clamp_min(1e-4), K[:, 1, 1].float().clamp_min(1e-4)
    cx, cy = K[:, 0, 2].float(), K[:, 1, 2].float()
    x = (u.reshape(1, -1) - cx[:, None]) / fx[:, None]
    y = (v.reshape(1, -1) - cy[:, None]) / fy[:, None]
    if mode == 'angle':
        x, y = x.atan(), y.atan()
    elif mode == 'sphere':
        x, y = x.atan(), y.atan2(torch.sqrt(1 + x * x))
    elif mode != 'norm':
        raise ValueError(mode)
    scale = NOMINAL * w
    return torch.stack((x * scale, y * scale), -1)


def ray_features(K: torch.Tensor, image: torch.Tensor, size) -> torch.Tensor:
    """The camera rays as plain features (B, h * w, 20): x, y, atan x, atan y and sines and cosines of pi x 2^k, pi y 2^k, k = 0..3."""
    H, W = image.shape[-2:]
    h, w = size
    xy = patch_coordinates(image, size, K, 'norm') / (NOMINAL * w)
    both = torch.cat((xy, xy.atan()), -1)
    bands = torch.stack([math.pi * 2.0 ** k * xy for k in range(4)], -1).flatten(-2)           # (B, N, 8)
    return torch.cat((both, bands.sin(), bands.cos()), -1)


class RopeEncoder(nn.Module):
    """_FullEncoder with a camera estimate at block 8, coordinates for the modified blocks, and the conditioning control."""

    def __init__(self, backbone, spec: Spec):
        super().__init__()
        self.backbone, self.spec = backbone, spec
        self.hint = None                                          # a camera for this pass (the true one in training, a given one at test)
        self.force = None                                         # a camera that overrides everything (probes)
        self.early_estimate = None                                # the block-8 camera estimate of the last pass
        self.early = nn.Sequential(nn.LayerNorm(768), c.MLP([768, 128, 4]))
        nn.init.normal_(self.early[-1][-1].weight, std=.001)
        nn.init.zeros_(self.early[-1][-1].bias)
        fresh(self.early)
        if spec.cond:
            self.cond = nn.Linear(20, 384)
            nn.init.zeros_(self.cond.weight)
            nn.init.zeros_(self.cond.bias)
            fresh(self.cond)
        for i in spec.blocks:
            ModAttention.install(backbone.blocks[i].attn, spec)

    def modified(self):
        return [self.backbone.blocks[i].attn for i in self.spec.blocks]

    def forward(self, image, size):
        net, spec = self.backbone, self.spec
        h, w = size
        x = net.prepare_tokens_with_masks((c._resize(image, (14 * h, 14 * w)) - net.mean) / net.std)
        maps, first = [], min(spec.blocks)
        for i, block in enumerate(net.blocks):
            if i == first:
                tokens = net.norm(x)
                pooled8 = torch.cat((tokens[:, 0], tokens[:, 1:].mean(1)), 1)
                o = self.early(pooled8).float()
                self.early_estimate = c._camera(image, .9 * o[:, :2].clamp(-2., 2.).exp(), .4 * o[:, 2:].tanh())
                if self.force is not None:
                    K = self.force
                elif self.hint is not None and (self.training is False or spec.teacher):
                    K = self.hint
                else:
                    K = self.early_estimate
                if spec.camera or spec.rope or spec.alibi:
                    coords = patch_coordinates(image, size, K, 'patch' if spec.alibi else spec.coords)
                    for attn in self.modified():
                        attn.ctx = coords
                if spec.cond:
                    x = torch.cat((x[:, :1], x[:, 1:] + self.cond(ray_features(K, image, size)).to(x.dtype)), 1)
            x = block(x)
            if i + 1 in (2, 4, 6, 12):
                tokens = net.norm(x)
                maps.append(tokens[:, 1:].transpose(1, 2).reshape(-1, 384, h, w))
        for attn in self.modified():
            attn.ctx = None
        return torch.cat(maps, 1), torch.cat((tokens[:, 0], tokens[:, 1:].mean(1)), 1)


class CamRopeDepth(variants_moge.Detail12Moge5Blur):
    """detail12_moge5_blur with the changes of `spec` in its encoder."""
    spec = Spec()

    def __init__(self):
        super().__init__()
        self.encoder = RopeEncoder(self.encoder.backbone, self.spec)

    def load_encoder(self, state_dict):
        merged = dict(state_dict)
        for k, v in self.encoder.backbone.state_dict().items():              # the new entries keep the values they were made with
            merged.setdefault(k, v)
        super().load_encoder(merged)
        for attn in self.encoder.modified():
            attn.after_pretrained()

    def param_groups(self):
        old, rest = super().param_groups()
        kept = [p for p in old if not getattr(p, '_fresh', False)]
        return kept, rest + [p for p in old if getattr(p, '_fresh', False)]

    def loss(self, batch, step):
        self.encoder.hint = batch['K']
        try:
            total, logs = super().loss(batch, step)
        finally:
            self.encoder.hint = None
        f, ctr = c._intrinsics(self.encoder.early_estimate)
        ft, ct = c._intrinsics(batch['K'])
        early = .4 * (c._robust((f / ft).log()).mean() + 2 * c._robust((ctr - ct) / batch['image'].shape[-1]).mean())
        logs['camera_early'] = float(early.detach())
        logs['loss'] = logs.get('loss', 0.) + logs['camera_early']
        return total + early, logs

    @torch.no_grad()
    def predict(self, image, K=None):
        self.encoder.hint = K
        try:
            return super().predict(image, K)
        finally:
            self.encoder.hint = None


def builders():
    out = {}
    for key, spec in SPECS.items():
        name = '%s_%s' % (BASE, key)
        out[name] = type('CamRope_' + key, (CamRopeDepth,), {'name': name, 'spec': spec})
    return out


BUILDERS = builders()


def main(argc: int, *argv: str) -> int:
    variants.BUILD.update(BUILDERS)
    return train_tilt.main(argc, *argv)


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
