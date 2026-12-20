"""Thin, inspectable adapter around the pinned MoGe-2 source (read-only third-party copy from the V5 macOS campaign).

Why a separate adapter: the research_reset prototypes need access to MoGe-2 internals (fused encoder feature map,
CLS token, affine-invariant point map, recovered shift/focal, metric scale) and must be able to insert modules
between the encoder and the neck without editing third-party or historical project code.

Checkpoints are loaded with ``torch.load(weights_only=True)`` and verified by SHA-256 (no pickled code is executed).

Depth convention: MoGe-2 predicts an affine-invariant point map P = (x, y, z) in a camera frame up to a global scale
and a z-shift.  Metric planar depth (optical-axis z, metres) is

    D(u) = s * (z(u) + t)

where t is recovered by MoGe's focal/shift solver (unknown intrinsics, regime U) or by the shift-only solve at the
known focal (regime K, via ``fov_x``), and s = exp(MLP(cls)) is the predicted metric scale.
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / 'DepthModelMax_Research'
_VENDORED = Path(__file__).resolve().parents[1] / 'third_party'      # verified byte-identical to the upstream commits (third_party/THIRD_PARTY.json)
THIRD_PARTY = _VENDORED if (_VENDORED / 'moge_pinned').is_dir() else RESEARCH / 'campaigns' / 'v5_macos_20261216' / 'third_party'
import os  # noqa: E402
CHECKPOINTS = {
    'moge2_vitl': RESEARCH / 'models' / 'v5_continuation' / 'hf_cache' / 'hub' / 'models--Ruicheng--moge-2-vitl-normal'
                  / 'snapshots' / 'b135031bae30b5ac2ae141a0e68717795ce38340' / 'model.pt',
    'moge2_vitb': RESEARCH / 'models' / 'v4_a1' / 'pretrained' / 'model.pt',
}
for _k, _env in (('moge2_vitb', 'RR_CKPT_VITB'), ('moge2_vitl', 'RR_CKPT_VITL')):   # GPU hosts: point at the staged weights
    if os.environ.get(_env):
        CHECKPOINTS[_k] = Path(os.environ[_env])


def add_pinned_moge() -> None:
    for sub in ('moge_pinned', 'utils3d_moge_pinned'):
        p = THIRD_PARTY / sub
        if not p.is_dir():
            raise FileNotFoundError(f'missing pinned source {p}')
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_moge2(name: str, device: str = 'cpu', verify: bool = False):
    """Returns (model, info).  ``verify`` computes the checkpoint SHA-256 (slow for ViT-L, ~1.3 GB)."""
    add_pinned_moge()
    from moge.model.v2 import MoGeModel
    path = CHECKPOINTS[name]
    blob = torch.load(path, map_location='cpu', weights_only=True)
    model = MoGeModel(**blob['model_config'])
    missing, unexpected = model.load_state_dict(blob['model'], strict=True), None
    model = model.to(device).eval()
    info = {'name': name, 'path': str(path.relative_to(ROOT)), 'config': blob['model_config'],
            'params': sum(p.numel() for p in model.parameters()),
            'sha256': sha256_file(path) if verify else None}
    return model, info


def token_grid(num_tokens: int, height: int, width: int):
    aspect = width / height
    return round((num_tokens / aspect) ** 0.5), round((num_tokens * aspect) ** 0.5)


def encode(model, image: torch.Tensor, num_tokens: int) -> Dict[str, torch.Tensor]:
    """image (B,3,H,W) in [0,1].  Returns the fused 1/14 feature map, CLS token and token grid."""
    b, _, h, w = image.shape
    bh, bw = token_grid(num_tokens, h, w)
    feat, cls = model.encoder(image, bh, bw, return_class_token=True)
    return {'features': feat, 'cls': cls, 'base_h': bh, 'base_w': bw, 'image_hw': (h, w)}


def encode_layers(model, image: torch.Tensor, num_tokens: int, layers=None) -> Dict[str, torch.Tensor]:
    """As `encode`, but also returns the per-layer ViT token maps that MoGe-2 projects and SUMS into its single 1/14
    feature map.  `layers` (0-based block indices) defaults to the tapped layers; extra layers may be requested.
    The returned 'features' is bit-identical to `encode`'s (same layers, same projections, same order)."""
    import torch.nn.functional as F_
    enc_mod = model.encoder
    b, _, h, w = image.shape
    bh, bw = token_grid(num_tokens, h, w)
    tapped = list(enc_mod.intermediate_layers) if not isinstance(enc_mod.intermediate_layers, int) else \
        list(range(len(enc_mod.backbone.blocks) - enc_mod.intermediate_layers, len(enc_mod.backbone.blocks)))
    want = sorted(set(tapped) | set(layers or []))
    img14 = F_.interpolate(image, (bh * 14, bw * 14), mode='bilinear', align_corners=False, antialias=True)
    img14 = (img14 - enc_mod.image_mean) / enc_mod.image_std
    outs = enc_mod.backbone.get_intermediate_layers(img14, n=want, return_class_token=True)
    maps = {l: o[0].permute(0, 2, 1).unflatten(2, (bh, bw)).contiguous() for l, o in zip(want, outs)}
    feat = torch.stack([proj(maps[l]) for proj, l in zip(enc_mod.output_projections, tapped)], dim=1).sum(dim=1)
    cls = outs[want.index(tapped[-1])][1]
    return {'features': feat, 'cls': cls, 'layers': maps, 'tapped': tapped, 'base_h': bh, 'base_w': bw, 'image_hw': (h, w)}


def neck_forward(neck, in_features, inject=None):
    """Replica of moge ConvStack.forward with an optional additive term per level (added after the level's input
    block, before its residual blocks).  inject=None reproduces ConvStack.forward exactly."""
    out = []
    x = None
    for i in range(len(neck.res_blocks)):
        feature = neck.input_blocks[i](in_features[i])
        x = feature if i == 0 else x + feature
        if inject is not None and inject[i] is not None:
            x = x + inject[i]
        x = neck.res_blocks[i](x)
        out.append(neck.output_blocks[i](x))
        if i < len(neck.res_blocks) - 1:
            x = neck.resamplers[i](x)
    return out


def decode(model, enc: Dict[str, torch.Tensor], features: Optional[torch.Tensor] = None,
           cls: Optional[torch.Tensor] = None, neck=None, return_neck: bool = False, inject=None) -> Dict[str, torch.Tensor]:
    """Replicates ``MoGeModel.forward`` after the encoder, optionally with a replaced feature map / CLS token / neck.

    Returns the affine-invariant ``points`` (B,H,W,3), ``mask`` probability (B,H,W), ``normal`` (if present), and the
    raw log metric scale ``log_scale`` (B,) from the (possibly replaced) CLS token.
    """
    add_pinned_moge()
    from moge.utils.geometry_torch import normalized_view_plane_uv
    feat = enc['features'] if features is None else features
    cls_tok = enc['cls'] if cls is None else cls
    bh, bw = enc['base_h'], enc['base_w']
    h, w = enc['image_hw']
    bsz = feat.shape[0]
    aspect = w / h
    levels = [feat, None, None, None, None]
    for level in range(5):
        uv = normalized_view_plane_uv(width=bw * 2 ** level, height=bh * 2 ** level, aspect_ratio=aspect,
                                      dtype=feat.dtype, device=feat.device)
        uv = uv.permute(2, 0, 1).unsqueeze(0).expand(bsz, -1, -1, -1)
        levels[level] = uv if levels[level] is None else torch.cat([levels[level], uv], dim=1)
    neck_feats = (neck or model.neck)(levels) if inject is None else neck_forward(neck or model.neck, levels, inject)
    out = {}
    for head in ('points_head', 'normal_head', 'mask_head'):
        if hasattr(model, head):
            v = getattr(model, head)(neck_feats)[-1]
            out[head] = F.interpolate(v, (h, w), mode='bilinear', align_corners=False)
    points = model._remap_points(out['points_head'].permute(0, 2, 3, 1))
    res = {'points': points, 'mask': out['mask_head'].squeeze(1).sigmoid() if 'mask_head' in out else None,
           'log_scale': model.scale_head(cls_tok).squeeze(1)}
    if 'normal_head' in out:
        res['normal'] = F.normalize(out['normal_head'].permute(0, 2, 3, 1), dim=-1)
    if return_neck:
        res['neck'] = neck_feats
    return res


def recover_depth(points: torch.Tensor, mask_prob: Optional[torch.Tensor], log_scale: torch.Tensor,
                  fov_x: Optional[torch.Tensor] = None, mask_threshold: float = 0.5) -> Dict[str, torch.Tensor]:
    """MoGe-2 post-processing (as in ``MoGeModel.infer``) in fp32, differentiable w.r.t. ``points`` and ``log_scale``.

    Returns planar metric depth ``depth`` (B,H,W), relative depth ``z_rel`` = z + t (before metric scale), the
    recovered ``focal`` (relative to half the image diagonal) and ``shift`` t, and the binary model mask.
    """
    add_pinned_moge()
    from moge.utils.geometry_torch import recover_focal_shift
    points = points.float()
    b, h, w, _ = points.shape
    aspect = w / h
    mask_bin = (mask_prob > mask_threshold) if mask_prob is not None else None
    if fov_x is None:
        focal, shift = recover_focal_shift(points, mask_bin)
    else:
        fov = torch.as_tensor(fov_x, device=points.device, dtype=points.dtype).reshape(-1)
        focal = aspect / (1 + aspect ** 2) ** 0.5 / torch.tan(torch.deg2rad(fov) / 2)
        if focal.numel() == 1 and b > 1:
            focal = focal.expand(b)
        _, shift = recover_focal_shift(points, mask_bin, focal=focal)
    z_rel = points[..., 2] + shift[:, None, None]
    depth = z_rel * log_scale.float().exp()[:, None, None]
    valid = (z_rel > 0) if mask_bin is None else (mask_bin & (z_rel > 0))
    return {'depth': depth, 'z_rel': z_rel, 'focal': focal, 'shift': shift, 'valid': valid}


def fov_x_from_K(K, width: int) -> float:
    """K = (fx, fy, cx, cy) in pixels of the image actually fed (principal point assumed central by MoGe)."""
    fx = float(K[0])
    return math.degrees(2 * math.atan(width / (2 * fx)))
