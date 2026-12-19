"""Uniform inference adapters for the camera-consistency audit (E020).

Every adapter returns, for an image tensor (1, 3, h, w) in [0, 1] and an optional horizontal FoV (known-intrinsics
regime K; None = unknown intrinsics U), planar optical-axis depth in metres plus its factorisation

    log D(u) = log S(u) + log Z(u)

where S is the model's metric-scale pathway (MoGe-2: one scalar exp(MLP(CLS)); FoundationGeo: per-pixel scale
field) and Z = z + t is the relative depth after the model's own focal/shift solve.  Both models assume a centred
principal point; K enters only through fov_x = 2 atan(w / (2 f_x)).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Optional

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.models import moge_adapter as MA  # noqa: E402

SCRATCH = ROOT / 'DepthModelMax_Research' / '.scratch' / 'research_reset_s2_20261219'
FG_SRC = SCRATCH / 'src' / 'FoundationGeo'
FG_WEIGHTS = SCRATCH / 'weights' / 'FoundationGeo-1.1.pt'
FG_SHA256 = '029f04f3afeafc223886ae92d136f0257d8e341ec31883351123890947301ea5'
MATCHED_AREA = 1800 * 14 * 14            # internal pixel area of the V5/V6 matched protocol


def _focal_from_fov(fov_x: float, h: int, w: int, device) -> torch.Tensor:
    a = w / h
    return torch.tensor([a / (1 + a * a) ** 0.5 / math.tan(math.radians(fov_x) / 2)], device=device)


class MoGe2:
    patch = 14

    def __init__(self, name: str, device: str, tokens: int = 1800):
        self.model, self.info = MA.load_moge2(name, device, verify=True)
        self.name, self.device, self.tokens = name, device, tokens
        self.sha256 = self.info['sha256']

    @torch.no_grad()
    def predict(self, img: torch.Tensor, fov_x: Optional[float] = None, K=None) -> Dict[str, torch.Tensor]:
        enc = MA.encode(self.model, img, self.tokens)
        dec = MA.decode(self.model, enc)
        fx = None if fov_x is None else torch.tensor([fov_x], device=img.device)
        r = MA.recover_depth(dec['points'], dec['mask'], dec['log_scale'], fov_x=fx)
        h, w = img.shape[-2:]
        return {'depth': r['depth'][0], 'valid': r['valid'][0], 'Z': r['z_rel'][0],
                'logS': dec['log_scale'][0].float().expand(h, w), 'focal': float(r['focal'][0]), 'shift': float(r['shift'][0])}


class FoundationGeo:
    patch = 16

    def __init__(self, device: str, tokens: int = MATCHED_AREA // (16 * 16), verify: bool = True):
        MA.add_pinned_moge()
        import utils3d_moge
        sys.modules.setdefault('utils3d', utils3d_moge)        # FoundationGeo imports `utils3d`; the pinned copy is API-compatible
        if str(FG_SRC) not in sys.path:
            sys.path.insert(0, str(FG_SRC))
        if verify:
            sha = MA.sha256_file(FG_WEIGHTS)
            if sha != FG_SHA256:
                raise RuntimeError(f'FoundationGeo checkpoint checksum mismatch: {sha}')
        from foundationgeo.model.v1 import FoundationGeo as FG
        self.model = FG.from_pretrained(str(FG_WEIGHTS)).to(device).eval()      # torch.load(weights_only=True) inside
        self.name, self.device, self.tokens, self.sha256 = 'foundationgeo-1.1', device, tokens, FG_SHA256
        self.params = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def predict(self, img: torch.Tensor, fov_x: Optional[float] = None, K=None) -> Dict[str, torch.Tensor]:
        from foundationgeo.utils.geometry_torch import recover_focal_shift
        out = self.model.forward(img, self.tokens)
        points = out['points'].float()                                  # ray-corrected relative point map (B,H,W,3)
        mask_bin = out['mask'].float() > self.model.mask_threshold
        h, w = img.shape[-2:]
        if fov_x is None:
            focal, shift = recover_focal_shift(points, mask_bin)
        else:
            focal = _focal_from_fov(fov_x, h, w, img.device)
            _, shift = recover_focal_shift(points, mask_bin, focal=focal)
        Z = points[0, ..., 2] + shift[0]                                 # planar relative depth (force_projection keeps z)
        S = out['scalefield'][0, ..., 0].float()
        depth = Z * S                                                    # == infer()['depth_metric']
        valid = mask_bin[0] & (Z > 0) & torch.isfinite(depth)
        return {'depth': depth, 'valid': valid, 'Z': Z, 'logS': torch.log(S.clamp_min(1e-12)),
                'focal': float(focal[0]), 'shift': float(shift[0])}


DA3_SRC = SCRATCH / 'src' / 'Depth-Anything-3' / 'src'
DA3_LIBS = SCRATCH / 'pylibs'
DA3_WEIGHTS = SCRATCH / 'weights' / 'DA3METRIC-LARGE.safetensors'
DA3_SHA256 = 'bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776'


class DA3Metric:
    """Depth Anything 3 metric (DA3METRIC-LARGE).  Requires intrinsics: metric depth = canonical depth * f / 300 with f the
    mean pixel focal of the processed image (upstream README / utils.alignment.apply_metric_scaling).  Preprocessing follows
    upstream InputProcessor: longest side -> 504 (cv2 INTER_AREA when shrinking, INTER_CUBIC when enlarging), each side
    rounded to the nearest multiple of 14, ImageNet normalisation.  Unknown-intrinsics regime: not applicable."""
    patch = 14

    def __init__(self, device: str, process_res: int = 504, verify: bool = True):
        for p in (DA3_LIBS, DA3_SRC):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        if verify and MA.sha256_file(DA3_WEIGHTS) != DA3_SHA256:
            raise RuntimeError('DA3 checkpoint checksum mismatch')
        from safetensors.torch import load_file
        from depth_anything_3.cfg import create_object, load_config
        net = create_object(load_config(str(DA3_SRC / 'depth_anything_3' / 'configs' / 'da3metric-large.yaml')))
        sd = load_file(str(DA3_WEIGHTS))
        sd = {k[len('model.'):] if k.startswith('model.') else k: v for k, v in sd.items()}
        net.load_state_dict(sd, strict=True)
        self.model = net.to(device).eval()
        self.name, self.device, self.tokens, self.sha256, self.process_res = 'da3metric-large', device, process_res, DA3_SHA256, process_res
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def predict(self, img: torch.Tensor, fov_x: Optional[float] = None, K=None) -> Optional[Dict[str, torch.Tensor]]:
        if K is None:
            return None
        import cv2
        import numpy as np
        h, w = img.shape[-2:]
        arr = (img[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        sc = self.process_res / max(h, w)
        nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
        arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_CUBIC if sc > 1 else cv2.INTER_AREA)
        pw, ph = max(14, int(round(nw / 14)) * 14), max(14, int(round(nh / 14)) * 14)
        if (pw, ph) != (nw, nh):
            arr = cv2.resize(arr, (pw, ph), interpolation=cv2.INTER_CUBIC)
        x = torch.from_numpy(arr).permute(2, 0, 1)[None].float().div(255).to(self.device)
        x = ((x - self.mean) / self.std)[:, None]
        canon = self.model(x)['depth'][0, 0].float()                                    # (ph, pw)
        f_proc = 0.5 * (float(K[0, 0]) * pw / w + float(K[1, 1]) * ph / h)
        Z = torch.nn.functional.interpolate(canon[None, None], (h, w), mode='bilinear', align_corners=False)[0, 0]
        logS = torch.full_like(Z, math.log(f_proc / 300.0))
        depth = Z * (f_proc / 300.0)
        valid = torch.isfinite(depth) & (depth > 0)
        a = w / h
        focal_rel = float(K[0, 0]) / w * 2 * a / (1 + a * a) ** 0.5                     # MoGe convention, for reporting
        return {'depth': depth, 'valid': valid, 'Z': Z, 'logS': logS, 'focal': focal_rel, 'shift': 0.0}


UD_SRC = SCRATCH / 'src' / 'UniDepth'
UD_WEIGHTS = SCRATCH / 'weights' / 'unidepth-v2-vitl14.safetensors'
UD_CONFIG = SCRATCH / 'weights' / 'unidepth-v2-vitl14.config.json'
UD_SHA256 = 'ba73d3de735302ccc64a50f1e557122050c4b1893e6060b28dba05d6af3e67c6'


class UniDepthV2:
    """UniDepthV2-L (CC BY-NC 4.0).  Self-prompting camera module; predicts camera rays and log-depth.  We use its
    planar `depth` output (verified equal to points[..., 2]; `radius` is the Euclidean range and is NOT used).  Regime U:
    no camera given; regime K: the view's intrinsics are passed as `camera`.  No separable scale pathway: logS := 0."""
    patch = 14

    def __init__(self, device: str, verify: bool = True):
        import json as _json
        import types as _types
        from research_reset.training import compat
        if 'unidepth' not in compat._FutureAnnotationsLoader.PREFIXES:
            compat._FutureAnnotationsLoader.PREFIXES = compat._FutureAnnotationsLoader.PREFIXES + ('unidepth',)
        compat.install()
        sys.modules.setdefault('wandb', _types.ModuleType('wandb'))
        for p in (DA3_LIBS, UD_SRC):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        if verify and MA.sha256_file(UD_WEIGHTS) != UD_SHA256:
            raise RuntimeError('UniDepthV2 checkpoint checksum mismatch')
        from safetensors.torch import load_file
        from unidepth.models import UniDepthV2 as UD
        m = UD(_json.loads(UD_CONFIG.read_text()))
        m.load_state_dict(load_file(str(UD_WEIGHTS)), strict=True)
        self.model = m.to(device).eval()
        self.name, self.device, self.tokens, self.sha256 = 'unidepth-v2-vitl14', device, None, UD_SHA256

    @torch.no_grad()
    def predict(self, img: torch.Tensor, fov_x: Optional[float] = None, K=None) -> Dict[str, torch.Tensor]:
        rgb = (img[0].clamp(0, 1) * 255).round().to(torch.uint8)
        cam = None if K is None else torch.as_tensor(K, dtype=torch.float32, device=img.device)
        out = self.model.infer(rgb, cam)
        depth = out['depth'][0, 0].float()
        h, w = depth.shape
        a = w / h
        fx = float(out['intrinsics'][0, 0, 0])
        return {'depth': depth, 'valid': torch.isfinite(depth) & (depth > 0), 'Z': depth, 'logS': torch.zeros_like(depth),
                'focal': fx / w * 2 * a / (1 + a * a) ** 0.5, 'shift': 0.0, 'planar_check': float((out['points'][0, 2] - out['depth'][0, 0]).abs().max())}


MA.CHECKPOINTS.setdefault('metricanything', SCRATCH / 'weights' / 'metricanything_student_pointmap.pt')   # MoGe-2 ViT-L format
MA_SHA256 = 'f3b49bf78bc2699e79a7c8a53498d4520b30d2c1620c5c4f6f02cc7e94229d58'


def load(name: str, device: str):
    if name == 'unidepthv2':
        return UniDepthV2(device)
    if name == 'metricanything':
        m = MoGe2('metricanything', device)
        if m.sha256 != MA_SHA256:
            raise RuntimeError('MetricAnything checkpoint checksum mismatch')
        return m
    if name == 'da3metric':
        return DA3Metric(device)
    if name in ('moge2_vitb', 'moge2_vitl'):
        return MoGe2(name, device)
    if name == 'foundationgeo':
        return FoundationGeo(device)
    raise ValueError(name)
