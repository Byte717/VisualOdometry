"""Standard single-image metric-depth interface and one verified adapter per pretrained family.

Self-contained on purpose (torch + numpy + the official model packages, no other V4 imports): exported artifacts
ship a copy of this file.

    depth_m, valid, confidence, meta = estimator.predict(image, intrinsics=None)

* ``image``: float tensor (3, H, W) RGB in [0, 1], or uint8/float numpy (H, W, 3) (0-255 uint8 / 0-1 float).
* ``intrinsics``: ``None`` (the default: unknown camera) or (fx, fy, cx, cy) in pixels of THIS image.
* ``depth_m``: float32 (H, W) meters, planar z-depth, finite everywhere (invalid pixels are 0); ``valid`` marks the
  pixels the model considers valid. ``confidence`` is the model's own map or None (never used for selection).
* ``meta``: raw prediction kept (``raw``), every unit conversion applied (``conversions``), the camera used
  (``camera``: 'none/estimated', 'known'), the intrinsics the model estimated, processed resolution, timings hooks.

Adapters never reinterpret canonical depth as metric depth silently (the conversion is written to ``meta``) and never
invent focal lengths: a family that requires K raises ``IntrinsicsRequired`` when it is not given.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

Intrinsics = Tuple[float, float, float, float]


class IntrinsicsRequired(RuntimeError):
    """The model cannot estimate the camera and was given none: it must not be evaluated with a guessed focal length."""


class Prediction(NamedTuple):
    depth: torch.Tensor                   # (H, W) float32 meters, 0 where invalid
    valid: torch.Tensor                   # (H, W) bool
    confidence: Optional[torch.Tensor]    # (H, W) float32 or None
    meta: Dict[str, Any]


def to_rgb01(image: Any, device: Optional[torch.device] = None) -> torch.Tensor:
    """(3, H, W) float32 in [0, 1] from a tensor or an (H, W, 3) numpy array (uint8 0-255 or float 0-1)."""
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f'expected (H, W, 3), got {arr.shape}')
        t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)
        t = t.float() / 255.0 if arr.dtype == np.uint8 else t.float()
    else:
        t = image.float()
        if t.ndim != 3 or t.shape[0] != 3:
            raise ValueError(f'expected (3, H, W), got {tuple(t.shape)}')
        if t.max() > 1.5:
            raise ValueError('tensor images must be in [0, 1]')
    if device is not None:
        t = t.to(device)
    return t


def check_intrinsics(K: Optional[Intrinsics], h: int, w: int) -> Optional[Intrinsics]:
    if K is None:
        return None
    fx, fy, cx, cy = (float(v) for v in K)
    if not (fx > 0 and fy > 0 and math.isfinite(cx) and math.isfinite(cy)):
        raise ValueError(f'invalid intrinsics {K}')
    if not (0 <= cx <= w and 0 <= cy <= h):
        raise ValueError(f'principal point ({cx}, {cy}) outside the {w}x{h} image: intrinsics refer to another resolution?')
    return fx, fy, cx, cy


def finish(depth: torch.Tensor, valid: torch.Tensor, size: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Resize a PREDICTION to the input size (bilinear on depth, nearest on the mask) and zero the invalid pixels."""
    if tuple(depth.shape[-2:]) != tuple(size):
        d = depth[None, None].float()
        depth = F.interpolate(d, size, mode='bilinear', align_corners=False)[0, 0]
        valid = F.interpolate(valid[None, None].float(), size, mode='nearest')[0, 0] > 0.5
    valid = valid & torch.isfinite(depth) & (depth > 0)
    return torch.where(valid, depth.float(), torch.zeros_like(depth, dtype=torch.float32)), valid


class MetricDepthEstimator:
    """Interface. ``predict`` must be deterministic and must not read ground truth."""

    name = 'estimator'
    requires_intrinsics = False

    def predict(self, image: Any, intrinsics: Optional[Intrinsics] = None) -> Prediction:
        raise NotImplementedError

    def parameters_count(self) -> int:
        return sum(p.numel() for m in getattr(self, 'modules', lambda: [])() for p in m.parameters())


# ---------------------------------------------------------------------------
# MoGe-2 / MoGe-3
# ---------------------------------------------------------------------------

class MoGeEstimator(MetricDepthEstimator):
    """Official ``moge.model.{v2,v3}.MoGeModel.infer``. Metric depth in meters; unknown camera = the model recovers the
    focal length from its own point map; known camera = ``fov_x`` (degrees, from fx and the image width)."""

    requires_intrinsics = False

    def __init__(self, checkpoint: Path, version: str, device: torch.device, resolution_level: int = 9,
                 num_tokens: Optional[int] = None, refine_steps: int = 3, use_fp16: Optional[bool] = None,
                 name: str = 'moge') -> None:
        if version == 'MoGe-3':
            from moge.model.v3 import MoGeModel
        elif version == 'MoGe-2':
            from moge.model.v2 import MoGeModel
        else:
            raise ValueError(f'unsupported MoGe version {version}')
        self.version, self.device, self.name = version, device, name
        self.model = MoGeModel.from_pretrained(str(checkpoint)).to(device).eval()
        self.kw: Dict[str, Any] = {'resolution_level': resolution_level, 'num_tokens': num_tokens}
        if version == 'MoGe-3':
            self.kw['refine_steps'] = refine_steps
        # official defaults: v2 infers with fp16 autocast, v3 in fp32
        self.kw['use_fp16'] = (version == 'MoGe-2') if use_fp16 is None else use_fp16

    def modules(self):
        return [self.model]

    @torch.no_grad()
    def predict(self, image: Any, intrinsics: Optional[Intrinsics] = None) -> Prediction:
        img = to_rgb01(image, self.device)
        h, w = img.shape[-2:]
        K = check_intrinsics(intrinsics, h, w)
        fov = math.degrees(2 * math.atan(w / (2 * K[0]))) if K else None
        out = self.model.infer(img, fov_x=fov, **self.kw)
        raw = out['depth']
        mask = out.get('mask')
        valid = torch.isfinite(raw) & (raw > 0)
        if mask is not None:
            valid = valid & mask
        depth, valid = finish(torch.where(valid, raw, torch.zeros_like(raw)), valid, (h, w))
        meta = {'family': 'moge', 'version': self.version, 'camera': 'known:fov_x' if K else 'estimated:from point map',
                'fov_x_deg': fov, 'raw': {'depth': raw.detach().float().cpu(), 'unit': 'meters (metric, official)'},
                'conversions': [], 'intrinsics_estimated_normalized': out['intrinsics'].detach().cpu(),
                'normal': out.get('normal'), 'kwargs': dict(self.kw), 'input_hw': (h, w)}
        return Prediction(depth, valid, None, meta)


# ---------------------------------------------------------------------------
# Depth Anything 3 Metric
# ---------------------------------------------------------------------------

class DA3MetricEstimator(MetricDepthEstimator):
    """DA3METRIC-LARGE. The network output is CANONICAL depth: metric_m = focal_px * output / 300 with focal_px the mean
    of fx and fy of K at the processed resolution. The model cannot estimate K: ``IntrinsicsRequired`` without it."""

    requires_intrinsics = True
    CANONICAL = 300.0

    def __init__(self, repo_or_dir: str, device: torch.device, process_res: int = 504, name: str = 'da3_metric') -> None:
        from depth_anything_3.api import DepthAnything3
        self.device, self.name, self.process_res = device, name, process_res
        self.model = DepthAnything3.from_pretrained(repo_or_dir).to(device).eval()

    def modules(self):
        return [self.model]

    @torch.no_grad()
    def predict(self, image: Any, intrinsics: Optional[Intrinsics] = None) -> Prediction:
        img = to_rgb01(image)
        h, w = img.shape[-2:]
        if intrinsics is None:
            raise IntrinsicsRequired('DA3 metric needs intrinsics: its metric conversion multiplies by the focal length')
        K = check_intrinsics(intrinsics, h, w)
        arr = (img.cpu().permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        pred = self.model.inference([arr], process_res=self.process_res)
        net = torch.as_tensor(pred.depth[0]).float()
        ph, pw = net.shape[-2:]
        focal = 0.5 * (K[0] * pw / w + K[1] * ph / h)
        metric = net * focal / self.CANONICAL
        conf = getattr(pred, 'conf', None)
        valid = torch.isfinite(metric) & (metric > 0)
        depth, valid = finish(torch.where(valid, metric, torch.zeros_like(metric)), valid, (h, w))
        c = None
        if conf is not None:
            c = F.interpolate(torch.as_tensor(conf[0]).float()[None, None], (h, w), mode='bilinear', align_corners=False)[0, 0]
        depth, valid = depth.to(self.device), valid.to(self.device)
        meta = {'family': 'da3', 'camera': 'known', 'processed_hw': (ph, pw), 'raw': {'depth': net.cpu(), 'unit': 'canonical'},
                'conversions': [f'metric = {focal:.3f} px (mean of fx*{pw}/{w}, fy*{ph}/{h}) * net / {self.CANONICAL:g}'],
                'focal_processed_px': float(focal), 'input_hw': (h, w)}
        return Prediction(depth, valid, c, meta)


# ---------------------------------------------------------------------------
# UniDepthV2
# ---------------------------------------------------------------------------

class UniDepthV2Estimator(MetricDepthEstimator):
    """Official ``UniDepthV2.infer``: metric depth; intrinsics are predicted when none are given."""

    requires_intrinsics = False

    def __init__(self, repo_or_dir: str, device: torch.device, resolution_level: Optional[int] = None,
                 name: str = 'unidepth_v2') -> None:
        from unidepth.models import UniDepthV2
        self.device, self.name = device, name
        self.model = UniDepthV2.from_pretrained(repo_or_dir).to(device).eval()
        if resolution_level is not None:
            self.model.resolution_level = resolution_level

    def modules(self):
        return [self.model]

    @torch.no_grad()
    def predict(self, image: Any, intrinsics: Optional[Intrinsics] = None) -> Prediction:
        img = to_rgb01(image)
        h, w = img.shape[-2:]
        K = check_intrinsics(intrinsics, h, w)
        rgb = (img * 255.0).round().to(torch.uint8).to(self.device)
        cam = None
        if K:
            fx, fy, cx, cy = K
            cam = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]], dtype=torch.float32, device=self.device)
        out = self.model.infer(rgb, cam)
        raw = out['depth'].reshape(-1, *out['depth'].shape[-2:])[0].float()
        valid = torch.isfinite(raw) & (raw > 0)
        depth, valid = finish(torch.where(valid, raw, torch.zeros_like(raw)), valid, (h, w))
        conf = out.get('confidence')
        c = None
        if conf is not None:
            c = F.interpolate(conf.float().reshape(1, 1, *conf.shape[-2:]), (h, w), mode='bilinear', align_corners=False)[0, 0].cpu()
        meta = {'family': 'unidepth', 'camera': 'known' if K else 'estimated:by model',
                'raw': {'depth': raw.cpu(), 'unit': 'meters (metric, official)'}, 'conversions': [],
                'intrinsics_estimated': out['intrinsics'].detach().cpu() if 'intrinsics' in out else None, 'input_hw': (h, w)}
        return Prediction(depth, valid, c, meta)


# ---------------------------------------------------------------------------
# Metric3D v2
# ---------------------------------------------------------------------------

class Metric3DV2Estimator(MetricDepthEstimator):
    """Metric3D v2 ViT. Canonical camera space (focal 1000 px): keep-ratio resize to 616x1064, mean-colour padding,
    un-pad, resize back, metric = canonical * fx_scaled / 1000. REQUIRES intrinsics."""

    requires_intrinsics = True
    INPUT = (616, 1064)
    CANONICAL_FOCAL = 1000.0
    PAD = (123.675, 116.28, 103.53)

    def __init__(self, checkpoint: Path, code_dir: Path, device: torch.device, config: str = 'vit.raft5.large.py',
                 name: str = 'metric3d_v2') -> None:
        sys.path.insert(0, str(code_dir))
        try:
            from mmengine import Config
        except ImportError:
            from mmcv.utils import Config  # type: ignore
        from mono.model.monodepth_model import get_configured_monodepth_model
        cfg = Config.fromfile(str(Path(code_dir) / 'mono' / 'configs' / 'HourglassDecoder' / config))
        self.device, self.name = device, name
        self.model = get_configured_monodepth_model(cfg)
        state = torch.load(str(checkpoint), map_location='cpu')['model_state_dict']
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        self.load_report = {'missing': len(missing), 'unexpected': len(unexpected)}
        if len(missing) > 0.05 * len(self.model.state_dict()):
            raise RuntimeError(f'Metric3D checkpoint does not match the model: {len(missing)} missing keys')
        self.model.to(device).eval()

    def modules(self):
        return [self.model]

    @torch.no_grad()
    def predict(self, image: Any, intrinsics: Optional[Intrinsics] = None) -> Prediction:
        img = to_rgb01(image).cpu()
        h, w = img.shape[-2:]
        if intrinsics is None:
            raise IntrinsicsRequired('Metric3D v2 needs intrinsics: its canonical-to-metric conversion uses the focal length')
        fx, fy, cx, cy = check_intrinsics(intrinsics, h, w)
        ih, iw = self.INPUT
        scale = min(ih / h, iw / w)
        nh, nw = int(h * scale), int(w * scale)
        rgb = F.interpolate((img * 255.0)[None], (nh, nw), mode='bilinear', align_corners=False)
        top, left = (ih - nh) // 2, (iw - nw) // 2
        pad = torch.tensor(self.PAD).view(1, 3, 1, 1)
        canvas = pad.expand(1, 3, ih, iw).clone()
        canvas[..., top:top + nh, left:left + nw] = rgb
        mean = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
        std = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
        x = ((canvas - mean) / std).to(self.device)
        pred, conf, out = self.model.inference({'input': x})
        net = pred.squeeze()[top:top + nh, left:left + nw].float().cpu()
        fx_s = fx * scale
        metric = net * (fx_s / self.CANONICAL_FOCAL)
        valid = torch.isfinite(metric) & (metric > 0)
        depth, valid = finish(torch.where(valid, metric, torch.zeros_like(metric)), valid, (h, w))
        depth, valid = depth.to(self.device), valid.to(self.device)
        meta = {'family': 'metric3d', 'camera': 'known', 'raw': {'depth': net.cpu(), 'unit': 'canonical (focal 1000 px)'},
                'conversions': [f'metric = canonical * fx_scaled / 1000 = canonical * {fx_s / self.CANONICAL_FOCAL:.4f} (resize factor {scale:.4f})'],
                'load_report': self.load_report, 'input_hw': (h, w)}
        return Prediction(depth, valid, None, meta)


def build_adapter(family: str, device: torch.device, checkpoint: Optional[Path] = None, version: str = '',
                  repo_or_dir: Optional[str] = None, code_dir: Optional[Path] = None, **kw: Any) -> MetricDepthEstimator:
    """Construct the adapter of a registry family (the registry-aware wrapper is ``bench.load_candidate``)."""
    if family == 'moge':
        return MoGeEstimator(Path(checkpoint), version, device, **kw)
    if family == 'da3':
        return DA3MetricEstimator(str(repo_or_dir), device, **kw)
    if family == 'unidepth':
        return UniDepthV2Estimator(str(repo_or_dir), device, **kw)
    if family == 'metric3d':
        return Metric3DV2Estimator(Path(checkpoint), Path(code_dir), device, **kw)
    raise ValueError(f'unknown family {family!r}')


def count_parameters(estimator: MetricDepthEstimator) -> int:
    return sum(p.numel() for m in estimator.modules() for p in m.parameters())
