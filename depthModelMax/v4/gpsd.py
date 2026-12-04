"""GPSD-V4: Geometry-Preserving Selective Distillation student. torch only (+ the official ``moge`` package, lazily).

A research hypothesis, not an established result. The pretrained MoGe-2 student is wrapped, never rewritten:

    log_depth_final = log_depth_base + delta_global + gate * delta_local

* ``log_depth_base``: the unmodified student's metric depth (affine point map z + shift, times the predicted metric
  scale: exactly what ``MoGeModel.infer`` returns), differentiable in the points/scale (the focal/shift solve is not,
  as in MoGe itself).
* ``delta_global`` (B,): bounded (max_global * tanh) global log-scale correction from pooled pretrained features
  (class token, coarse neck map, base-depth statistics, optional normalised intrinsics).
* ``delta_local`` (B,1,H,W): bounded spatially varying log-depth residual at neck resolution, bilinearly upsampled.
* ``gate`` in (0,1): from inference-available features only. 'always' = 1; 'gated' = sigmoid(gate logit); 'none' = no branch.

Every correction output layer is ZERO-initialised, so a fresh model returns the unmodified student prediction EXACTLY
(``delta`` are exact zeros, not approximately zero). ``tests/test_gpsd.py`` checks it on tiny tensors;
``preflight`` checks it against the official ``MoGeModel.infer`` on a real image.

No ground truth is read anywhere in this module; supervision lives in ``losses.py`` / ``train.py``.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .estimators import MetricDepthEstimator, Prediction, check_intrinsics, finish, to_rgb01
except ImportError:                               # exported artifact: estimators.py sits next to this file
    from estimators import MetricDepthEstimator, Prediction, check_intrinsics, finish, to_rgb01  # type: ignore

Solver = Callable[..., Tuple[torch.Tensor, torch.Tensor]]


def default_solver() -> Solver:
    from moge.utils.geometry_torch import recover_focal_shift
    return recover_focal_shift


# ---------------------------------------------------------------------------
# Pure tensor helpers (testable without MoGe)
# ---------------------------------------------------------------------------

def focal_from_fov(fov_x_deg: Any, aspect: float, like: torch.Tensor) -> torch.Tensor:
    """MoGe's focal convention (relative to half the image diagonal) from a horizontal FoV in degrees."""
    fov = torch.as_tensor(fov_x_deg, dtype=like.dtype, device=like.device)
    return aspect / (1 + aspect ** 2) ** 0.5 / torch.tan(torch.deg2rad(fov / 2))


def depth_from_output(out: Dict[str, torch.Tensor], fov_x: Any = None, solver: Optional[Solver] = None,
                      mask_threshold: float = 0.5) -> Dict[str, torch.Tensor]:
    """Metric depth from a MoGe-2 ``forward`` output, replicating ``MoGeModel.infer`` (force_projection leaves z unchanged).

    depth = (points_z + shift) * metric_scale, valid = mask > 0.5 and z > 0. The shift (and the focal when ``fov_x`` is
    None) is solved on detached points; gradients flow through points_z and metric_scale."""
    solver = solver or default_solver()
    points = out['points'].float()
    B, H, W, _ = points.shape
    mask = out['mask'].float() > mask_threshold
    with torch.no_grad():
        if fov_x is None:
            focal, shift = solver(points.detach(), mask)
        else:
            focal = focal_from_fov(fov_x, W / H, points)
            if focal.ndim == 0:
                focal = focal[None].expand(B)
            _, shift = solver(points.detach(), mask, focal=focal)
    z = points[..., 2] + shift.to(points)[:, None, None]
    depth = z * out['metric_scale'].float()[:, None, None]
    valid = mask & (z > 0) & torch.isfinite(depth)
    return {'depth': depth, 'valid': valid, 'z': z, 'shift': shift, 'focal': focal}


def image_median(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Per-image median of x over valid pixels: (B,). NaN-free: images without valid pixels give 0."""
    out = []
    for xi, vi in zip(x.flatten(1), valid.flatten(1)):
        out.append(xi[vi].median() if bool(vi.any()) else xi.new_zeros(()))
    return torch.stack(out)


# ---------------------------------------------------------------------------
# Correction heads
# ---------------------------------------------------------------------------

def _zero_(layer: nn.Module) -> None:
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class GlobalCalibration(nn.Module):
    """MLP on pooled features -> bounded scalar log-scale correction. Output layer zero-initialised."""

    def __init__(self, in_dim: int, hidden: int, max_log: float) -> None:
        super().__init__()
        self.max_log = float(max_log)
        self.norm = nn.LayerNorm(in_dim)
        self.fc1, self.fc2, self.out = nn.Linear(in_dim, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, 1)
        _zero_(self.out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(self.norm(x)))
        return self.max_log * torch.tanh(self.out(F.gelu(self.fc2(h)))).squeeze(-1)


class LocalCorrection(nn.Module):
    """Small conv head at neck resolution -> (bounded log residual, gate logit). Residual conv zero-initialised;
    the gate conv has a configurable bias (the residual is zero at init whatever the gate says)."""

    def __init__(self, in_ch: int, hidden: int, max_log: float, gated: bool, gate_bias: float) -> None:
        super().__init__()
        self.max_log, self.gated = float(max_log), bool(gated)
        groups = 8 if hidden % 8 == 0 else 1
        self.body = nn.Sequential(nn.Conv2d(in_ch, hidden, 3, padding=1), nn.GroupNorm(groups, hidden), nn.GELU(),
                                  nn.Conv2d(hidden, hidden, 3, padding=1), nn.GroupNorm(groups, hidden), nn.GELU())
        self.delta = nn.Conv2d(hidden, 1, 1)
        _zero_(self.delta)
        self.gate = None
        if gated:
            self.gate = nn.Conv2d(hidden, 1, 1)
            nn.init.normal_(self.gate.weight, std=1e-3)
            nn.init.constant_(self.gate.bias, float(gate_bias))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.body(x)
        delta = self.max_log * torch.tanh(self.delta(h))
        return delta, (self.gate(h) if self.gate is not None else None)


class CorrectionHeads(nn.Module):
    """The two optional external correction modules. ``cls_dim`` / ``neck0_dim`` / ``local_dim`` are measured from the
    wrapped student (dummy forward), never guessed."""

    GLOBAL_EXTRA = 2 + 5          # base-depth median/std (log) + camera features

    def __init__(self, cls_dim: int, neck0_dim: int, local_dim: int, global_calib: bool, local: str, hidden: int,
                 max_global: float, max_local: float, gate_bias: float) -> None:
        super().__init__()
        self.local_mode = local
        self.global_calib = GlobalCalibration(cls_dim + neck0_dim + self.GLOBAL_EXTRA, hidden, max_global) if global_calib else None
        self.local = LocalCorrection(local_dim + 3, hidden, max_local, local == 'gated', gate_bias) if local != 'none' else None

    def forward(self, cls: torch.Tensor, neck0: torch.Tensor, neck_local: torch.Tensor, log_base: torch.Tensor,
                valid: torch.Tensor, mask_prob: torch.Tensor, cam: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        B, H, W = log_base.shape
        med = image_median(log_base.detach(), valid)
        out: Dict[str, Optional[torch.Tensor]] = {'delta_global': torch.zeros(B, device=log_base.device, dtype=log_base.dtype),
                                                  'delta_local': None, 'gate': None, 'gate_logit': None}
        if self.global_calib is not None:
            lb = log_base.detach()
            std = torch.stack([lb[b][valid[b]].std() if int(valid[b].sum()) > 1 else lb.new_zeros(()) for b in range(B)])
            x = torch.cat([cls.detach(), neck0.detach().mean((2, 3)), med[:, None], std[:, None], cam.to(lb)], 1)
            out['delta_global'] = self.global_calib(x.float())
        if self.local is not None:
            hf, wf = neck_local.shape[-2:]
            lb = torch.where(valid, log_base.detach() - med[:, None, None], torch.zeros_like(log_base))[:, None]
            dl = F.adaptive_avg_pool2d(lb, (hf, wf))
            gx = F.pad((dl[..., :, 1:] - dl[..., :, :-1]).abs(), (0, 1, 0, 0))
            gy = F.pad((dl[..., 1:, :] - dl[..., :-1, :]).abs(), (0, 0, 0, 1))
            mp = F.adaptive_avg_pool2d(mask_prob.detach()[:, None].float(), (hf, wf))
            x = torch.cat([neck_local.detach().float(), dl, gx + gy, mp], 1)
            delta, glogit = self.local(x)
            out['delta_local'] = F.interpolate(delta, (H, W), mode='bilinear', align_corners=False)
            if glogit is not None:
                glogit = F.interpolate(glogit, (H, W), mode='bilinear', align_corners=False)
                out['gate_logit'], out['gate'] = glogit, torch.sigmoid(glogit)
            else:
                out['gate'] = torch.ones_like(out['delta_local'])
        return out


def combine(log_base: torch.Tensor, heads: Dict[str, Optional[torch.Tensor]]) -> torch.Tensor:
    """log_depth_final = log_base + delta_global + gate * delta_local (the model equation, in one place)."""
    out = log_base + heads['delta_global'][:, None, None]
    if heads.get('delta_local') is not None:
        out = out + (heads['gate'] * heads['delta_local'])[:, 0]
    return out


# ---------------------------------------------------------------------------
# Student
# ---------------------------------------------------------------------------

class GPSDStudent(nn.Module):
    """MoGe-2 student + correction heads. ``base`` is a ``moge.model.v2.MoGeModel``."""

    def __init__(self, base: nn.Module, spec: Any, solver: Optional[Solver] = None) -> None:
        super().__init__()
        self.base = base
        self.spec = spec
        self.solver = solver
        self._cap: Dict[str, Any] = {}
        self._hooks = [base.scale_head.register_forward_hook(lambda m, i, o: self._cap.__setitem__('cls', i[0])),
                       base.neck.register_forward_hook(lambda m, i, o: self._cap.__setitem__('neck', o))]
        self.heads: Optional[CorrectionHeads] = None
        if spec.global_calib or spec.local != 'none':
            dims = self.measure_dims()
            self.heads = CorrectionHeads(dims['cls'], dims['neck0'], dims['local'], spec.global_calib, spec.local, spec.hidden,
                                         spec.max_global_log, spec.max_local_log, spec.gate_bias)
            dev = next(base.parameters()).device
            self.heads.to(dev)

    @torch.no_grad()
    def measure_dims(self) -> Dict[str, int]:
        """Channel counts of the captured features from a dummy forward (batch 1, 4x4 token grid)."""
        was = self.base.training
        self.base.eval()
        dev = next(self.base.parameters()).device
        self.base(torch.zeros(1, 3, 56, 56, device=dev), num_tokens=16)
        self.base.train(was)
        neck = self._cap['neck']
        lvl = min(self.spec.local_level, len(neck) - 1)
        return {'cls': int(self._cap['cls'].shape[-1]), 'neck0': int(neck[0].shape[1]), 'local': int(neck[lvl].shape[1])}

    # ---- forward ----
    def forward(self, image: torch.Tensor, num_tokens: int, fov_x: Any = None, cam: Optional[torch.Tensor] = None,
                autocast_dtype: Optional[torch.dtype] = None) -> Dict[str, Any]:
        """image (B,3,H,W) in [0,1]. ``fov_x`` (degrees; None = unknown camera) and ``cam`` (B,5 camera features, zeros if
        unknown) must describe the same camera knowledge."""
        B, _, H, W = image.shape
        ctx = torch.autocast(device_type=image.device.type, dtype=autocast_dtype) if autocast_dtype is not None else contextlib.nullcontext()
        with ctx:
            raw = self.base(image, num_tokens=num_tokens)
        d = depth_from_output(raw, fov_x, self.solver)
        valid = d['valid']
        # defined (clamped) at EVERY pixel: a prediction cannot dodge the loss by marking pixels invalid
        log_base = torch.log(d['depth'].clamp_min(1e-3))
        if self.heads is None:
            heads: Dict[str, Optional[torch.Tensor]] = {'delta_global': torch.zeros(B, device=image.device, dtype=log_base.dtype),
                                                        'delta_local': None, 'gate': None, 'gate_logit': None}
        else:
            neck = self._cap['neck']
            lvl = min(self.spec.local_level, len(neck) - 1)
            cam = cam if cam is not None else torch.zeros(B, 5, device=image.device)
            heads = self.heads(self._cap['cls'].float(), neck[0].float(), neck[lvl].float(), log_base, valid,
                               raw['mask'].float(), cam)
        log_final = combine(log_base, heads)
        self._cap.clear()
        raw_depth_valid = torch.isfinite(d['depth']) & (d['depth'] > 0)
        return {'log_depth_base': log_base, 'log_depth': log_final, 'valid': valid, 'raw_depth_valid': raw_depth_valid,
                'mask_prob': raw['mask'], 'normal': raw.get('normal'),
                'metric_scale': raw['metric_scale'], **heads}

    # ---- parameter groups ----
    def groups(self) -> Dict[str, List[Tuple[str, nn.Parameter]]]:
        g: Dict[str, List[Tuple[str, nn.Parameter]]] = {'calib': [], 'local': [], 'heads': [], 'encoder': []}
        for name, p in self.named_parameters():
            if name.startswith('heads.global_calib'):
                g['calib'].append((name, p))
            elif name.startswith('heads.local'):
                g['local'].append((name, p))
            elif name.startswith('base.encoder.backbone'):
                g['encoder'].append((name, p))
            elif name.startswith('base.'):
                g['heads'].append((name, p))
        return g

    def encoder_block_params(self, k: int) -> List[Tuple[str, nn.Parameter]]:
        """Top-k ViT blocks and the final norm of the backbone."""
        if k <= 0:
            return []
        blocks = self.base.encoder.backbone.blocks
        keep = tuple(f'base.encoder.backbone.blocks.{i}.' for i in range(len(blocks) - k, len(blocks))) if k > 0 else ()
        return [(n, p) for n, p in self.groups()['encoder'] if n.startswith(keep) or (k > 0 and n.startswith('base.encoder.backbone.norm'))]

    def configure_trainable(self, train: Any) -> Dict[str, Any]:
        """Freeze everything, then unfreeze ``train.train_groups`` and the top ``train.encoder_blocks`` ViT blocks.
        Returns the optimizer parameter groups (discriminative learning rates) and a parameter-count report."""
        for p in self.parameters():
            p.requires_grad_(False)
        g = self.groups()
        lr = {'calib': train.lr_new, 'local': train.lr_new, 'heads': train.lr_heads}
        out = []
        for name in train.train_groups:
            for _, p in g[name]:
                p.requires_grad_(True)
            if g[name]:
                out.append({'params': [p for _, p in g[name]], 'lr': lr[name], 'name': name})
        enc = self.encoder_block_params(train.encoder_blocks)
        for _, p in enc:
            p.requires_grad_(True)
        if enc:
            out.append({'params': [p for _, p in enc], 'lr': train.lr_encoder, 'name': 'encoder_top'})
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        new = sum(p.numel() for _, p in g['calib'] + g['local'])
        return {'param_groups': out, 'total_parameters': total, 'trainable_parameters': trainable, 'new_module_parameters': new}

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()


def cam_features_batch(Ks: Sequence[Optional[Tuple[float, float, float, float]]], height: int, width: int,
                       device: torch.device) -> Tuple[torch.Tensor, Optional[List[float]]]:
    """(B,5) camera feature rows and the per-image fov_x (degrees) when EVERY camera is known, else (zeros, None)."""
    if any(k is None for k in Ks):
        return torch.zeros(len(Ks), 5, device=device), None
    side = float(max(height, width))
    rows, fovs = [], []
    for fx, fy, cx, cy in Ks:
        rows.append([math.log(fx / side), math.log(fy / side), cx / width - 0.5, cy / height - 0.5, 1.0])
        fovs.append(math.degrees(2 * math.atan(width / (2 * fx))))
    return torch.tensor(rows, device=device), fovs


# ---------------------------------------------------------------------------
# Inference estimator (also used by the exported artifact)
# ---------------------------------------------------------------------------

class GPSDEstimator(MetricDepthEstimator):
    """Single-image metric depth from a (fine-tuned) GPSD student. No teacher is loaded or needed."""

    def __init__(self, student: GPSDStudent, device: torch.device, num_tokens: int = 1800, use_fp16: bool = True,
                 name: str = 'gpsd') -> None:
        self.student, self.device, self.num_tokens, self.name = student.to(device).eval(), device, num_tokens, name
        self.use_fp16 = use_fp16 and device.type == 'cuda'

    def modules(self):
        return [self.student]

    @torch.no_grad()
    def predict(self, image: Any, intrinsics: Optional[Tuple[float, float, float, float]] = None) -> Prediction:
        return self._predict(image, intrinsics, unmasked=False)

    @torch.no_grad()
    def predict_for_evaluation(self, image: Any, intrinsics: Optional[Tuple[float, float, float, float]] = None) -> Prediction:
        """Evaluate unmasked positive depth without changing the student's inference or architecture."""
        return self._predict(image, intrinsics, unmasked=True)

    def _predict(self, image: Any, intrinsics: Optional[Tuple[float, float, float, float]], unmasked: bool) -> Prediction:
        img = to_rgb01(image, self.device)
        h, w = img.shape[-2:]
        K = check_intrinsics(intrinsics, h, w)
        cam, fovs = cam_features_batch([K], h, w, self.device)
        out = self.student(img[None], self.num_tokens, fov_x=fovs[0] if fovs else None, cam=cam,
                           autocast_dtype=torch.float16 if self.use_fp16 else None)
        depth = out['log_depth'][0].float().exp()
        model_valid = out['valid'][0]
        valid = out['raw_depth_valid'][0] if unmasked else model_valid
        depth, valid = finish(torch.where(valid, depth, torch.zeros_like(depth)), valid, (h, w))
        meta = {'family': 'gpsd', 'camera': 'known:fov_x' if K else 'estimated:from point map', 'conversions': [],
                'raw': {'depth': out['log_depth_base'][0].float().exp().cpu(), 'unit': 'meters: unmodified student prediction'},
                'delta_global': float(out['delta_global'][0]),
                'gate_mean': float(out['gate'].mean()) if out.get('gate') is not None else None, 'input_hw': (h, w)}
        if unmasked:
            meta['model_valid_mask'] = model_valid.detach()
            meta['evaluation_policy'] = 'unmasked finite positive depth; model mask is diagnostic'
        return Prediction(depth, valid, None, meta)
