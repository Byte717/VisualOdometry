"""The eight configurable GPSD loss terms (torch). Each term is masked, normalised per image, finite-checked and
independently unit tested (``tests/test_losses.py``). Weights come from ``config.LossWeights``; a term with weight 0 is
not computed at all.

batch keys: ``gt`` (B,H,W) meters, ``gt_mask`` (B,H,W) bool, ``teacher`` (B,H,W) meters (0 invalid), ``teacher_normal``
(B,3,H,W) or None, ``K`` (B,4) pixels, ``k_ok`` (B,) bool (calibration exists for the sample's dataset).
out keys (``gpsd.GPSDStudent.forward``): ``log_depth`` (final), ``log_depth_base``, ``delta_global``, ``delta_local``,
``gate``, ``gate_logit``.

Normalisation: every term is the mean over the images that have enough valid pixels of the per-image mean over valid
pixels, so images with few valid pixels do not dominate and a batch with no valid pixels yields exactly 0.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .config import LossWeights
from .geometry import log_depth_gradients, normals_from_depth

MIN_PIXELS = 64
LOG_EPS = 1e-3


def _image_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over images of the per-image masked mean (images with < MIN_PIXELS valid pixels are ignored; 0 if none)."""
    m = mask.float()
    n = m.flatten(1).sum(1)
    per = (x * m).flatten(1).sum(1) / n.clamp_min(1.0)
    keep = (n >= MIN_PIXELS).float()
    return (per * keep).sum() / keep.sum().clamp_min(1.0)


def _log(depth: torch.Tensor) -> torch.Tensor:
    return torch.log(depth.clamp_min(LOG_EPS))


def loss_gt(out: Dict[str, Any], b: Dict[str, Any]) -> torch.Tensor:
    """1. Metric log-depth L1 against ground truth (on every GT-valid pixel)."""
    return _image_mean((out['log_depth'] - _log(b['gt'])).abs(), b['gt_mask'])


def loss_teacher(out: Dict[str, Any], b: Dict[str, Any]) -> torch.Tensor:
    """2. Teacher/student log-depth consistency on the teacher's valid pixels."""
    tm = b['teacher'] > 0
    return _image_mean((out['log_depth'] - _log(b['teacher'])).abs(), tm)


def target_depth(b: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Structure target: ground truth where valid, otherwise the teacher. Returns (depth, mask)."""
    gm = b['gt_mask']
    tm = (b['teacher'] > 0) & ~gm
    return torch.where(gm, b['gt'], b['teacher']), gm | tm


def loss_structure(out: Dict[str, Any], b: Dict[str, Any]) -> torch.Tensor:
    """3. Scale-invariant relative structure: L1 of the mean-centred log-depth difference (global scale cancels)."""
    tgt, m = target_depth(b)
    d = out['log_depth'] - _log(tgt)
    mf = m.float()
    mean = (d * mf).flatten(1).sum(1) / mf.flatten(1).sum(1).clamp_min(1.0)
    return _image_mean((d - mean[:, None, None]).abs(), m)


def loss_edge(out: Dict[str, Any], b: Dict[str, Any], edge_scale: float = 0.2, edge_gain: float = 4.0) -> torch.Tensor:
    """4. Edge-aware depth-gradient consistency: |grad log d_pred - grad log d_target|, weighted up where the target has a
    strong gradient (depth discontinuity), over pixel pairs that are both valid in the target."""
    tgt, m = target_depth(b)
    lp, lt = out['log_depth'][:, None], _log(tgt)[:, None]
    total, count = lp.new_zeros(()), lp.new_zeros(())
    for gp, gt_, a, c in zip(log_depth_gradients(lp), log_depth_gradients(lt),
                             (m[:, None, :, 1:], m[:, None, 1:, :]), (m[:, None, :, :-1], m[:, None, :-1, :])):
        pair = (a & c).float()
        w = 1.0 + edge_gain * (gt_.abs() / edge_scale).clamp(0, 1)
        total = total + ((gp - gt_).abs() * w * pair).sum()
        count = count + (w * pair).sum()
    return total / count.clamp_min(1.0)


def _facing(n: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Flip normals to face the camera (n . ray < 0) so teacher and depth-derived normals share one convention."""
    B, _, H, W = n.shape
    v, u = torch.meshgrid(torch.arange(H, device=n.device, dtype=torch.float32), torch.arange(W, device=n.device, dtype=torch.float32), indexing='ij')
    fx, fy, cx, cy = (K[:, i].view(B, 1, 1).float() for i in range(4))
    ray = torch.stack([(u[None] - cx) / fx, (v[None] - cy) / fy, torch.ones_like(u)[None].expand(B, -1, -1)], 1)
    return torch.where((n * ray).sum(1, keepdim=True) > 0, -n, n)


def loss_normal(out: Dict[str, Any], b: Dict[str, Any]) -> torch.Tensor:
    """5. Surface-normal alignment (1 - cos). Target: teacher normals where valid, else normals of the GT depth.
    Only for samples with a documented calibration; 0 if there is none."""
    ok = b['k_ok']
    if not bool(ok.any()):
        return out['log_depth'].sum() * 0.0
    K = b['K'][ok]
    pred = out['log_depth'][ok].exp()[:, None]
    n_p, v_p = normals_from_depth(pred, K)
    n_g, v_g = normals_from_depth(b['gt'][ok][:, None], K, b['gt_mask'][ok][:, None])
    tgt, valid = n_g, v_g
    tn = b.get('teacher_normal')
    if tn is not None:
        tn = _facing(tn[ok].float(), K)
        tvalid = (b['teacher'][ok][:, None] > 0) & (tn.norm(dim=1, keepdim=True) > 0.5) & ~v_g
        tgt, valid = torch.where(tvalid, tn, n_g), v_g | tvalid
    both = (v_p & valid)[:, 0]
    return _image_mean(1.0 - (n_p * tgt).sum(1).clamp(-1, 1), both)


def loss_calib(out: Dict[str, Any], b: Dict[str, Any]) -> torch.Tensor:
    """6. Metric calibration: |median log(pred) - median log(gt)| per image (the global scale error)."""
    errs = []
    for lp, g, m in zip(out['log_depth'], _log(b['gt']), b['gt_mask']):
        if int(m.sum()) >= MIN_PIXELS:
            errs.append((lp[m].median() - g[m].median()).abs())
    return torch.stack(errs).mean() if errs else out['log_depth'].sum() * 0.0


def risk_target(log_before: torch.Tensor, delta_local: torch.Tensor, gt: torch.Tensor, gt_mask: torch.Tensor,
                margin: float = 2e-3, window: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
    """TRAINING-ONLY target for the gate: 1 where applying the proposed local residual lowers the (window-smoothed)
    log-depth error against ground truth by more than ``margin``. All inputs are detached by the caller. Also returns
    the pixel weight: pixels where the proposal is ~0 carry no information about benefit and get ~0 weight (this is what
    prevents the trivial all-zero gate at initialisation)."""
    lg = _log(gt)[:, None]
    m = gt_mask[:, None].float()
    pool = lambda x: F.avg_pool2d(x * m, window, 1, window // 2) / F.avg_pool2d(m, window, 1, window // 2).clamp_min(1e-6)
    before = pool((log_before[:, None] - lg).abs())
    after = pool((log_before[:, None] + delta_local - lg).abs())
    target = ((before - after) > margin).float()
    weight = (delta_local.abs() / 0.02).clamp(0, 1) * m
    return target, weight


def loss_risk(out: Dict[str, Any], b: Dict[str, Any]) -> torch.Tensor:
    """7. Correction-risk calibration: BCE of the gate logit against ``risk_target`` (class-balanced, weighted by |proposal|)."""
    if out.get('gate_logit') is None or out.get('delta_local') is None:
        return out['log_depth'].sum() * 0.0
    before = (out['log_depth_base'] + out['delta_global'][:, None, None]).detach()
    target, weight = risk_target(before, out['delta_local'].detach(), b['gt'], b['gt_mask'])
    pos = (target * weight).sum()
    neg = ((1 - target) * weight).sum()
    pw = (neg / pos.clamp_min(1.0)).clamp(0.25, 4.0)
    wt = weight * (1 + (pw - 1) * target)
    bce = F.binary_cross_entropy_with_logits(out['gate_logit'].float(), target, reduction='none')
    return (bce * wt).sum() / wt.sum().clamp_min(1.0)


def loss_reg(out: Dict[str, Any], b: Dict[str, Any]) -> torch.Tensor:
    """8. Bounded residual regularisation: mean |delta_local| (valid pixels) + 0.5 * mean delta_global^2."""
    r = 0.5 * out['delta_global'].float().pow(2).mean()
    if out.get('delta_local') is not None:
        r = r + (out['delta_local'][:, 0].abs() * (out['gate'][:, 0] if out.get('gate') is not None else 1.0)).mean()
    return r


TERMS = {'gt': loss_gt, 'teacher': loss_teacher, 'structure': loss_structure, 'edge': loss_edge, 'normal': loss_normal,
         'calib': loss_calib, 'risk': loss_risk, 'reg': loss_reg}


def compute(out: Dict[str, Any], batch: Dict[str, Any], w: LossWeights) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], List[str]]:
    """(total, unweighted parts, names of non-finite terms). Terms with weight 0 are skipped entirely."""
    parts: Dict[str, torch.Tensor] = {}
    total = out['log_depth'].sum() * 0.0
    bad: List[str] = []
    for name, fn in TERMS.items():
        wt = float(getattr(w, name))
        if wt == 0.0:
            continue
        v = fn(out, batch)
        parts[name] = v
        if not bool(torch.isfinite(v)):
            bad.append(name)
            continue
        total = total + wt * v
    return total, parts, bad


def gradient_diagnostics(parts: Dict[str, torch.Tensor], w: LossWeights, params: List[torch.Tensor]) -> Dict[str, Dict[str, float]]:
    """Per-term value, weighted value and gradient norm over ``params`` (autograd.grad on retained graphs: call sparingly)."""
    out: Dict[str, Dict[str, float]] = {}
    params = [p for p in params if p.requires_grad]
    for name, v in parts.items():
        wt = float(getattr(w, name))
        entry = {'value': float(v.detach()), 'weighted': wt * float(v.detach()), 'weight': wt}
        if params and v.requires_grad and bool(torch.isfinite(v)):
            grads = torch.autograd.grad(wt * v, params, retain_graph=True, allow_unused=True)
            sq = sum(float(g.detach().float().pow(2).sum()) for g in grads if g is not None)
            entry['grad_norm'] = sq ** 0.5
        out[name] = entry
    return out


def scale_bias_stats(delta_global: torch.Tensor, log_base: torch.Tensor, gt: torch.Tensor, gt_mask: torch.Tensor) -> Dict[str, float]:
    """Relationship of the learned global correction to the ACTUAL scale bias of the base prediction (per image):
    needed = median log gt - median log base. Reports mean/std of delta, of needed, their correlation and the residual."""
    needed, d = [], []
    for lb, g, m, dg in zip(log_base, _log(gt), gt_mask, delta_global):
        if int(m.sum()) >= MIN_PIXELS:
            needed.append(float(g[m].median() - lb[m].median()))
            d.append(float(dg))
    if not needed:
        return {}
    n, dd = torch.tensor(needed), torch.tensor(d)
    corr = float(torch.corrcoef(torch.stack([n, dd]))[0, 1]) if len(needed) > 2 and float(n.std()) > 1e-6 and float(dd.std()) > 1e-6 else float('nan')
    return {'delta_mean': float(dd.mean()), 'delta_std': float(dd.std()) if len(d) > 1 else 0.0, 'needed_mean': float(n.mean()),
            'needed_std': float(n.std()) if len(d) > 1 else 0.0, 'corr_delta_needed': corr, 'residual_abs': float((n - dd).abs().mean())}


def gate_stats(gate: Optional[torch.Tensor]) -> Dict[str, float]:
    """Gate distribution and collapse flags (collapse = nearly all pixels at 0 or at 1)."""
    if gate is None:
        return {}
    g = gate.detach().float()
    mean = float(g.mean())
    ent = float(-(g * g.clamp_min(1e-6).log() + (1 - g) * (1 - g).clamp_min(1e-6).log()).mean() / 0.6931)
    return {'mean': mean, 'frac_gt_half': float((g > 0.5).float().mean()), 'p10': float(g.flatten().kthvalue(max(1, g.numel() // 10)).values),
            'p90': float(g.flatten().kthvalue(max(1, 9 * g.numel() // 10)).values), 'entropy_norm': ent,
            'collapsed': bool(mean < 0.02 or mean > 0.98)}
