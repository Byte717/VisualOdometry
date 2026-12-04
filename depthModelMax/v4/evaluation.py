"""Common evaluation of any ``MetricDepthEstimator`` on development-validation or held-out sets, plus selection maths.

Protocol (identical for every model; each metric names its protocol):
* GT is never resampled. The evaluable image manifest is fixed from GT before inference. A prediction must be finite,
  correctly shaped, and finite and positive at every GT-valid pixel; otherwise the candidate has incomplete coverage and no score.
* Mask = GT inside the dataset's documented range (+ the Eigen crop for NYU).
* Per-image metrics, then the mean over images of each dataset (the V3 / ZoeDepth convention); distance bands are
  pixel weighted.
* ``protocol='common'``: the image is resized to ``COMMON_SHORT`` px short side (aspect kept) before the model sees
  it; ``protocol='native'``: the cached image as stored (each adapter then applies its own recommended
  resolution). ``camera='unknown'`` passes no intrinsics; ``camera='known'`` passes the documented calibration of
  the dataset at the fed resolution (never fitted to labels).
* ``median-aligned`` metrics are a DIAGNOSTIC of shape error only, never a ranking metric.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..v2.camera import scale as scale_K
from ..v2.metrics import aligned_metrics, boundary_metrics, depth_metrics, eigen_crop_mask
from .datasets import ZOE_CAPS, EvalSet
from .estimators import IntrinsicsRequired, MetricDepthEstimator, to_rgb01
from .geometry import angular_error_deg, normals_from_depth
from .integrity import evaluation_coverage

from .selection import (SELECTION_DOMAINS, error_vs_coverage, geomean, regression_check, reliability,  # noqa: F401
                        scene_bootstrap, selection_score)

COMMON_SHORT = 384
BINS = (0.0, 2.0, 5.0, 10.0, 30.0, float('inf'))
RANGE_BANDS = {'near': (0.0, 3.0), 'mid': (3.0, 10.0), 'far': (10.0, float('inf'))}


# ---------------------------------------------------------------------------
# Per-image metrics
# ---------------------------------------------------------------------------

def image_metrics(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor, K: Optional[Tuple[float, float, float, float]],
                  extra: bool = True) -> Optional[Dict[str, float]]:
    """pred, gt (H, W) meters on the GT grid, mask (H, W) bool. None if fewer than 10 valid pixels."""
    rows = depth_metrics(pred[None], gt[None], mask[None])
    if not rows:
        return None
    r = dict(rows[0])
    m = mask & (gt > 0)
    r['log_scale'] = float(pred[m].clamp_min(1e-6).median().log() - gt[m].median().log())
    al = aligned_metrics(pred[None], gt[None], mask[None])
    if al:
        r['aligned_abs_rel'] = al[0]['abs_rel']
    if not extra:
        return r
    rel = (pred - gt).abs() / gt.clamp_min(1e-6)
    for b in range(len(BINS) - 1):
        mb = m & (gt >= BINS[b]) & (gt < BINS[b + 1])
        if mb.any():
            r[f'bin{b}_sum'], r[f'bin{b}_n'] = float(rel[mb].sum()), float(mb.sum())
    for name, (lo, hi) in RANGE_BANDS.items():
        mb = m & (gt >= lo) & (gt < hi)
        if mb.any():
            r[f'{name}_sum'], r[f'{name}_n'] = float(rel[mb].sum()), float(mb.sum())
    edges = boundary_metrics(pred[None], gt[None], mask[None])
    if edges:
        r['edge_abs_rel'], r['edge_f1'] = edges[0]['edge_abs_rel'], edges[0]['edge_f1']
    if K is not None:
        Kt = torch.tensor([K], dtype=torch.float32, device=pred.device)
        n_p, v_p = normals_from_depth(pred[None, None], Kt)
        n_g, v_g = normals_from_depth(gt[None, None], Kt, mask[None, None])
        both = (v_p & v_g)[0, 0]
        if int(both.sum()) > 100:
            ang = angular_error_deg(n_p, n_g)[0][both]
            r['normal_err_deg'] = float(ang.mean())
            r['normal_11'] = float((ang < 11.25).float().mean())
    return r


def aggregate(records: List[Dict[str, Any]], skipped: int) -> Dict[str, Any]:
    """Dataset summary from per-image records (means over images; distance bands pixel weighted; per scene)."""
    out: Dict[str, Any] = {'images': len(records), 'skipped_images': skipped}
    if not records:
        return out
    keys = ['abs_rel', 'sq_rel', 'rmse', 'mae', 'log_rmse', 'silog', 'd1', 'd2', 'd3', 'aligned_abs_rel', 'edge_abs_rel', 'edge_f1',
            'normal_err_deg', 'normal_11', 'pred_valid_fraction', 'model_mask_valid_fraction',
            'abs_rel_zoe_cap', 'rmse_zoe_cap', 'd1_zoe_cap']
    for k in keys:
        v = [r[k] for r in records if k in r]
        if any(not math.isfinite(x) for x in v):
            raise ValueError(f'nonfinite {k} in evaluation records')
        if v:
            out[k] = float(np.mean(v))
    ls = np.array([r['log_scale'] for r in records if 'log_scale' in r])
    if ls.size:
        out['scale_bias'] = float(np.exp(ls.mean()) - 1)       # mean per-image log metric-scale error, as a ratio - 1
        out['scale_spread_log'] = float(ls.std())
        out['scale_err_abs_log'] = float(np.abs(ls).mean())
    bands = {}
    for b in range(len(BINS) - 1):
        s = sum(r.get(f'bin{b}_sum', 0.0) for r in records)
        n = sum(r.get(f'bin{b}_n', 0.0) for r in records)
        if n:
            bands[f'{BINS[b]:g}-{BINS[b + 1]:g}m'] = s / n
    out['abs_rel_by_distance'] = bands
    out['abs_rel_by_range'] = {k: sum(r.get(f'{k}_sum', 0.0) for r in records) / max(1.0, sum(r.get(f'{k}_n', 0.0) for r in records))
                               for k in RANGE_BANDS if any(f'{k}_n' in r for r in records)}
    per: Dict[str, List[float]] = {}
    for r in records:
        per.setdefault(str(r.get('scene')), []).append(r['abs_rel'])
    out['per_scene_abs_rel'] = {s: float(np.mean(v)) for s, v in sorted(per.items())}
    out['scenes'] = len(per)
    return out


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

def feed_image(rgb_u8: np.ndarray, protocol: str, K_cache: Optional[Tuple[float, float, float, float]], device: torch.device,
               short: int = COMMON_SHORT) -> Tuple[torch.Tensor, Optional[Tuple[float, float, float, float]]]:
    """The image the estimator sees and the matching intrinsics (exact pinhole update for the resize)."""
    img = to_rgb01(rgb_u8, device)
    if protocol == 'native':
        return img, K_cache
    if protocol != 'common':
        raise ValueError(f'unknown protocol {protocol!r}')
    H, W = img.shape[-2:]
    s = short / min(H, W)                                   # short side -> ``short`` (portrait inputs too)
    h2, w2 = max(1, int(round(H * s))), max(1, int(round(W * s)))
    if (h2, w2) != (H, W):
        img = F.interpolate(img[None], (h2, w2), mode='bilinear', antialias=True, align_corners=False)[0].clamp(0, 1)
    K = scale_K(K_cache, w2 / W, h2 / H) if K_cache is not None else None
    return img, K


@torch.no_grad()
def evaluate_set(estimator: MetricDepthEstimator, eset: EvalSet, protocol: str, camera: str, device: torch.device,
                 max_images: Optional[int] = None, keep_per_image: bool = True, extra: bool = True,
                 stopper: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
    """Evaluate on one set. ``camera='known'`` needs the dataset's calibration; ``'unknown'`` passes nothing."""
    if camera not in ('known', 'unknown'):
        raise ValueError(camera)
    from ..v2.camera import quality_for
    from .common import DataIntegrityError
    K_cache = eset.intrinsics() if quality_for(eset.meta) in ('calibrated', 'exact') else None
    if camera == 'known' and K_cache is None:
        return {'status': 'skipped', 'why': f'{eset.dataset} has no documented calibration'}
    if camera == 'unknown' and estimator.requires_intrinsics:
        return {'status': 'skipped', 'why': 'model requires intrinsics (no unknown-camera procedure); not given a guessed focal length'}
    identity = eset.identity()
    rgb_arr, depth_arr = eset.open()
    rows = eset.rows if not max_images or len(eset.rows) <= max_images else eset.rows[np.linspace(0, len(eset.rows) - 1, max_images).astype(int)]
    lo, hi = eset.depth_range
    crop = eigen_crop_mask(int(eset.meta['height']), int(eset.meta['width']), device) if eset.eigen_crop else None
    cap = ZOE_CAPS.get(eset.name) if eset.kind == 'test' else None
    # Construct the intended image set without consulting any prediction. Corrupt GT is a dataset error,
    # not a reason to let different models silently evaluate different subsets.
    expected, gt_excluded = [], []
    for row in rows:
        gt = torch.from_numpy(np.asarray(depth_arr[int(row)], dtype=np.float32)).to(device)
        if not bool(torch.isfinite(gt).all()):
            raise DataIntegrityError(f'{eset.name} row {int(row)} has nonfinite GT')
        mask = (gt >= lo) & (gt <= hi)
        if crop is not None:
            mask &= crop
        (expected if int(mask.sum()) >= 10 else gt_excluded).append(int(row))
    records: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    for n, row in enumerate(expected):
        if stopper is not None and n % 8 == 0 and stopper():
            return {'status': 'aborted'}
        rgb = np.asarray(rgb_arr[int(row)])
        gt = torch.from_numpy(np.asarray(depth_arr[int(row)], dtype=np.float32)).to(device)
        img, K_in = feed_image(rgb, protocol, K_cache, device)
        try:
            predict = getattr(estimator, 'predict_for_evaluation', estimator.predict)
            pred = predict(img, K_in if camera == 'known' else None)
            depth, valid = pred.depth, pred.valid
            if tuple(depth.shape) != tuple(img.shape[-2:]) or tuple(valid.shape) != tuple(img.shape[-2:]):
                raise ValueError('prediction and validity shapes must equal the fed image')
            if valid.dtype != torch.bool or not bool(torch.isfinite(depth).all()):
                raise ValueError('prediction must be finite and validity mask must be boolean')
            if bool((valid & (depth <= 0)).any()):
                raise ValueError('valid prediction contains nonpositive depth')
            model_mask = pred.meta.get('model_valid_mask')
            if model_mask is not None and (tuple(model_mask.shape) != tuple(img.shape[-2:]) or model_mask.dtype != torch.bool):
                raise ValueError('diagnostic model mask must be boolean and match the fed image')
        except Exception as error:  # a failed image remains in the manifest and disqualifies this candidate
            if 'out of memory' in str(error).lower():
                raise
            failures.append({'id': int(row), 'reason': f'{type(error).__name__}: {error}'})
            continue
        if tuple(depth.shape) != tuple(gt.shape):
            depth = F.interpolate(depth[None, None].float(), gt.shape, mode='bilinear', align_corners=False)[0, 0]
            support = F.interpolate(valid[None, None].float(), gt.shape, mode='bilinear', align_corners=False)[0, 0]
            valid = F.interpolate(valid[None, None].float(), gt.shape, mode='nearest')[0, 0] > 0.5
            valid &= support >= 1.0 - 1e-6  # no invalid neighbour may affect a scored bilinear prediction
            if model_mask is not None:
                model_mask = F.interpolate(model_mask[None, None].float(), gt.shape, mode='nearest')[0, 0] > 0.5
        mask = (gt >= lo) & (gt <= hi)
        if crop is not None:
            mask &= crop
        pv = float(valid[mask].float().mean())
        mask_fraction = float(model_mask[mask].float().mean()) if model_mask is not None else None
        if not bool(valid[mask].all()):
            failures.append({'id': int(row), 'reason': 'invalid prediction on GT-valid pixels', 'valid_fraction': pv,
                             'model_mask_valid_fraction': mask_fraction})
            continue
        # Invalid pixels outside the scoring mask do not enter the primary metric.
        depth = torch.where(valid, depth, torch.zeros_like(depth))
        r = image_metrics(depth, gt, mask, K_cache, extra)
        if r is None:
            failures.append({'id': int(row), 'reason': 'metric computation returned no record'})
            continue
        r.update(id=int(row), scene=str(eset.scenes[int(row)]), pred_valid_fraction=pv)
        if mask_fraction is not None:
            r['model_mask_valid_fraction'] = mask_fraction
        if cap is not None:
            zm = mask & (gt <= cap)
            zr = depth_metrics(depth[None], gt[None], zm[None])
            if zr:
                r.update(abs_rel_zoe_cap=zr[0]['abs_rel'], rmse_zoe_cap=zr[0]['rmse'], d1_zoe_cap=zr[0]['d1'])
        if any(not math.isfinite(float(v)) for v in r.values() if isinstance(v, (int, float))):
            failures.append({'id': int(row), 'reason': 'nonfinite metric'})
            continue
        records.append(r)
    coverage = evaluation_coverage(expected, records, failures)
    if eset.identity() != identity:
        raise DataIntegrityError(f'{eset.name}: evaluation data changed during inference')
    res = {'status': 'ok' if coverage['complete'] else 'incomplete', 'set': eset.name, 'kind': eset.kind, 'protocol': protocol, 'camera': camera,
           **aggregate(records, len(gt_excluded)), 'coverage': coverage, 'expected_ids': expected, 'gt_excluded_ids': gt_excluded,
           'identity': identity, 'depth_range_m': [lo, hi], 'eigen_crop': eset.eigen_crop,
           'validity_policy': 'all GT-valid pixels require finite positive unmasked depth; model mask is reported separately'}
    if keep_per_image:
        res['per_image'] = [{k: v for k, v in r.items() if k in ('id', 'scene', 'abs_rel', 'rmse', 'd1', 'log_scale', 'aligned_abs_rel', 'model_mask_valid_fraction')}
                            for r in records]
    return res


def evaluate_sets(estimator: MetricDepthEstimator, sets: Sequence[EvalSet], protocol: str, camera: str, device: torch.device,
                  max_images: Optional[int] = None, **kw: Any) -> Dict[str, Any]:
    """All sets at once + the selection score. Extra (unscored) sets are reported but never enter the score."""
    out: Dict[str, Any] = {'protocol': protocol, 'camera': camera, 'sets': {}}
    t0 = time.time()
    for es in sets:
        out['sets'][es.name] = evaluate_set(estimator, es, protocol, camera, device, max_images, **kw)
        if out['sets'][es.name].get('status') == 'aborted':
            out['aborted'] = True
            return out
    ar = {es.score_key: out['sets'][es.name].get('abs_rel') for es in sets if out['sets'][es.name].get('status') == 'ok'}
    out['abs_rel_by_domain'] = ar
    out['score'] = selection_score(ar)
    out['seconds'] = round(time.time() - t0, 1)
    return out


# ---------------------------------------------------------------------------
# Compute profile (latency, memory, parameters, FLOPs)
# ---------------------------------------------------------------------------

@torch.no_grad()
def profile_estimator(estimator: MetricDepthEstimator, hw: Tuple[int, int], device: torch.device,
                      K: Optional[Tuple[float, float, float, float]] = None, warmup: int = 10, iters: int = 30,
                      flops: bool = True) -> Dict[str, Any]:
    """Batch-size-1 latency with CUDA synchronisation after a warm-up, peak VRAM, parameters, measured FLOPs."""
    h, w = hw
    gen = torch.Generator().manual_seed(0)
    img = torch.rand(3, h, w, generator=gen).to(device)
    use_k = K
    out: Dict[str, Any] = {'input_hw': [h, w], 'device': str(device), 'batch': 1, 'warmup': warmup, 'iters': iters}
    cuda = device.type == 'cuda'
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    try:
        for _ in range(warmup):
            estimator.predict(img, use_k)
        times = []
        for _ in range(iters):
            if cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            estimator.predict(img, use_k)
            if cuda:
                torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t0)
    except IntrinsicsRequired as error:
        return {**out, 'error': str(error)}
    t = np.array(times) * 1000
    out.update(latency_ms_median=float(np.median(t)), latency_ms_p10=float(np.percentile(t, 10)), latency_ms_p90=float(np.percentile(t, 90)))
    if cuda:
        out['peak_vram_gib'] = torch.cuda.max_memory_allocated(device) / 2**30
    out['parameters'] = int(sum(p.numel() for m in estimator.modules() for p in m.parameters()))
    if flops:
        try:
            from torch.utils.flop_counter import FlopCounterMode
            with FlopCounterMode(display=False) as fc:
                estimator.predict(img, use_k)
            out['flops_measured'] = int(fc.get_total_flops())
            out['flops_note'] = ('torch FlopCounterMode over one predict(): counts dense matmul/conv ops it knows; '
                                 'custom/sparse kernels (e.g. MoGe-3 FlexGEMM refiner) are not counted')
        except Exception as error:  # noqa: BLE001
            out['flops_note'] = f'FLOPs not measured: {type(error).__name__}: {error}'
    return out
