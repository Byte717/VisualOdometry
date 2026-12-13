"""Paired metric-depth evaluation and end-to-end GPU measurement."""
from __future__ import annotations

import hashlib
import math
import time
import zipfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..v2.camera import quality_for
from ..v2.metrics import eigen_crop_mask
from ..v4.estimators import IntrinsicsRequired
from ..v4.evaluation import aggregate, feed_image, image_metrics
from ..v4.integrity import evaluation_coverage
from .statistics import fully_valid, paired, score
from .config import CONTROLLED_SHORT
from .data import ArchiveSet

CAMERAS = ('unknown', 'known')
RESOLUTIONS = ('common', 'native')


def _unpack(eset, row, reader):
    if isinstance(eset, ArchiveSet):
        return eset.sample(row, reader)
    rgb, depth = reader
    k = eset.intrinsics() if quality_for(eset.meta) in ('calibrated', 'exact') else None
    return rgb[row], np.asarray(depth[row], dtype=np.float32), k


def sample_reader(eset):
    return zipfile.ZipFile(eset.path) if isinstance(eset, ArchiveSet) else nullcontext(eset.open())


def sample(eset, row=None):
    with sample_reader(eset) as reader:
        return _unpack(eset, int(eset.rows[0] if row is None else row), reader)


def _grid_prediction(prediction, shape):
    depth, valid = prediction.depth, prediction.valid
    model_mask = prediction.meta.get('model_valid_mask')
    if valid.dtype != torch.bool or depth.shape != valid.shape or depth.ndim != 2:
        raise ValueError('adapter returned incompatible depth and validity arrays')
    valid = valid & torch.isfinite(depth) & (depth > 0)
    depth = torch.where(valid, depth.float(), 0.)
    if depth.shape != shape:
        depth = F.interpolate(depth[None, None], shape, mode='bilinear', align_corners=False)[0, 0]
        support = F.interpolate(valid[None, None].float(), shape, mode='bilinear', align_corners=False)[0, 0]
        valid = support >= 1. - 1e-6
        if model_mask is not None:
            model_mask = F.interpolate(model_mask[None, None].float(), shape, mode='nearest')[0, 0].bool()
    return depth, valid, model_mask


def pipeline(est, rgb, K, protocol, device):
    # Keep shared preprocessing on the host. Each official adapter handles its own device transfer.
    img, K_in = feed_image(rgb, protocol, K, torch.device('cpu'), short=CONTROLLED_SHORT)
    predict = getattr(est, 'predict_for_evaluation', est.predict)
    prediction = predict(img, K_in)
    if tuple(prediction.depth.shape) != tuple(img.shape[-2:]):
        raise ValueError('adapter must return depth on its presented RGB grid')
    depth, valid, mask = _grid_prediction(prediction, rgb.shape[:2])
    meta = prediction.meta
    if not meta.get('internal_hw') and isinstance(getattr(est, 'num_tokens', None), int):
        from .adapters import token_grid
        meta = {**meta, 'internal_hw': token_grid(est.num_tokens, *img.shape[-2:])}
    return depth, valid, mask, img, meta


def _viz_ids(eset):
    return set(sorted(map(int, eset.rows), key=lambda row: hashlib.sha256(f'v5-case-v1:{eset.name}:{row}'.encode()).digest())[:10])


@torch.inference_mode()
def evaluate(est, eset, protocol, camera, device, samples_dir=None, stopper=None, diagnostics=False, reuse=None, recovery=False, verified_identity=None, rgb_hashes=None):
    """Same raw GT grid, range and crop for all models. Missing predictions never narrow the scoring mask."""
    if camera == 'unknown' and est.requires_intrinsics:
        return {'status': 'not_applicable', 'reason': 'official model requires calibrated focal length'}
    expected, excluded, missing_k, records, failures = [], [], [], [], []
    selected = _viz_ids(eset) if samples_dir else set()
    runtime_sizes = set()
    if hasattr(est, 'forward_rgb'):
        est.collect_diagnostics = diagnostics
    identity = eset.identity() if verified_identity is None else verified_identity
    lo, hi = eset.depth_range
    gate_count, gate_sum, gate_hits = (np.zeros(10, dtype=float) for _ in range(3))
    with sample_reader(eset) as reader:
        for row in map(int, eset.rows):
            if stopper and stopper():
                raise InterruptedError('benchmark deadline or stop request')
            detail = {}
            stage = 'read RGB, depth and camera'
            try:
                rgb, raw_gt, K = _unpack(eset, row, reader)
                if rgb_hashes is not None and hashlib.sha256(rgb.tobytes()).hexdigest() != rgb_hashes[row]:
                    raise ValueError('decoded RGB differs from frozen image fingerprint')
                if camera == 'known' and K is None:
                    missing_k.append(row)
                    continue
                gt = torch.from_numpy(np.array(raw_gt, dtype=np.float32, copy=True)).to(device)
                mask = torch.isfinite(gt) & (gt >= lo) & (gt <= hi)
                if eset.eigen_crop:
                    mask &= eigen_crop_mask(*gt.shape, device)
                if int(mask.sum()) < 10:
                    excluded.append(row)
                    continue
                expected.append(row)
                if reuse and row in reuse:
                    previous = reuse[row]
                    if (previous['scene'] == str(eset.scenes[row]) and previous['gt_valid_pixels'] == int(mask.sum())
                            and fully_valid(previous)):
                        records.append(previous)
                        continue
                stage = 'predict on fixed GT grid'
                depth, valid, model_mask, img, meta = pipeline(est, rgb, K if camera == 'known' else None, protocol, device)
                gt_pixels = int(mask.sum())
                invalid = int((~valid & mask).sum())
                if invalid:
                    if recovery:
                        detail = {'gt_pixels': gt_pixels, 'invalid_pixels': invalid,
                                  'valid_absrel_sum': float((((depth[mask & valid] - gt[mask & valid]).abs()
                                                             / gt[mask & valid]).double()).sum()),
                                  'adapter_grid': list(img.shape[-2:]), 'gt_grid': list(gt.shape),
                                  'scene': str(eset.scenes[row]),
                                  **meta.get('validity_diagnostics', {})}
                    raise ValueError(f'{invalid}/{gt_pixels} fixed GT pixels lack finite positive supported depth')
                if model_mask is not None and (model_mask.shape != gt.shape or model_mask.dtype != torch.bool):
                    raise ValueError('model validity mask has the wrong shape or dtype')
                safe_gt = torch.where(mask, gt, 0.)
                stage = 'score depth'
                metrics = image_metrics(torch.where(valid, depth, 0.), safe_gt, mask, K)
                if metrics is None or any(not math.isfinite(x) for x in metrics.values()):
                    raise ValueError(f'empty or nonfinite metrics: {[k for k, v in (metrics or {}).items() if not math.isfinite(v)]}')
                metrics.update(id=row, scene=str(eset.scenes[row]), gt_valid_pixels=gt_pixels, pred_valid_fraction=1.0)
                if model_mask is not None:
                    metrics['model_mask_valid_fraction'] = float(model_mask[mask].float().mean())
                internal = meta.get('internal_hw')
                if internal:
                    runtime_sizes.add(tuple(internal))
                if row in selected:
                    samples_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(samples_dir / f'{eset.name}-{row}.npz', depth=depth.cpu().numpy().astype(np.float32),
                                        valid=valid.cpu().numpy())
                stage = 'correction diagnostics'
                out = meta.get('correction_diagnostics') if diagnostics else None
                if out is not None and img.shape[-2:] == gt.shape:
                    from .decomposition import correction_benefit
                    benef, obs = correction_benefit(out, safe_gt[None], mask[None])
                    probability = out['gate'][obs[:, None]].float().cpu().numpy()
                    targets = benef[obs].float().cpu().numpy()
                    bins = np.minimum((probability * 10).astype(int), 9)
                    gate_count += np.bincount(bins, minlength=10)
                    gate_sum += np.bincount(bins, weights=probability, minlength=10)
                    gate_hits += np.bincount(bins, weights=targets, minlength=10)
                records.append(metrics)
            except Exception as error:
                if isinstance(error, InterruptedError) or (not recovery and not isinstance(
                        error, (IntrinsicsRequired, ValueError, FloatingPointError))):
                    raise
                if not expected or expected[-1] != row:
                    expected.append(row)
                import traceback
                failures.append({'id': row, 'stage': stage, 'type': type(error).__name__,
                                 'reason': str(error), 'traceback': traceback.format_exc(), **detail})
            if expected and len(expected) % 100 == 0:
                print(f'{eset.name} {protocol}/{camera}: {len(expected)}/{len(eset.rows)}', flush=True)
    coverage = evaluation_coverage(expected, records, failures)
    if not expected and missing_k and camera == 'known':
        return {'status': 'not_applicable', 'reason': 'no documented calibration', 'missing_camera_ids': missing_k}
    summaries = aggregate(records, len(excluded))
    result = {'identity': identity, 'status': 'ok' if coverage['complete'] else 'incomplete', 'coverage': coverage,
              'expected_ids': expected, 'gt_excluded_ids': excluded, 'missing_camera_ids': missing_k,
              'depth_range_m': [lo, hi], 'eigen_crop': eset.eigen_crop, 'per_image': records,
              'external_input': protocol, 'internal_sizes_px': sorted(runtime_sizes),
              'qualitative_ids': sorted(selected & {r['id'] for r in records}), **summaries}
    if gate_count.sum():
        result['reliability'] = [{'bin_lower': i / 10, 'count': int(n), 'mean_probability': gate_sum[i] / n,
                                  'observed_benefit': gate_hits[i] / n} for i, n in enumerate(gate_count) if n]
    return result


@torch.inference_mode()
def profile(est, image, K, protocol, device, warmups=8, repetitions=25, flops=True):
    """CPU uint8 RGB through resize, predict and host depth/mask; CUDA synchronized at both ends."""
    if est.requires_intrinsics and K is None:
        return {'status': 'not_applicable', 'reason': 'requires camera intrinsics'}
    def forward():
        depth, valid, _, img, meta = pipeline(est, image, K, protocol, device)
        return depth.cpu(), valid.cpu(), tuple(img.shape[-2:]), meta.get('internal_hw')
    for _ in range(warmups):
        forward()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(repetitions):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        _, _, input_hw, effective_hw = forward()
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - start) * 1000.)
    params = {id(p): p for model in est.modules() for p in model.parameters()}
    out = {'status': 'ok', 'input_hw': input_hw, 'internal_hw': effective_hw, 'source_hw': list(image.shape[:2]),
           'latency_ms_median': float(np.median(times)), 'latency_ms_p90': float(np.percentile(times, 90)),
           'latency_ms_samples': times, 'parameters': sum(p.numel() for p in params.values()),
           'peak_vram_gib': torch.cuda.max_memory_allocated(device) / 2**30,
           'peak_reserved_gib': torch.cuda.max_memory_reserved(device) / 2**30,
           'gpu_uuid': str(torch.cuda.get_device_properties(device).uuid) if hasattr(torch.cuda.get_device_properties(device), 'uuid') else None,
           'gpu': torch.cuda.get_device_name(device), 'torch': torch.__version__, 'cuda': torch.version.cuda,
           'batch': 1, 'warmups': warmups, 'repetitions': repetitions}
    if flops:
        try:
            from torch.utils.flop_counter import FlopCounterMode
            with FlopCounterMode(display=False) as counter:
                forward()
            out['partial_flops'] = int(counter.get_total_flops())
            out['flops_status'] = 'partial operator count; kernels/solver may be omitted; excluded from target decisions'
        except Exception as error:
            out['flops_status'] = f'unavailable: {type(error).__name__}: {error}'
    return out
