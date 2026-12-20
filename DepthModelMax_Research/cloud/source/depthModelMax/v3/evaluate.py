"""Final evaluation of a V3 checkpoint on the OFFICIAL held-out splits (after training; never used for selection).

    python -m depthModelMax.v3.evaluate --checkpoint RUN/checkpoints/best_infer.pt --out RUN/eval

Protocols (same predictions, two depth caps):
* native: each split's documented range (NYU 0.001-10 m with the Eigen crop; DIODE indoor 0.1-50 m, outdoor
  0.1-300 m);
* zoedepth: the ZoeDepth / Depth Anything metric zero-shot caps (NYU 10 m, DIODE indoor 10 m, outdoor 80 m).
Intrinsics are each split's documented calibration resized to the cached resolution (never fitted to labels).
Reported as "official test split, standard protocol" -- an internal reproduction, not a leaderboard submission.
Also: median-scale-aligned metrics (diagnostic only), boundary metrics, scale bias, latency and peak memory.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..v2 import camera as cam
from ..v2.data.common import read_meta, split_dir, validate_split
from ..v2.metrics import aligned_metrics, boundary_metrics, depth_metrics, eigen_crop_mask, mean_of
from .evaluation import DIST_BINS
from .geometry import angular_error_deg, normals_from_depth
from .model import load_inference

CAPS = {('nyu', 'test'): (1e-3, 10.0), ('diode', 'val_indoor'): (1e-3, 10.0), ('diode', 'val_outdoor'): (1e-3, 80.0)}
SPLITS = (('nyu', 'test'), ('diode', 'val_indoor'), ('diode', 'val_outdoor'))


@torch.no_grad()
def evaluate_split(model, path: Path, device, max_images: int | None = None, latency_images: int = 20) -> dict:
    meta = read_meta(path)
    if not meta.get('official_eval'):
        raise RuntimeError(f'{path} is not marked official_eval')
    rgb_arr = np.load(path / 'rgb.npy', mmap_mode='r')
    depth_arr = np.load(path / 'depth.npy', mmap_mode='r')
    n = min(meta['count'], max_images or meta['count'])
    K_doc = cam.intrinsics_for(meta)                     # documented calibration at the cached resolution (never fitted)
    K = K_doc if model.uses_camera else None             # only camera-aware models receive it
    bin_sum, bin_n, normal_err, normal_11, normal_30 = {}, {}, [], [], []
    crop = eigen_crop_mask(meta['height'], meta['width'], device) if meta['dataset'] == 'nyu' else None
    cap = CAPS.get((meta['dataset'], meta['split']))
    raw, zoe, aligned, edges, times, log_scales = [], [], [], [], [], []
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    for i in range(n):
        rgb = torch.from_numpy(np.array(rgb_arr[i])).permute(2, 0, 1)[None].to(device).float() / 255
        gt = torch.from_numpy(np.asarray(depth_arr[i], dtype=np.float32))[None].to(device)
        mask = (gt >= meta['min_depth']) & (gt <= meta['max_depth'])
        if crop is not None:
            mask &= crop
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.autocast(device.type, torch.bfloat16, enabled=amp):
            pred = model.predict(rgb, K)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        if i < latency_images:
            times.append(time.perf_counter() - t0)
        pred = pred.float()
        if pred.shape[-2:] != gt.shape[-2:]:
            pred = F.interpolate(pred[:, None], gt.shape[-2:], mode='bilinear', align_corners=False)[:, 0]
        raw += depth_metrics(pred, gt, mask)
        aligned += aligned_metrics(pred, gt, mask)
        edges += boundary_metrics(pred, gt, mask)
        if cap is not None:
            zm = (gt >= cap[0]) & (gt <= cap[1]) & (gt > 0)
            if crop is not None:
                zm &= crop
            zoe += depth_metrics(pred, gt, zm)
        try:        # extra statistics (distance bands, surface normals): must never break the official metrics
            m0 = mask[0] & (gt[0] > 0)
            rel = (pred[0] - gt[0]).abs() / gt[0].clamp_min(1e-6)
            for b in range(len(DIST_BINS) - 1):
                mb = m0 & (gt[0] >= DIST_BINS[b]) & (gt[0] < DIST_BINS[b + 1])
                if mb.any():
                    key = f'{DIST_BINS[b]:g}-{DIST_BINS[b + 1]:g}'
                    bin_sum[key] = bin_sum.get(key, 0.0) + float(rel[mb].sum())
                    bin_n[key] = bin_n.get(key, 0) + int(mb.sum())
            if K_doc is not None:
                Kt = torch.tensor([K_doc], dtype=torch.float32, device=device)
                n_p, v_p = normals_from_depth(pred[:, None], Kt)
                n_g, v_g = normals_from_depth(gt[:, None], Kt, mask[:, None])
                both = (v_p & v_g)[0, 0]
                if both.sum() > 100:
                    ang = angular_error_deg(n_p, n_g)[0][both]
                    normal_err.append(float(ang.mean()))
                    normal_11.append(float((ang < 11.25).float().mean()))
                    normal_30.append(float((ang < 30).float().mean()))
        except Exception as error:  # noqa: BLE001
            print(f'[eval] extra statistics skipped for image {i}: {type(error).__name__}: {error}', flush=True)
        mm = mask[0] & (gt[0] > 0)
        if mm.sum() > 10:
            log_scales.append(float(pred[0][mm].clamp_min(1e-6).median().log() - gt[0][mm].median().log()))
    res = {'images': len(raw), 'domain': meta['domain'], 'official_eval': True,
           'metric_native': mean_of(raw), 'metric_zoedepth': mean_of(zoe) if zoe else None,
           'boundary': mean_of(edges), 'scale_aligned_DIAGNOSTIC_ONLY': mean_of(aligned),
           'latency_ms_median': 1000 * float(np.median(times[1:] if len(times) > 1 else times)) if times else None,
           'protocol': {'native_range_m': [meta['min_depth'], meta['max_depth']], 'zoedepth_cap_m': list(cap) if cap else None,
                        'eigen_crop': crop is not None, 'intrinsics': [round(v, 2) for v in K] if K else None}}
    if bin_sum:
        res['abs_rel_by_m'] = {k: bin_sum[k] / bin_n[k] for k in bin_sum}          # pixel-weighted, per GT distance band (m)
    if normal_err:
        res.update(normal_err_deg=float(np.mean(normal_err)), normal_11=float(np.mean(normal_11)), normal_30=float(np.mean(normal_30)),
                   normal_images=len(normal_err))
    if log_scales:
        ls = np.asarray(log_scales)
        res['scale_bias'] = float(np.exp(ls.mean()) - 1)
        res['scale_spread'] = float(ls.std())
    if device.type == 'cuda':
        res['peak_inference_gib'] = torch.cuda.max_memory_allocated(device) / 2**30
    return res


def evaluate_checkpoint(checkpoint: Path, data_root: Path, out: Path, device=None, max_images: int | None = None) -> dict:
    device = torch.device(device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    model = load_inference(checkpoint, device)
    blob_meta = json.loads((checkpoint.with_suffix('.json')).read_text()) if checkpoint.with_suffix('.json').is_file() else {}
    report = {'checkpoint': str(checkpoint), 'arch': model.config.arch, 'selection': blob_meta,
              'label': 'official test splits, standard protocol (internal reproduction; not a leaderboard result)',
              'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'splits': {}}
    for ds, sp in SPLITS:
        path = split_dir(data_root, ds, sp)
        ok, why = validate_split(path, quick=True)
        if not ok:
            report['splits'][f'{ds}/{sp}'] = f'not available ({why})'
            continue
        print(f'[eval] {model.config.arch} on {ds}/{sp}', flush=True)
        report['splits'][f'{ds}/{sp}'] = evaluate_split(model, path, device, max_images)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / 'official_eval.json.tmp'
    tmp.write_text(json.dumps(report, indent=2, default=str))
    tmp.replace(out / 'official_eval.json')
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data-root', type=Path, default=Path.home() / 'vo_max' / 'data')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--max-images', type=int)
    p.add_argument('--device')
    a = p.parse_args(argv)
    rep = evaluate_checkpoint(a.checkpoint, a.data_root, a.out, a.device, a.max_images)
    for k, v in rep['splits'].items():
        if isinstance(v, dict):
            m = v['metric_native']
            print(f'{k}: AbsRel {m.get("abs_rel", float("nan")):.4f}  d1 {m.get("d1", float("nan")):.4f}  '
                  f'RMSE {m.get("rmse", float("nan")):.3f}  ({v["images"]} images)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
