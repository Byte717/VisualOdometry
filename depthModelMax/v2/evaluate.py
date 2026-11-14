"""Raw metric-depth evaluation on held-out splits, with baselines and visualizations.

  python -m depthModelMax.v2.evaluate --checkpoint RUN/checkpoints/best_infer.pt --out RUN/eval
  python -m depthModelMax.v2.evaluate --checkpoint ... --query-counts 2,4,8,16,32,64 --sweep-images 100 --out ...
  python -m depthModelMax.v2.evaluate --checkpoint ... --decode ratio_fit --out ...      # original linear-grid decoder
  python -m depthModelMax.v2.evaluate --checkpoint ... --short-side 336 --out ...        # reproduce the old input scale
  python -m depthModelMax.v2.evaluate --baseline small-refined --out reports/v2-baselines
  python -m depthModelMax.v2.evaluate --baseline da2-metric --da2-weights PATH --da2-max-depth 20

Reported per split (indoor and outdoor separately):
  * raw metric metrics (no rescaling): AbsRel, SqRel, RMSE, MAE, log RMSE, SILog, d1-d3
  * boundary metrics: AbsRel/RMSE near depth edges, edge precision/recall/F1
  * scale-aligned metrics (per-image median scaling) in a separate block; not metric depth
  * parameters, median latency, peak inference VRAM
  * V2 query heads, per decode: refined (soft fit + RGB refiner, the model output),
    soft (differentiable fit, before the refiner), hard (argmin fit, before the refiner);
    ratio-map MSE against min(q/z, z/q) at the inference queries; with
    --query-counts, accuracy as a function of the number of queries.
NYU uses the standard Eigen crop. V2 inputs are resized to the training pixel
scale (short side 384) and padded to a multiple of 14; predictions are
upsampled to the stored ground-truth resolution (native for official splits).
Needs CUDA unless ``--device cpu`` (or mps) is given explicitly.

Two depth-range protocols are reported from the SAME predictions (no extra forward passes):
  * ``metric``           native: each split's own valid range (NYU 1e-3-10 m, DIODE indoor 0.1-50 m,
                         DIODE outdoor 0.1-300 m, ...), NYU Eigen crop
  * ``metric_zoedepth``  the caps used by ZoeDepth / Depth Anything metric zero-shot tables:
                         NYU and DIODE indoor 1e-3-10 m, DIODE outdoor / Hypersim / vKITTI2 1e-3-80 m, NYU Eigen
                         crop. Published numbers are only comparable under the matching protocol (and the same
                         split, resolution, and no per-image scale alignment).
Per split ``scale_bias`` = exp(mean per-image log(median pred / median gt)) - 1 shows whether errors come from
global metric scale (e.g. focal length / domain) rather than shape.
Checkpoints trained with ``--canonical-focal`` get each split's focal length (``data.dataset.focal_px``).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .data.common import read_meta, split_dir, validate_split
from .camera import intrinsics_for
from .data.dataset import focal_px
from .metrics import aligned_metrics, boundary_metrics, depth_metrics, eigen_crop_mask, mean_of

REPO = Path(__file__).resolve().parents[2]
# Depth caps (min, max) in meters of the ZoeDepth / Depth Anything metric zero-shot protocol.
ZOEDEPTH_CAPS = {('nyu', 'test'): (1e-3, 10.0), ('diode', 'val_indoor'): (1e-3, 10.0), ('diode', 'val_outdoor'): (1e-3, 80.0),
                 ('hypersim', 'test'): (1e-3, 80.0), ('vkitti2', 'val'): (1e-3, 80.0)}
EVAL_SPLITS = [  # (dataset, split, domain)
    ('nyu', 'test', 'indoor'),
    ('diode', 'val_indoor', 'indoor'),
    ('diode', 'val_outdoor', 'outdoor'),
    ('hypersim', 'test', 'indoor'),
    ('vkitti2', 'val', 'outdoor'),
]


# ----------------------------------------------------------------------------
# Predictors: callable(rgb01 (B,3,H,W)) -> depth (B,H,W) meters
# ----------------------------------------------------------------------------

class V2Predictor:
    """V2 checkpoint. Calling it returns a dict of named depth predictions (B,H,W) plus response maps."""

    def __init__(self, checkpoint: Path, device, decode: str = 'refined', short_side: int | None = None,
                 queries: int | None = None) -> None:
        from .model import count_parameters, load_inference
        self.model = load_inference(checkpoint, device)
        self.name = f'v2:{Path(checkpoint).parent.parent.name}:{self.model.config.head}'
        self.params = count_parameters(self.model)['total']
        self.device = device
        if not self.model.is_query_head and decode in ('hard', 'hard_refined'):
            raise ValueError(f'decode={decode} needs a query/mixture checkpoint (this one has head={self.model.config.head})')
        self.decode = decode
        self.short_side = short_side
        self.focal = None   # px at the evaluated image size; needed only by --canonical-focal checkpoints
        self.camera = None  # (fx, fy, cx, cy) at the evaluated image size; needed only by camera-ray checkpoints
        self.set_queries(queries)

    def set_focal(self, focal: float | None) -> None:
        self.focal = focal or None

    def set_camera(self, camera) -> None:
        """Documented intrinsics of the split at its stored resolution (camera.py); camera-ray models need them."""
        self.camera = camera

    def set_queries(self, count: int | None) -> None:
        self.queries = None if count is None else self.model.default_queries(1, count, self.device)[0]

    def primary(self, rgb01: torch.Tensor) -> torch.Tensor:
        if self.decode == 'ratio_fit':
            return self.ratio_fit(rgb01)
        return self.model.predict(rgb01.to(self.device), decode=self.decode, queries=self.queries, short_side=self.short_side,
                                  focal=self.focal, camera=self.camera)

    def __call__(self, rgb01: torch.Tensor) -> dict[str, torch.Tensor]:
        m = self.model
        res = m.predict(rgb01.to(self.device), queries=self.queries, short_side=self.short_side, return_all=True,
                        full_maps=m.is_query_head, focal=self.focal, camera=self.camera)
        out = {'refined': res['depth'], 'soft': res['fit_depth']}
        if m.is_query_head:
            out.update(hard=res['hard_depth'], S_full=res['S_full'], queries=res['queries'])
            if self.decode == 'hard_refined':
                out['hard_refined'] = self.primary(rgb01)
        if self.decode == 'ratio_fit':
            out['ratio_fit'] = self.ratio_fit(rgb01)
        out['primary'] = self.decode
        return out

    def ratio_fit(self, rgb01: torch.Tensor, queries: int = 32, dmin: float = 0.5, dmax: float = 10.0) -> torch.Tensor:
        """Original baseline decoder: fit responses to ideal ratio curves on a 0.05 m linear grid (depthModelMax.endpoints)."""
        from depthModelMax.endpoints import probabilitiesToDepth
        B = rgb01.shape[0]
        q = torch.linspace(dmin, dmax, queries, device=self.device)
        res = self.model.predict(rgb01.to(self.device), queries=q[None].expand(B, -1), short_side=self.short_side,
                                 return_all=True, full_maps=True)
        return probabilitiesToDepth(res['S_full'].clamp(0, 1), q)


class SmallRefinedPredictor:
    """The existing 128x128 chunk model with RGB refiner (train/depthModelCPU-refined-nyu.pt)."""

    def __init__(self, device, checkpoint: Path | None = None) -> None:
        for path in (REPO / 'train', REPO / 'depthModel'):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        spec = importlib.util.spec_from_file_location('small_train', REPO / 'train' / 'train.py')
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        self.model = self.mod.DepthModel(refine_decoder=True).to(device).eval()
        ckpt = checkpoint or REPO / 'train' / 'depthModelCPU-refined-nyu.pt'
        self.model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        self.name = f'small-refined:{Path(ckpt).name}'
        self.params = sum(p.numel() for p in self.model.parameters())
        self.device = device
        self.distances = torch.linspace(0.5, 10.0, 16, device=device)

    @torch.no_grad()
    def __call__(self, rgb01: torch.Tensor) -> torch.Tensor:
        B, _, H, W = rgb01.shape
        x = F.interpolate(rgb01.to(self.device), (128, 128), mode='area')
        x = (x - 0.45) / 0.25
        probs = self.mod.probabilityMaps(self.model, x, self.distances)
        depth = self.mod.probabilitiesToDepth(probs, self.distances)
        return F.interpolate(depth[:, None], (H, W), mode='bilinear', align_corners=False)[:, 0]


class DA2MetricPredictor:
    """Depth Anything V2 metric model via the vendored code in interest-points/Depth-Anything-V2/metric_depth.

    Weights are not downloaded automatically; pass --da2-weights. The Small
    checkpoints are Apache-2.0; Base/Large are CC-BY-NC-4.0 (check before use).
    """

    CONFIGS = {'vits': dict(encoder='vits', features=64, out_channels=[48, 96, 192, 384]),
               'vitb': dict(encoder='vitb', features=128, out_channels=[96, 192, 384, 768]),
               'vitl': dict(encoder='vitl', features=256, out_channels=[256, 512, 1024, 1024])}

    def __init__(self, weights: Path, max_depth: float, device) -> None:
        root = REPO / 'interest-points' / 'Depth-Anything-V2' / 'metric_depth'
        sys.path.insert(0, str(root))
        from depth_anything_v2.dpt import DepthAnythingV2
        encoder = next(k for k in self.CONFIGS if k in Path(weights).name)
        self.model = DepthAnythingV2(**self.CONFIGS[encoder], max_depth=max_depth)
        self.model.load_state_dict(torch.load(weights, map_location='cpu'))
        self.model.to(device).eval()
        self.name = f'da2-metric:{Path(weights).name}'
        self.params = sum(p.numel() for p in self.model.parameters())
        self.device = device

    @torch.no_grad()
    def __call__(self, rgb01: torch.Tensor) -> torch.Tensor:
        out = []
        for img in rgb01:
            bgr = (img.permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8)
            out.append(torch.from_numpy(self.model.infer_image(bgr, 518)).float())
        return torch.stack(out).to(rgb01.device)


# ----------------------------------------------------------------------------

def colorize(depth: np.ndarray, lo: float, hi: float) -> np.ndarray:
    d = np.clip((np.log(np.clip(depth, lo, hi)) - np.log(lo)) / (np.log(hi) - np.log(lo)), 0, 1)
    img = cv2.applyColorMap((255 - d * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[depth <= 0] = 0
    return img


def save_visual(path: Path, rgb: np.ndarray, gt: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> None:
    valid = mask & (gt > 0)
    lo, hi = (float(np.percentile(gt[valid], 1)), float(np.percentile(gt[valid], 99))) if valid.any() else (0.5, 10)
    err = np.where(valid, np.abs(pred - gt) / np.maximum(gt, 1e-6), 0)
    err_img = cv2.applyColorMap((np.clip(err / 0.3, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    err_img[~valid] = 0
    tiles = [cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), colorize(np.where(valid, gt, 0), lo, hi), colorize(pred, lo, hi), err_img]
    labels = ['RGB', 'ground truth', 'prediction', 'AbsRel error (0-0.3)']
    for t, label in zip(tiles, labels):
        cv2.putText(t, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate(tiles, 1))


def _as_dict(pred) -> dict:
    return pred if isinstance(pred, dict) else {'refined': pred, 'primary': 'refined'}


def evaluate_split(predict, path: Path, out_dir: Path, device, max_images: int | None, visuals: int,
                   batch: int = 1, latency_images: int = 20) -> dict:
    meta = read_meta(path)
    rgb_arr = np.load(path / 'rgb.npy', mmap_mode='r')
    depth_arr = np.load(path / 'depth.npy', mmap_mode='r')
    n = min(meta['count'], max_images or meta['count'])
    raw, aligned, edges, times = [], [], [], []
    zoe, log_scales = [], []
    zcap = ZOEDEPTH_CAPS.get((meta['dataset'], meta['split']))
    if hasattr(predict, 'set_focal'):
        predict.set_focal(focal_px(meta))
    if hasattr(predict, 'set_camera'):
        predict.set_camera(intrinsics_for(meta))
    by_decode: dict[str, list] = {}
    edges_by_decode: dict[str, list] = {}
    ratio_sq, ratio_n = 0.0, 0
    primary_fn = getattr(predict, 'primary', None)
    crop = eigen_crop_mask(meta['height'], meta['width'], device) if meta['dataset'] == 'nyu' else None
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for start in range(0, n, batch):
        idx = list(range(start, min(n, start + batch)))
        rgb = torch.from_numpy(np.array(rgb_arr[idx])).permute(0, 3, 1, 2).to(device).float() / 255
        gt = torch.from_numpy(np.asarray(depth_arr[idx], dtype=np.float32)).to(device)
        mask = (gt >= meta['min_depth']) & (gt <= meta['max_depth'])
        if crop is not None:
            mask &= crop
        if start < latency_images:  # latency of the primary output alone (no extra diagnostic decodes)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            (primary_fn or predict)(rgb)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) / len(idx))
        preds = _as_dict(predict(rgb))
        primary = preds.pop('primary')
        S_full, queries = preds.pop('S_full', None), preds.pop('queries', None)
        for key, value in list(preds.items()):
            value = value.float()
            if value.shape[-2:] != gt.shape[-2:]:
                value = F.interpolate(value[:, None], gt.shape[-2:], mode='bilinear', align_corners=False)[:, 0]
            preds[key] = value
            by_decode.setdefault(key, []).extend(depth_metrics(value, gt, mask))
            edges_by_decode.setdefault(key, []).extend(boundary_metrics(value, gt, mask))
        if S_full is not None:
            lq = queries.float().log()[:, :, None, None]
            target = torch.exp(-(lq - gt.clamp_min(1e-6).log()[:, None]).abs())
            m = (mask & (gt > 0))[:, None]
            ratio_sq += float(((S_full.float() - target).square() * m).sum())
            ratio_n += int(m.sum()) * S_full.shape[1]
        pred = preds[primary]
        raw += depth_metrics(pred, gt, mask)
        if zcap is not None:
            zmask = (gt >= zcap[0]) & (gt <= zcap[1]) & (gt > 0)
            if crop is not None:
                zmask &= crop
            zoe += depth_metrics(pred, gt, zmask)
        for j in range(pred.shape[0]):
            mm = mask[j] & (gt[j] > 0)
            if mm.sum() > 10:
                log_scales.append(float(pred[j][mm].clamp_min(1e-6).median().log() - gt[j][mm].median().log()))
        aligned += aligned_metrics(pred, gt, mask)
        edges += boundary_metrics(pred, gt, mask)
        for j, i in enumerate(idx):
            if i < visuals:
                save_visual(out_dir / 'visuals' / f'{meta["dataset"]}_{meta["split"]}_{i:04d}.png',
                            np.asarray(rgb_arr[i]), gt[j].cpu().numpy(), pred[j].cpu().numpy(), mask[j].cpu().numpy())
    result = {'images': len(raw), 'domain': meta['domain'], 'official_eval': meta.get('official_eval', False),
              'metric': mean_of(raw), 'boundary': mean_of(edges), 'scale_aligned_not_metric': mean_of(aligned),
              'latency_ms_median': 1000 * float(np.median(times[1:] if len(times) > 1 else times)),
              'protocol': {'native': [meta['min_depth'], meta['max_depth']], 'zoedepth': list(zcap) if zcap else None,
                           'eigen_crop': crop is not None}}
    if zoe:
        result['metric_zoedepth'] = mean_of(zoe)
    if log_scales:
        ls = np.asarray(log_scales)
        result['scale_bias'] = float(np.exp(ls.mean()) - 1)
        result['scale_spread'] = float(ls.std())
    if len(by_decode) > 1 or ratio_n:
        result['metric_by_decode'] = {k: mean_of(v) for k, v in by_decode.items()}
        result['boundary_by_decode'] = {k: mean_of(v) for k, v in edges_by_decode.items()}
    if ratio_n:
        result['ratio_mse'] = ratio_sq / ratio_n
    if device.type == 'cuda':
        result['peak_inference_vram_gib'] = torch.cuda.max_memory_allocated(device) / 2**30
    return result


def resolve_device(device: str | torch.device | None) -> torch.device:
    """CUDA unless a device is given explicitly; never a silent CPU fallback."""
    if device is not None:
        return torch.device(device)
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available; pass --device cpu (or mps) explicitly to evaluate without a GPU')
    return torch.device('cuda')


def evaluate_checkpoint(checkpoint: Path | None, data_root: Path, out: Path, device=None, baseline: str | None = None,
                        da2_weights: Path | None = None, da2_max_depth: float = 20.0, max_images: int | None = None,
                        visuals: int = 8, decode: str = 'refined', short_side: int | None = None,
                        queries: int | None = None, query_counts: list[int] | None = None,
                        sweep_images: int = 100) -> dict:
    device = resolve_device(device)
    decode = 'refined' if decode == 'direct' else decode   # old name of the default decode
    if baseline == 'small-refined':
        predictor = SmallRefinedPredictor(device)
    elif baseline == 'da2-metric':
        predictor = DA2MetricPredictor(da2_weights, da2_max_depth, device)
    else:
        predictor = V2Predictor(checkpoint, device, decode, short_side, queries)
    predict = predictor
    report = {'model': predictor.name, 'params': predictor.params, 'decode': decode, 'device': str(device),
              'short_side': short_side or (predictor.model.config.input_short_side if hasattr(predictor, 'model') else None),
              'queries': queries, 'splits': {}}
    for dataset, split, domain in EVAL_SPLITS:
        path = split_dir(data_root, dataset, split)
        ok, why = validate_split(path, quick=True)
        if not ok:
            report['splits'][f'{dataset}/{split}'] = f'not available ({why})'
            continue
        print(f'[eval] {predictor.name} on {dataset}/{split} ({domain})', flush=True)
        report['splits'][f'{dataset}/{split}'] = evaluate_split(predict, path, out, device, max_images, visuals)
    if query_counts and isinstance(predictor, V2Predictor) and predictor.model.is_query_head:
        report['query_sweep'] = query_sweep(predictor, data_root, out, device, query_counts, sweep_images)
        predictor.set_queries(queries)
    out.mkdir(parents=True, exist_ok=True)
    tag = baseline or 'v2'
    (out / f'eval_{tag}_{decode}.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out / f'eval_{tag}_{decode}.md').write_text(markdown(report), encoding='utf-8')
    print(markdown(report), flush=True)
    return report


def query_sweep(predictor: V2Predictor, data_root: Path, out: Path, device, counts: list[int], images: int) -> dict:
    """Accuracy as a function of the number of log-spaced queries (same images for every count)."""
    sweep = {}
    for dataset, split, domain in EVAL_SPLITS:
        path = split_dir(data_root, dataset, split)
        if not validate_split(path, quick=True)[0]:
            continue
        rows = {}
        for q in counts:
            predictor.set_queries(q)
            print(f'[eval] query sweep {dataset}/{split}: {q} queries', flush=True)
            r = evaluate_split(predictor, path, out / 'sweep', device, images, 0, latency_images=10)
            rows[q] = {'ratio_mse': r.get('ratio_mse'), 'latency_ms_median': r['latency_ms_median'],
                       **{k: {m: v.get(m) for m in ('abs_rel', 'rmse', 'd1')} for k, v in r['metric_by_decode'].items()}}
        sweep[f'{dataset}/{split}'] = rows
    return sweep


def _num(v, digits: int = 4) -> str:
    return f'{v:.{digits}f}' if isinstance(v, (int, float)) else '-'


def markdown(report: dict) -> str:
    lines = [f'# Evaluation: {report["model"]} ({report["params"]:,} parameters, decode={report["decode"]})', '',
             '| split | domain | images | AbsRel | RMSE m | MAE m | logRMSE | d1 | d2 | d3 | edge AbsRel | edge F1 | aligned AbsRel | ms/img |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, r in report['splits'].items():
        if isinstance(r, str):
            lines.append(f'| {name} | - | - | {r} |' + ' |' * 10)
            continue
        m, b, a = r['metric'], r['boundary'], r['scale_aligned_not_metric']
        lines.append(f'| {name} | {r["domain"]} | {r["images"]} | {m.get("abs_rel", float("nan")):.4f} | {m.get("rmse", float("nan")):.3f} | '
                     f'{m.get("mae", float("nan")):.3f} | {m.get("log_rmse", float("nan")):.4f} | {m.get("d1", float("nan")):.4f} | '
                     f'{m.get("d2", float("nan")):.4f} | {m.get("d3", float("nan")):.4f} | {b.get("edge_abs_rel", float("nan")):.4f} | '
                     f'{b.get("edge_f1", float("nan")):.3f} | {a.get("abs_rel", float("nan")):.4f} | {r["latency_ms_median"]:.1f} |')
    lines += ['', 'Metric columns are raw metric depth (no rescaling). "aligned AbsRel" uses per-image median scaling and is not metric.']
    zoe = {k: r for k, r in report['splits'].items() if isinstance(r, dict) and r.get('metric_zoedepth')}
    if zoe:
        lines += ['', '## Published-protocol depth caps (ZoeDepth / Depth Anything metric zero-shot), same predictions', '',
                  '| split | cap m | images | AbsRel | RMSE m | d1 | d2 | d3 | scale bias | scale spread (log) |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name, r in zoe.items():
            m = r['metric_zoedepth']
            lines.append(f'| {name} | {r["protocol"]["zoedepth"][1]:g} | {m.get("images")} | {_num(m.get("abs_rel"))} | '
                         f'{_num(m.get("rmse"), 3)} | {_num(m.get("d1"))} | {_num(m.get("d2"))} | {_num(m.get("d3"))} | '
                         f'{_num(r.get("scale_bias"), 3)} | {_num(r.get("scale_spread"), 3)} |')
    decoded = {k: r for k, r in report['splits'].items() if isinstance(r, dict) and 'metric_by_decode' in r}
    if decoded:
        lines += ['', '## By decode (query heads: refined = model output; soft/hard = curve fit before the refiner)', '',
                  '| split | decode | AbsRel | RMSE m | d1 | edge AbsRel | edge F1 |', '|---|---|---:|---:|---:|---:|---:|']
        for name, r in decoded.items():
            for dec, m in r['metric_by_decode'].items():
                b = r['boundary_by_decode'].get(dec, {})
                lines.append(f'| {name} | {dec} | {m.get("abs_rel", float("nan")):.4f} | {m.get("rmse", float("nan")):.3f} | '
                             f'{m.get("d1", float("nan")):.4f} | {b.get("edge_abs_rel", float("nan")):.4f} | {b.get("edge_f1", float("nan")):.3f} |')
            if 'ratio_mse' in r:
                lines.append(f'| {name} | ratio-map MSE | {r["ratio_mse"]:.5f} | | | | |')
    if report.get('query_sweep'):
        lines += ['', '## Accuracy vs number of queries', '', '| split | queries | decode | AbsRel | RMSE m | d1 | ratio MSE | ms/img |',
                  '|---|---:|---|---:|---:|---:|---:|---:|']
        for name, rows in report['query_sweep'].items():
            for q, r in rows.items():
                for dec in ('soft', 'hard', 'refined'):
                    if dec in r:
                        m = r[dec]
                        lines.append(f'| {name} | {q} | {dec} | {_num(m.get("abs_rel"))} | {_num(m.get("rmse"), 3)} | '
                                     f'{_num(m.get("d1"))} | {_num(r.get("ratio_mse"), 5)} | {_num(r.get("latency_ms_median"), 1)} |')
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    import os
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--baseline', choices=('small-refined', 'da2-metric'))
    p.add_argument('--da2-weights', type=Path)
    p.add_argument('--da2-max-depth', type=float, default=20.0, help='20 for Hypersim-trained, 80 for VKITTI-trained')
    p.add_argument('--decode', choices=('refined', 'soft', 'hard', 'hard_refined', 'ratio_fit', 'direct'), default='refined',
                   help='primary output: refined (model output), soft/hard (curve fit before the refiner), '
                        'hard_refined, ratio_fit (original linear-grid decoder); "direct" is the old name of refined')
    p.add_argument('--short-side', type=int, help='input pixel scale (default: the checkpoint\'s, 384; 336 = old V2 eval)')
    p.add_argument('--queries', type=int, help='inference queries (default: the checkpoint\'s, 32)')
    p.add_argument('--query-counts', help='comma list for the accuracy-vs-queries sweep, e.g. 2,4,8,16,32,64')
    p.add_argument('--sweep-images', type=int, default=100)
    p.add_argument('--data-root', type=Path, default=Path(os.environ.get('MAX_DATA', Path.home() / 'vo_max' / 'data')))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--max-images', type=int)
    p.add_argument('--visuals', type=int, default=8)
    p.add_argument('--device')
    a = p.parse_args(argv)
    if not a.checkpoint and not a.baseline:
        p.error('give --checkpoint or --baseline')
    counts = [int(v) for v in a.query_counts.split(',')] if a.query_counts else None
    evaluate_checkpoint(a.checkpoint, a.data_root, a.out, a.device, a.baseline, a.da2_weights, a.da2_max_depth,
                        a.max_images, a.visuals, a.decode, a.short_side, a.queries, counts, a.sweep_images)
    return 0


if __name__ == '__main__':
    sys.exit(main())
