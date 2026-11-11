"""Raw metric-depth evaluation on held-out splits, with baselines and visualizations.

  python -m depthModelMax.v2.evaluate --checkpoint RUN/checkpoints/best_infer.pt --out RUN/eval
  python -m depthModelMax.v2.evaluate --baseline small-refined --out reports/v2-baselines
  python -m depthModelMax.v2.evaluate --baseline da2-metric --da2-weights PATH --da2-max-depth 20

Reported per split (indoor and outdoor separately):
  * raw metric metrics (no rescaling): AbsRel, SqRel, RMSE, MAE, log RMSE, SILog, d1-d3
  * boundary metrics: AbsRel/RMSE near depth edges, edge precision/recall/F1
  * scale-aligned metrics (per-image median scaling) in a separate block; not metric depth
  * parameters, median latency, peak inference VRAM
NYU uses the standard Eigen crop. Predictions are upsampled to the stored
ground-truth resolution (native resolution for the official eval splits).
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
from .metrics import aligned_metrics, boundary_metrics, depth_metrics, eigen_crop_mask, mean_of

REPO = Path(__file__).resolve().parents[2]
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
    def __init__(self, checkpoint: Path, device) -> None:
        from .model import count_parameters, load_inference
        self.model = load_inference(checkpoint, device)
        self.name = f'v2:{Path(checkpoint).parent.parent.name}'
        self.params = count_parameters(self.model)['total']
        self.device = device

    def __call__(self, rgb01: torch.Tensor) -> torch.Tensor:
        return self.model.predict(rgb01.to(self.device))

    def ratio_fit(self, rgb01: torch.Tensor, queries: int = 32, dmin: float = 0.5, dmax: float = 10.0) -> torch.Tensor:
        """Baseline decoder: fit predicted responses to ideal ratio curves (depthModelMax.endpoints)."""
        from depthModelMax.endpoints import probabilitiesToDepth
        from .model import normalize
        B, _, H, W = rgb01.shape
        scale = 336 / min(H, W)
        size = (round(H * scale / 14) * 14, round(W * scale / 14) * 14)
        x = normalize(F.interpolate(rgb01.to(self.device), size, mode='bilinear', align_corners=False, antialias=True))
        with torch.no_grad():
            out = self.model(x)
            q = torch.linspace(dmin, dmax, queries, device=x.device)
            maps = self.model.response_maps(out, q[None].expand(B, -1))
            depth = probabilitiesToDepth(maps, q)
        return F.interpolate(depth[:, None], (H, W), mode='bilinear', align_corners=False)[:, 0]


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


def evaluate_split(predict, path: Path, out_dir: Path, device, max_images: int | None, visuals: int,
                   batch: int = 1) -> dict:
    meta = read_meta(path)
    rgb_arr = np.load(path / 'rgb.npy', mmap_mode='r')
    depth_arr = np.load(path / 'depth.npy', mmap_mode='r')
    n = min(meta['count'], max_images or meta['count'])
    raw, aligned, edges, times = [], [], [], []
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
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        pred = predict(rgb).float()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        times.append((time.perf_counter() - t0) / len(idx))
        if pred.shape[-2:] != gt.shape[-2:]:
            pred = F.interpolate(pred[:, None], gt.shape[-2:], mode='bilinear', align_corners=False)[:, 0]
        raw += depth_metrics(pred, gt, mask)
        aligned += aligned_metrics(pred, gt, mask)
        edges += boundary_metrics(pred, gt, mask)
        for j, i in enumerate(idx):
            if i < visuals:
                save_visual(out_dir / 'visuals' / f'{meta["dataset"]}_{meta["split"]}_{i:04d}.png',
                            np.asarray(rgb_arr[i]), gt[j].cpu().numpy(), pred[j].cpu().numpy(), mask[j].cpu().numpy())
    result = {'images': len(raw), 'domain': meta['domain'], 'official_eval': meta.get('official_eval', False),
              'metric': mean_of(raw), 'boundary': mean_of(edges), 'scale_aligned_not_metric': mean_of(aligned),
              'latency_ms_median': 1000 * float(np.median(times[1:] if len(times) > 1 else times))}
    if device.type == 'cuda':
        result['peak_inference_vram_gib'] = torch.cuda.max_memory_allocated(device) / 2**30
    return result


def evaluate_checkpoint(checkpoint: Path | None, data_root: Path, out: Path, device=None, baseline: str | None = None,
                        da2_weights: Path | None = None, da2_max_depth: float = 20.0, max_images: int | None = None,
                        visuals: int = 8, decode: str = 'direct') -> dict:
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if baseline == 'small-refined':
        predictor = SmallRefinedPredictor(device)
    elif baseline == 'da2-metric':
        predictor = DA2MetricPredictor(da2_weights, da2_max_depth, device)
    else:
        predictor = V2Predictor(checkpoint, device)
    predict = predictor.ratio_fit if decode == 'ratio_fit' else predictor
    report = {'model': predictor.name, 'params': predictor.params, 'decode': decode, 'device': str(device), 'splits': {}}
    for dataset, split, domain in EVAL_SPLITS:
        path = split_dir(data_root, dataset, split)
        ok, why = validate_split(path, quick=True)
        if not ok:
            report['splits'][f'{dataset}/{split}'] = f'not available ({why})'
            continue
        print(f'[eval] {predictor.name} on {dataset}/{split} ({domain})', flush=True)
        report['splits'][f'{dataset}/{split}'] = evaluate_split(predict, path, out, device, max_images, visuals)
    out.mkdir(parents=True, exist_ok=True)
    tag = baseline or 'v2'
    (out / f'eval_{tag}_{decode}.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out / f'eval_{tag}_{decode}.md').write_text(markdown(report), encoding='utf-8')
    print(markdown(report), flush=True)
    return report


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
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    import os
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--baseline', choices=('small-refined', 'da2-metric'))
    p.add_argument('--da2-weights', type=Path)
    p.add_argument('--da2-max-depth', type=float, default=20.0, help='20 for Hypersim-trained, 80 for VKITTI-trained')
    p.add_argument('--decode', choices=('direct', 'ratio_fit'), default='direct')
    p.add_argument('--data-root', type=Path, default=Path(os.environ.get('MAX_DATA', Path.home() / 'vo_max' / 'data')))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--max-images', type=int)
    p.add_argument('--visuals', type=int, default=8)
    p.add_argument('--device')
    a = p.parse_args(argv)
    if not a.checkpoint and not a.baseline:
        p.error('give --checkpoint or --baseline')
    evaluate_checkpoint(a.checkpoint, a.data_root, a.out, a.device, a.baseline, a.da2_weights, a.da2_max_depth,
                        a.max_images, a.visuals, a.decode)
    return 0


if __name__ == '__main__':
    sys.exit(main())
