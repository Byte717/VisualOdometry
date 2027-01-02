"""Where a trained run loses accuracy on the development photos (camera unknown).

    python -m research_reset.match.remote.diagnose --out FOLDER --runs detail_depth__long,moge_s__long

For every photo: the raw error; what is left after fixing its overall size (median scale) and after the best scale and
shift; the signed size error; how wide the predicted depth range is against the true one; the error at depth edges against
flat surfaces; error and bias by true distance; the focal length error.  Writes <run>.csv and <run>.json.  Inference only;
development splits only (arkit_dev, hypersim_dev).  A run whose two files exist is skipped.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from research_reset.match import bench, check, data, train

BINS = ((0.1, 1.5), (1.5, 3.0), (3.0, 5.0), (5.0, 20.01))
EDGE_STEP = 0.1                      # a jump of this much in log depth between neighbouring pixels is an edge


def build(name: str):
    """Designs of this package, and of the variants_* modules where they are present."""
    for module in ('variants_loss', 'variants_arch', 'variants_scale', 'variants_twelve', 'variants_moge', 'remote.vitb', 'remote.fine', 'remote.copyb',
                   'remote.distil', 'remote.tokens', 'remote.camrope', 'remote.dualres', 'remote.scalehead', 'remote.loops', 'remote.coupled', 'remote.experts'):
        try:
            found = __import__('research_reset.match.' + module, fromlist=['BUILDERS']).BUILDERS
        except ImportError:
            continue
        if name in found:
            return found[name]()
    return check.build(name)


def infer(model, device, image: np.ndarray):
    """As train.predictor with the camera unknown, returning also the estimated fx / image width (or None)."""
    h, w = image.shape[:2]
    scale = min(1.0, data.W / w)
    small = image if scale == 1 else cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    x = torch.from_numpy(small.astype(np.float32) / 255).permute(2, 0, 1)[None].contiguous().to(device)
    with torch.no_grad():
        out = model.predict(x, None)
    depth = out['depth'][0].float().cpu().numpy()
    if (sh, sw) != (h, w):
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
    K = out.get('K')
    return depth, None if K is None else float(K[0, 0, 0]) / sw


def measure(pred: np.ndarray, depth: np.ndarray, focal, K: np.ndarray):
    m = (depth >= bench.MIN_DEPTH) & (depth <= bench.MAX_DEPTH)
    if int(m.sum()) < 100 or not np.isfinite(pred[m]).all() or (pred[m] <= 0).any():
        return None
    p, d = pred[m].astype(np.float64), depth[m].astype(np.float64)
    scaled = p * np.median(d / p)
    weight = 1.0 / d ** 2                                  # least squares on relative error, scale and shift in depth
    a = np.array([[(weight * p * p).sum(), (weight * p).sum()], [(weight * p).sum(), weight.sum()]])
    scale_shift = np.linalg.solve(a + 1e-9 * np.eye(2), np.array([(weight * p * d).sum(), (weight * d).sum()]))
    affine = np.maximum(scale_shift[0] * p + scale_shift[1], 0.01)
    lp, ld = np.log(p), np.log(d)
    row = {'raw': np.mean(np.abs(p - d) / d), 'scaled': np.mean(np.abs(scaled - d) / d),
           'affine': np.mean(np.abs(affine - d) / d), 'size_log': float(np.median(lp - ld)),
           'range_ratio': float(lp.std() / max(ld.std(), 1e-6)), 'true_median_m': float(np.median(d))}

    log_full = np.where(m, np.log(np.where(m, depth, 1.0)), 0.0).astype(np.float32)
    edge = np.zeros(m.shape, bool)
    jump_x = (np.abs(np.diff(log_full, axis=1)) > EDGE_STEP) & m[:, 1:] & m[:, :-1]
    jump_y = (np.abs(np.diff(log_full, axis=0)) > EDGE_STEP) & m[1:] & m[:-1]
    edge[:, 1:] |= jump_x
    edge[1:] |= jump_y
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)[m]
    error = np.abs(scaled - d) / d
    row['edge_share'] = float(edge.mean())
    row['edge'] = float(error[edge].mean()) if edge.sum() >= 100 else math.nan
    row['flat'] = float(error[~edge].mean()) if (~edge).sum() >= 100 else math.nan
    for i, (low, high) in enumerate(BINS):
        here = (d >= low) & (d < high)
        enough = here.sum() >= 500
        row['err_bin%d' % i] = float(error[here].mean()) if enough else math.nan
        row['bias_bin%d' % i] = float(np.median(np.log(scaled[here] / d[here]))) if enough else math.nan
    row['focal_log'] = math.nan if focal is None else math.log(focal / (float(K[0, 0]) / depth.shape[1]))
    return {k: float(v) for k, v in row.items()}


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv[1:])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = bench.pick_device(None)
    bad = 0
    for run in a.runs.split(','):
        if (out / (run + '.json')).exists() and (out / (run + '.csv')).exists():
            continue
        try:
            saved = torch.load(train.RUNS / run / 'last.pt', map_location='cpu', weights_only=True)
            model = build(saved['config']['model'])
            model.load_state_dict(saved['model'])
            model.to(device).eval()
            rows = []
            for split in train.DEV:
                for item in bench.items(split):
                    pred, focal = infer(model, device, item['image'])
                    row = measure(pred, item['depth'], focal, item['K'])
                    if row is not None:
                        rows.append({'split': split, 'id': item['id'], 'group': item['group'], **row})
            keys = [k for k in rows[0] if k not in ('split', 'id', 'group')]
            summary = {'run': run, 'model': saved['config']['model'], 'step': saved['step'], 'splits': {}}
            for split in train.DEV:
                mine = [r for r in rows if r['split'] == split]
                summary['splits'][split] = {k: float(np.nanmean([r[k] for r in mine])) for k in keys}
                summary['splits'][split]['abs_focal_log'] = float(np.nanmean([abs(r['focal_log']) for r in mine]))
                summary['splits'][split]['abs_size_log'] = float(np.mean([abs(r['size_log']) for r in mine]))
                summary['splits'][split]['images'] = len(mine)
            with (out / (run + '.csv')).open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            train.write(out / (run + '.json'), summary)
            print(run, {s: {k: round(v[k], 3) for k in ('raw', 'scaled', 'affine')} for s, v in summary['splits'].items()}, flush=True)
            del model
            torch.cuda.empty_cache()
        except Exception as error:                          # one broken run must not stop the others
            bad += 1
            print(run, 'FAILED', repr(error)[:300], flush=True)
    return 1 if bad else 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
