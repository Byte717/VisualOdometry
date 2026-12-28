"""The measures bench.py does not have, and learning curves from the snapshots.  Reports only; nothing is selected on these.

    python -m research_reset.match.extras <run> [<run> ...]            # final weights
    python -m research_reset.match.extras --curves <run> [...]         # every snapshot, development sets only

Camera unknown (protocol U).  Adds to bench's numbers: RMSE (m); the absolute global log-scale error is bench's `size`.
On the rendered dev set only (its depth is exact): boundary F1 in Depth Pro's definition (neighbour depth ratios over
thresholds 1.05-1.25, our implementation) and the mean angle between surface normals, both with the true camera.
DIODE outdoor is added as an outdoor set, scored to 80 m: no model here has seen an outdoor photo.
"""
from __future__ import annotations

import io
import json
import sys
import zipfile

import cv2
import numpy as np
import torch
from PIL import Image

from research_reset.match import bench
from research_reset.match.check import build
from research_reset.match.snapshots import OUT as SNAPSHOTS
from research_reset.match.train import CAMPAIGN, RUNS, predictor, write

SPLITS = ('arkit_dev', 'hypersim_dev', 'diode_in', 'diode_out')
THRESHOLDS = np.linspace(1.05, 1.25, 10)


def outdoor():
    with zipfile.ZipFile(bench.SCRATCH / 'bench' / 'DIODE.zip') as z:
        names = set(z.namelist())
        for m in sorted(n for n in names if n.endswith('/meta.json') and '/outdoor/' in n):
            folder = m[:-len('meta.json')]
            image = next(folder + f for f in ('image.jpg', 'image.png') if folder + f in names)
            rgb = np.array(Image.open(io.BytesIO(z.read(image))).convert('RGB'))
            depth = bench.decode_log_depth(z.read(folder + 'depth.png'))
            h, w = depth.shape
            K = np.diag([w, h, 1.0]) @ np.array(json.loads(z.read(m))['intrinsics'], float)
            yield {'id': folder.rstrip('/'), 'group': folder.split('/')[3], 'image': rgb, 'depth': depth, 'K': K.astype(np.float32)}


def boundaries(depth, valid, t):
    """Four boolean maps: the far side of a neighbour pair is more than t times the near side."""
    out = []
    for a, b, m in ((depth[:, 1:], depth[:, :-1], valid[:, 1:] & valid[:, :-1]),
                    (depth[1:], depth[:-1], valid[1:] & valid[:-1])):
        out.append(m & (a > t * b))
        out.append(m & (b > t * a))
    return out


def boundary_f1(pred, depth, valid):
    scores = []
    for t in THRESHOLDS:
        p, g = boundaries(pred, valid, t), boundaries(depth, valid, t)
        hit = sum(int((a & b).sum()) for a, b in zip(p, g))
        found, true = sum(int(a.sum()) for a in p), sum(int(b.sum()) for b in g)
        if true == 0:
            continue
        precision, recall = hit / found if found else 0.0, hit / true
        scores.append((t, 2 * precision * recall / (precision + recall) if hit else 0.0))
    return float(sum(t * f for t, f in scores) / sum(t for t, _ in scores)) if scores else float('nan')


def normals(depth, K):
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    points = np.stack(((u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth), -1)
    n = np.cross(points[1:-1, 2:] - points[1:-1, :-2], points[2:, 1:-1] - points[:-2, 1:-1])
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


def normal_angle(pred, depth, valid, K):
    inner = valid[1:-1, 1:-1] & valid[1:-1, 2:] & valid[1:-1, :-2] & valid[2:, 1:-1] & valid[:-2, 1:-1]
    cosine = (normals(pred, K) * normals(depth, K)).sum(-1).clip(-1, 1)
    return float(np.degrees(np.arccos(cosine[inner])).mean()) if inner.any() else float('nan')


def score(predict, split):
    far = 80.0 if split == 'diode_out' else bench.MAX_DEPTH
    rows = []
    for item in (outdoor() if split == 'diode_out' else bench.items(split)):
        depth = item['depth'].astype(np.float64)
        valid = np.isfinite(depth) & (depth >= bench.MIN_DEPTH) & (depth <= far)
        if valid.sum() < 100:
            continue
        pred = np.asarray(predict(item['image'], None), np.float64)
        p, d = pred[valid], depth[valid]
        aligned = p * np.median(d / p)
        row = {'absrel': float(np.mean(np.abs(p - d) / d)), 'd1': float(np.mean(np.maximum(p / d, d / p) < 1.25)),
               'absrel_si': float(np.mean(np.abs(aligned - d) / d)), 'size': float(abs(np.median(np.log(p / d)))),
               'rmse': float(np.sqrt(np.mean((p - d) ** 2)))}
        if split == 'hypersim_dev':
            clean = np.where(valid, depth, 1.0)
            row['boundary_f1'] = boundary_f1(pred, clean, valid)
            row['normal_deg'] = normal_angle(pred, clean, valid, item['K'])
        rows.append(row)
    return {**{k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}, 'images': len(rows)}


def load(run, weights, device):
    cfg = json.loads((CAMPAIGN / 'experiments' / run / 'config.json').read_text())['config']
    model = build(cfg['model'])
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True)['model'])
    return predictor(model.to(device).eval(), device)


def main(argc: int, *argv: str) -> int:
    curves = '--curves' in argv
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    for run in (a for a in argv[1:] if a != '--curves'):
        if curves:
            out = {}
            files = sorted(SNAPSHOTS.glob(f'{run}/m*.pt'), key=lambda f: int(f.stem[1:])) + [RUNS / run / 'last.pt']
            for weights in files:
                step = torch.load(weights, map_location='cpu', weights_only=True)['step']
                predict = load(run, weights, device)
                out[step] = {s: score(predict, s) for s in ('arkit_dev', 'hypersim_dev')}
                write(CAMPAIGN / 'experiments' / f'CURVE_{run}' / 'result.json', out)
                print(run, step, {s: round(v['absrel'], 4) for s, v in out[step].items()}, flush=True)
        else:
            predict = load(run, RUNS / run / 'last.pt', device)
            out = {}
            for split in SPLITS:
                out[split] = score(predict, split)
                write(CAMPAIGN / 'experiments' / f'EXTRA_{run}' / 'result.json', out)
                print(run, split, {k: round(v, 4) for k, v in out[split].items()}, flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
