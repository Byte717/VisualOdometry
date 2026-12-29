"""Training batches for the level field: the same photos, in the same order, with the same augmentation, for every model.

Sources are frames.jsonl files of 640 x 480 frames (depth PNG in millimetres, K in pixels):
    arkit     iPad photos with LiDAR depth (soft edges: sharp = False)
    hypersim  rendered rooms with exact depth (sharp = True), if fetched
A batch is a pure function of (seed, step), so a resumed or repeated run sees the same stream.
"""
from __future__ import annotations

import hashlib
import json

import cv2
import numpy as np
import torch

from research_reset.match.bench import SCRATCH

SOURCES = {'arkit': SCRATCH / 'arkit_vga', 'hypersim': SCRATCH / 'hypersim_vga'}
H, W = 480, 640
MIN_DEPTH, MAX_DEPTH = 0.1, 20.0


def rows(source: str, split: str = 'train'):
    root = SOURCES[source]
    out = [json.loads(line) for line in (root / 'frames.jsonl').read_text().splitlines()]
    out = sorted((r for r in out if r['split'] == split), key=lambda r: r['id'])
    for r in out:
        r['root'], r['sharp'] = root, source == 'hypersim'
    return out


def load(row):
    image = cv2.cvtColor(cv2.imread(str(row['root'] / row['image']), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    depth = cv2.imread(str(row['root'] / row['depth']), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
    assert image.shape == (H, W, 3) and depth.shape == (H, W), (row['id'], image.shape, depth.shape)
    return image.astype(np.float32) / 255, depth, np.array(row['K'], np.float32)


MEAN = np.array([0.485, 0.456, 0.406], np.float32)


def augment(image, depth, K, rng, zoom_max: float = 1.25, zoom_min: float = 0.8, centre=None, still: bool = False):
    """Zoom zoom_min-zoom_max (depth values unchanged, K scaled), placement, mirror, then brightness, contrast, saturation.

    A zoom below 1 leaves a flat border from which the zoom can be read; focal-length experiments use zoom_min 1.  centre
    bounds how far (fraction of the frame) a crop may sit from the middle; None places it anywhere, as the level field does.
    still keeps the photo as it is, without zoom or border (PREREG stage 8b); the zoom and crop are drawn all the same, so
    the mirroring and colours, and every later photo of the batch, match a run without it."""
    zoom = float(np.exp(rng.uniform(np.log(zoom_min), np.log(zoom_max))))
    nh, nw = int(round(H * zoom)), int(round(W * zoom))
    # offsets of the output window inside the zoomed image (negative: the zoomed image sits inside the canvas)
    def offset(spare, size):
        low, high = min(0, spare), max(0, spare)
        if centre is not None:
            low, high = max(low, spare // 2 - int(centre * size)), min(high, spare // 2 + int(centre * size))
        return int(rng.integers(low, high + 1))
    ox, oy = offset(nw - W, W), offset(nh - H, H)
    if still:
        nw, nh, ox, oy = W, H, 0, 0
    image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    depth = cv2.resize(depth, (nw, nh), interpolation=cv2.INTER_NEAREST)
    sx, sy = nw / W, nh / H
    K = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], np.float32) @ K
    canvas = np.empty((H, W, 3), np.float32)
    canvas[:] = MEAN
    target = np.zeros((H, W), np.float32)
    ys, xs = max(0, -oy), max(0, -ox)
    ye, xe = min(H, nh - oy), min(W, nw - ox)
    canvas[ys:ye, xs:xe] = image[ys + oy:ye + oy, xs + ox:xe + ox]
    target[ys:ye, xs:xe] = depth[ys + oy:ye + oy, xs + ox:xe + ox]
    K = K.copy()
    K[0, 2] -= ox
    K[1, 2] -= oy
    if rng.random() < 0.5:
        canvas, target = canvas[:, ::-1], target[:, ::-1]
        K[0, 2] = W - K[0, 2]
    b, c, s = rng.uniform(0.8, 1.2, 3)
    canvas = np.clip(canvas * b, 0, 1)
    canvas = np.clip((canvas - canvas.mean()) * c + canvas.mean(), 0, 1)
    grey = canvas @ np.array([0.299, 0.587, 0.114], np.float32)
    canvas = np.clip(grey[..., None] + (canvas - grey[..., None]) * s, 0, 1)
    return np.ascontiguousarray(canvas, np.float32), np.ascontiguousarray(target), K


class Stream:
    def __init__(self, sources, batch: int, seed: int, zoom_max: float = 1.25, zoom_min: float = 0.8, centre=None,
                 still: float = 0.0):
        self.batch, self.seed, self.zoom, self.still = batch, seed, (zoom_max, zoom_min, centre), still
        self.pools = {s: rows(s) for s in sources}
        assert all(self.pools.values()), {s: len(v) for s, v in self.pools.items()}
        if len(sources) == 2:                                        # three quarters real, one quarter rendered
            rendered = batch // 4
            self.share = {'arkit': batch - rendered, 'hypersim': rendered}
        else:
            self.share = {sources[0]: batch}

    def manifest(self):
        ids = {s: [r['id'] for r in v] for s, v in self.pools.items()}
        return {'frames': {s: len(v) for s, v in ids.items()}, 'share': self.share,
                'sha256': hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest()}

    def __call__(self, step: int, device):
        rng = np.random.default_rng([self.seed, step])
        picked = []
        for source, n in self.share.items():
            pool = self.pools[source]
            picked += [pool[i] for i in rng.choice(len(pool), n, replace=False)]
        picked = [picked[i] for i in rng.permutation(len(picked))]
        images, depths, Ks = [], [], []
        # its own stream of draws, so that which photos are kept as they are does not move any other draw
        as_is = np.random.default_rng([self.seed, step, 1]).random(len(picked)) < self.still
        for row, keep in zip(picked, as_is):
            image, depth, K = augment(*load(row), rng, *self.zoom, still=bool(keep))
            images.append(image)
            depths.append(depth)
            Ks.append(K)
        depth = torch.from_numpy(np.stack(depths)).to(device)
        valid = torch.isfinite(depth) & (depth >= MIN_DEPTH) & (depth <= MAX_DEPTH)
        return {'image': torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().to(device),
                'depth': torch.where(valid, depth, 0.0), 'valid': valid, 'K': torch.from_numpy(np.stack(Ks)).to(device),
                'sharp': torch.tensor([r['sharp'] for r in picked], device=device)}
