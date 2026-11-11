"""Training/validation datasets over the processed caches.

Training draws from several datasets with explicit sampling weights so small
datasets (NYU: 795 images) are neither drowned out nor repeated thousands of
times more often than intended. Validation comes only from training-side
splits (held-out scenes or a dataset's own non-benchmark ``val`` split);
splits marked ``official_eval`` are refused here.

Augmentation is metric-safe: random crops and horizontal flips change neither
depth nor intrinsics' focal length; there is no random rescaling, which would
silently change the apparent metric scale.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .common import read_meta, split_dir, validate_split


@dataclass
class Split:
    name: str
    path: Path
    meta: dict
    scenes: list[str]
    indices: np.ndarray

    def open(self):
        rgb = np.load(self.path / 'rgb.npy', mmap_mode='r')
        depth = np.load(self.path / 'depth.npy', mmap_mode='r')
        return rgb, depth


def _scene_holdout(scene: str, fraction: float, seed: int) -> bool:
    h = int(hashlib.sha1(f'{seed}:{scene}'.encode()).hexdigest()[:8], 16)
    return (h % 10_000) < fraction * 10_000


def _load(path: Path) -> tuple[dict, list[str]]:
    meta = read_meta(path)
    rows = [json.loads(line) for line in (path / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    return meta, [str(r.get('scene', r['index'])) for r in rows]


def build_splits(cache: Path, datasets: list[str], val_fraction: float = 0.1, seed: int = 0,
                 max_val: int = 400) -> tuple[list[Split], list[Split], dict]:
    """Return (train splits, val splits, description) for the requested datasets that are ready."""
    train, val, info = [], [], {}
    for name in datasets:
        tr = split_dir(cache, name, 'train')
        ok, why = validate_split(tr, quick=True)
        if not ok:
            info[name] = f'skipped: train split not ready ({why})'
            continue
        meta, scenes = _load(tr)
        if meta.get('official_eval'):
            raise RuntimeError(f'{tr} is marked official_eval and must not be used for training')
        idx = np.arange(meta['count'])
        own_val = split_dir(cache, name, 'val')
        if validate_split(own_val, quick=True)[0] and not read_meta(own_val).get('official_eval'):
            vmeta, vscenes = _load(own_val)
            train.append(Split(name, tr, meta, scenes, idx))
            vidx = np.arange(vmeta['count'])
            val.append(Split(name, own_val, vmeta, vscenes, _subsample(vidx, max_val)))
            info[name] = {'train': len(idx), 'val': len(val[-1].indices), 'val_source': 'dataset val split'}
            continue
        held = np.array([_scene_holdout(s, val_fraction, seed) for s in scenes])
        if held.all() or not held.any():  # tiny datasets: hold out every 10th scene in sorted order
            uniq = sorted(set(scenes))
            chosen = set(uniq[::max(2, round(1 / val_fraction))])
            held = np.array([s in chosen for s in scenes])
        train.append(Split(name, tr, meta, scenes, idx[~held]))
        val.append(Split(name, tr, meta, scenes, _subsample(idx[held], max_val)))
        info[name] = {'train': int((~held).sum()), 'val': len(val[-1].indices),
                      'val_source': f'scene-disjoint holdout of train ({val_fraction:.0%} of scenes)',
                      'val_scenes': sorted(set(np.array(scenes)[held].tolist()))[:50]}
    return train, val, info


def _subsample(idx: np.ndarray, n: int) -> np.ndarray:
    if len(idx) <= n:
        return idx
    return idx[np.linspace(0, len(idx) - 1, n).astype(int)]


class TrainDataset(Dataset):
    """Item i is a (split, row) pair. Returns uint8 RGB crop, depth crop, mask, and depth range."""

    def __init__(self, splits: list[Split], crop: tuple[int, int], augment: bool = True) -> None:
        self.splits = splits
        self.crop = crop
        self.augment = augment
        self.offsets = np.cumsum([0] + [len(s.indices) for s in splits])
        self._arrays = [None] * len(splits)

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def locate(self, i: int) -> tuple[int, int]:
        s = int(np.searchsorted(self.offsets, i, side='right') - 1)
        return s, int(self.splits[s].indices[i - self.offsets[s]])

    def __getitem__(self, i: int):
        s, row = self.locate(i)
        if self._arrays[s] is None:  # open lazily inside each worker
            self._arrays[s] = self.splits[s].open()
        rgb_arr, depth_arr = self._arrays[s]
        rng = np.random.default_rng((i * 1_000_003 + torch.initial_seed()) % 2**63)
        rgb, depth = np.asarray(rgb_arr[row]), np.asarray(depth_arr[row], dtype=np.float32)
        H, W = depth.shape
        ch, cw = self.crop
        if H < ch or W < cw:  # pad (masked) when a cached image is smaller than the crop
            ph, pw = max(0, ch - H), max(0, cw - W)
            rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)))
            depth = np.pad(depth, ((0, ph), (0, pw)))
            H, W = depth.shape
        y = int(rng.integers(0, H - ch + 1)) if self.augment else (H - ch) // 2
        x = int(rng.integers(0, W - cw + 1)) if self.augment else (W - cw) // 2
        rgb, depth = rgb[y:y + ch, x:x + cw], depth[y:y + ch, x:x + cw]
        if self.augment and rng.random() < 0.5:
            rgb, depth = rgb[:, ::-1], depth[:, ::-1]
        rgb = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
        depth = torch.from_numpy(np.ascontiguousarray(depth))[None]
        meta = self.splits[s].meta
        return {'rgb': rgb, 'depth': depth, 'mask': depth > 0, 'dataset': s,
                'dmin': torch.tensor(meta['min_depth']), 'dmax': torch.tensor(meta['max_depth'])}


class WeightedDistributedSampler(Sampler[int]):
    """Deterministic, resumable weighted sampling across datasets, sharded by rank.

    Each "virtual epoch" draws ``epoch_size`` items; dataset d is picked with
    probability ``weights[d]`` and a row uniformly within it. State is
    (epoch, offset) so a resumed run continues the exact same stream.
    """

    def __init__(self, dataset: TrainDataset, weights: list[float], epoch_size: int, rank: int, world: int, seed: int) -> None:
        self.ds, self.rank, self.world, self.seed = dataset, rank, world, seed
        w = np.asarray(weights, dtype=np.float64)
        self.p = w / w.sum()
        self.epoch_size = int(math.ceil(epoch_size / world) * world)
        self.epoch, self.offset = 0, 0

    def __len__(self) -> int:
        return self.epoch_size // self.world - self.offset

    def set_state(self, epoch: int, offset: int) -> None:
        self.epoch, self.offset = epoch, offset

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        which = rng.choice(len(self.p), size=self.epoch_size, p=self.p)
        sizes = np.diff(self.ds.offsets)
        rows = (rng.random(self.epoch_size) * sizes[which]).astype(np.int64)
        items = self.ds.offsets[which] + rows
        mine = items[self.rank::self.world]
        return iter(mine[self.offset:].tolist())


class ValDataset(Dataset):
    """Whole cached images, resized to the model input with aspect ratio preserved (multiple of 14)."""

    def __init__(self, split: Split, short_side: int = 336) -> None:
        self.split = split
        H, W = split.meta['height'], split.meta['width']
        scale = short_side / min(H, W)
        self.size = (max(14, round(H * scale / 14) * 14), max(14, round(W * scale / 14) * 14))
        self._arrays = None

    def __len__(self) -> int:
        return len(self.split.indices)

    def __getitem__(self, i: int):
        if self._arrays is None:
            self._arrays = self.split.open()
        rgb_arr, depth_arr = self._arrays
        row = int(self.split.indices[i])
        rgb = torch.from_numpy(np.array(rgb_arr[row])).permute(2, 0, 1)
        depth = torch.from_numpy(np.asarray(depth_arr[row], dtype=np.float32))[None]
        return {'rgb': rgb, 'depth': depth, 'mask': depth > 0,
                'dmin': torch.tensor(self.split.meta['min_depth']), 'dmax': torch.tensor(self.split.meta['max_depth'])}


def gpu_color_augment(rgb01: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Per-image brightness/contrast/saturation/gamma jitter on the GPU (depth unchanged)."""
    B = rgb01.shape[0]
    r = lambda lo, hi: (lo + (hi - lo) * torch.rand(B, 1, 1, 1, device=rgb01.device, generator=generator))
    x = rgb01 * r(0.8, 1.2)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * r(0.8, 1.2) + mean
    gray = x.mean(1, keepdim=True)
    x = (x - gray) * r(0.8, 1.2) + gray
    return x.clamp(0, 1) ** r(0.9, 1.1)
