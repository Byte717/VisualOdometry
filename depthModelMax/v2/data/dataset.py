"""Training/validation datasets over the processed caches.

Training draws from several datasets with explicit sampling weights so small
datasets (NYU: 795 images) are neither drowned out nor repeated thousands of
times more often than intended. Validation comes only from training-side
splits (held-out scenes or a dataset's own non-benchmark ``val`` split);
splits marked ``official_eval`` are refused here.

Augmentation never changes the scene: random crops and horizontal flips leave
depth unchanged and update the intrinsics exactly (``camera.py``). Every item
carries ``camera`` = (fx, fy, cx, cy) in pixels of the returned crop. Random
zoom is off by default; when enabled (``scale_aug``) its meaning is explicit:

* ``zoom_mode='camera'``: a real camera zoom. The intrinsics scale with the
  magnification, depth is unchanged. Physically exact; for camera-aware models.
* ``zoom_mode='canonical'`` (the earlier behaviour): a scene-scale relabel.
  Depth is divided by the magnification and the focal length is kept, i.e.
  "the same picture from the original camera in a world 1/s as large". Only
  meaningful for models without camera input.

Validation runs at the training pixel scale (short side 384, padded to a
multiple of 14), not at a resized 336 px short side.

Focal length: each dataset's native focal length (``NATIVE_FOCAL``) is
converted to the cached resolution (``focal_px``) and returned with every item.
At the training scale NYU is about 415 px, DIODE and Hypersim about 443 px, and
Virtual KITTI 2 about 740 px; the trainer logs this and can optionally train in
a canonical camera (``--canonical-focal``).

Mixed-domain datasets (DIODE ``train`` merges indoor and outdoor scans) carry
a per-row domain taken from the manifest scene path. It is used to

* hold out validation scenes per domain, so indoor and outdoor are both
  validated (reported separately as ``diode_indoor`` / ``diode_outdoor``);
* give each row a depth range for query sampling from its own domain
  (indoor 0.1-50 m, outdoor 0.1-300 m) instead of the merged 0.1-300 m;
* optionally balance sampling between domains inside a dataset.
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

from .. import camera as cam
from .common import read_meta, split_dir, validate_split


# Bumped when the trainer starts relying on new dataset interfaces (train.py checks it at import).
# 2: per-row domains, Split.domain_of/depth_range, TrainDataset.groups, domain-balanced sampler + draw_fractions,
#    ValDataset(split, short_side) without resizing.
# 3: item/val 'focal', Split.focal, sampler stream_size (world-size independent stream), TrainDataset scale_aug.
# 4: item/val 'camera' (fx, fy, cx, cy) + 'camera_ok', TrainDataset zoom_mode ('camera' | 'canonical').
DATASET_API = 4

DOMAIN_RANGES = {'indoor': (0.1, 50.0), 'outdoor': (0.1, 300.0)}

# Native horizontal focal length (px) and the native image width it refers to.
#   NYU Depth V2 (Kinect RGB, Silberman et al. 2012): fx 518.86 at 640x480
#   DIODE (Vasiljevic et al. 2019, devkit intrinsics): fx 886.81 at 1024x768
#   Hypersim: nominal 60 deg horizontal FOV at 1024x768 -> fx 886.81 (a few scenes deviate)
#   Virtual KITTI 2: fx 725.0087 at 1242x375
NATIVE_FOCAL = {'nyu': (518.8579, 640), 'diode': (886.81, 1024), 'hypersim': (886.81, 1024), 'vkitti2': (725.0087, 1242)}


def focal_px(meta: dict) -> float:
    """Horizontal focal length in pixels at the stored (cached) resolution; 0.0 when unknown."""
    entry = NATIVE_FOCAL.get(meta.get('dataset'))
    if not entry:
        return 0.0
    fx, native_w = entry
    return float(fx * meta['width'] / native_w)


@dataclass
class Split:
    name: str
    path: Path
    meta: dict
    scenes: list[str]
    indices: np.ndarray
    domains: np.ndarray | None = None   # per row of the whole split (not per ``indices`` entry)

    def domain_of(self, row: int) -> str:
        if self.domains is not None:
            return str(self.domains[row])
        return self.meta.get('domain') if self.meta.get('domain') in DOMAIN_RANGES else 'indoor'

    def depth_range(self, row: int) -> tuple[float, float]:
        lo, hi = float(self.meta['min_depth']), float(self.meta['max_depth'])
        if self.meta.get('domain') == 'mixed':
            dlo, dhi = DOMAIN_RANGES[self.domain_of(row)]
            lo, hi = max(lo, dlo), min(hi, dhi)
        return lo, hi

    def focal(self) -> float:
        return focal_px(self.meta)

    def intrinsics(self):
        """(fx, fy, cx, cy) at the cached resolution, or None (no calibration: see camera.py)."""
        return cam.intrinsics_for(self.meta)

    def open(self):
        rgb = np.load(self.path / 'rgb.npy', mmap_mode='r')
        depth = np.load(self.path / 'depth.npy', mmap_mode='r')
        return rgb, depth


def _scene_holdout(scene: str, fraction: float, seed: int) -> bool:
    h = int(hashlib.sha1(f'{seed}:{scene}'.encode()).hexdigest()[:8], 16)
    return (h % 10_000) < fraction * 10_000


def _row_domain(row: dict, meta: dict) -> str:
    if row.get('domain') in DOMAIN_RANGES:
        return row['domain']
    if meta.get('domain') in DOMAIN_RANGES:
        return meta['domain']
    scene = str(row.get('scene', '')).lower()   # DIODE: 'indoors/scene_00019', 'outdoor/scene_00006'
    if scene.startswith('indoor'):
        return 'indoor'
    if scene.startswith('outdoor'):
        return 'outdoor'
    return 'indoor'


def _load(path: Path) -> tuple[dict, list[str], np.ndarray]:
    meta = read_meta(path)
    rows = [json.loads(line) for line in (path / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    return meta, [str(r.get('scene', r['index'])) for r in rows], np.array([_row_domain(r, meta) for r in rows])


def _holdout(scenes: list[str], fraction: float, seed: int) -> np.ndarray:
    """Scene-level holdout (the original rule): hash-selected scenes, or every 10th scene for tiny datasets."""
    held = np.array([_scene_holdout(s, fraction, seed) for s in scenes], dtype=bool)
    if len(scenes) and (held.all() or not held.any()):
        uniq = sorted(set(scenes))
        chosen = set(uniq[::max(2, round(1 / fraction))])
        held = np.array([s in chosen for s in scenes], dtype=bool)
    return held


def _stratified_holdout(scenes: list[str], domains: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Apply the scene holdout separately inside each domain. Single-domain datasets get the original split."""
    scenes_arr = np.array(scenes)
    held = np.zeros(len(scenes), dtype=bool)
    for dom in np.unique(domains):
        rows = np.flatnonzero(domains == dom)
        if len(set(scenes_arr[rows].tolist())) < 2:   # never hold out a domain's only scene
            continue
        held[rows] = _holdout(scenes_arr[rows].tolist(), fraction, seed)
    return held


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
        meta, scenes, domains = _load(tr)
        if meta.get('official_eval'):
            raise RuntimeError(f'{tr} is marked official_eval and must not be used for training')
        idx = np.arange(meta['count'])
        own_val = split_dir(cache, name, 'val')
        if validate_split(own_val, quick=True)[0] and not read_meta(own_val).get('official_eval'):
            vmeta, vscenes, vdomains = _load(own_val)
            train.append(Split(name, tr, meta, scenes, idx, domains))
            vsplits = _val_by_domain(name, own_val, vmeta, vscenes, vdomains, np.arange(vmeta['count']), max_val)
            val += vsplits
            info[name] = {'train': len(idx), 'train_by_domain': _counts(domains[idx]),
                          'val': {s.name: len(s.indices) for s in vsplits}, 'val_source': 'dataset val split'}
            continue
        held = _stratified_holdout(scenes, domains, val_fraction, seed)
        train.append(Split(name, tr, meta, scenes, idx[~held], domains))
        vsplits = _val_by_domain(name, tr, meta, scenes, domains, idx[held], max_val)
        val += vsplits
        info[name] = {'train': int((~held).sum()), 'train_by_domain': _counts(domains[~held]),
                      'val': {s.name: len(s.indices) for s in vsplits},
                      'val_source': f'scene-disjoint holdout of train ({val_fraction:.0%} of scenes, per domain)',
                      'val_scenes': sorted(set(np.array(scenes)[held].tolist()))[:50]}
    return train, val, info


def _counts(domains: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(domains, return_counts=True)
    return {str(v): int(c) for v, c in zip(values, counts)}


def _val_by_domain(name, path, meta, scenes, domains, rows, max_val) -> list[Split]:
    """One validation split per domain present (named ``dataset`` or ``dataset_domain`` when mixed)."""
    present = sorted(set(domains[rows].tolist())) if len(rows) else []
    if len(present) <= 1:
        return [Split(name, path, meta, scenes, _subsample(rows, max_val), domains)] if len(rows) else []
    return [Split(f'{name}_{d}', path, meta, scenes, _subsample(rows[domains[rows] == d], max_val), domains)
            for d in present]


def _subsample(idx: np.ndarray, n: int) -> np.ndarray:
    if len(idx) <= n:
        return idx
    return idx[np.linspace(0, len(idx) - 1, n).astype(int)]


class TrainDataset(Dataset):
    """Item i is a (split, row) pair. Returns uint8 RGB crop, depth crop, mask, depth range, and focal length.

    ``scale_aug`` > 0 enables metric-consistent random zoom with probability
    ``scale_aug_prob``: a source window of size crop/s is resized to the crop
    and depth is divided by s, with s log-uniform in [max(1 - a, crop/image), 1 + a].
    With ``scale_aug`` = 0 (default) items are bit-identical to earlier versions.
    """

    def __init__(self, splits: list[Split], crop: tuple[int, int], augment: bool = True,
                 scale_aug: float = 0.0, scale_aug_prob: float = 0.5, zoom_mode: str = 'canonical') -> None:
        if zoom_mode not in ('canonical', 'camera'):
            raise ValueError("zoom_mode must be 'canonical' (scene-scale relabel) or 'camera' (intrinsics change)")
        self.splits = splits
        self.crop = crop
        self.augment = augment
        self.scale_aug = float(scale_aug)
        self.scale_aug_prob = float(scale_aug_prob)
        self.zoom_mode = zoom_mode
        self.focals = [s.focal() for s in splits]
        self.intrinsics = [s.intrinsics() for s in splits]
        self.offsets = np.cumsum([0] + [len(s.indices) for s in splits])
        self._arrays = [None] * len(splits)
        # Positions (into split.indices) grouped by domain, for domain-balanced sampling.
        self.groups = []
        for s in splits:
            doms = np.array([s.domain_of(int(r)) for r in s.indices]) if len(s.indices) else np.array([])
            self.groups.append([np.flatnonzero(doms == d) for d in sorted(set(doms.tolist()))])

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
        K = self.intrinsics[s]                      # bottom/right padding above leaves K unchanged
        zoom = None
        if self.augment and self.scale_aug > 0 and rng.random() < self.scale_aug_prob:
            lo, hi = max(1.0 - self.scale_aug, ch / H, cw / W), 1.0 + self.scale_aug
            if hi > lo:
                zoom = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        if zoom is None:
            y = int(rng.integers(0, H - ch + 1)) if self.augment else (H - ch) // 2
            x = int(rng.integers(0, W - cw + 1)) if self.augment else (W - cw) // 2
            rgb, depth = rgb[y:y + ch, x:x + cw], depth[y:y + ch, x:x + cw]
            K = cam.crop(K, x, y) if K else None
        else:
            rgb, depth, K = self._zoom(rgb, depth, zoom, rng, K)
        if self.augment and rng.random() < 0.5:
            rgb, depth = rgb[:, ::-1], depth[:, ::-1]
            K = cam.flip(K, cw) if K else None
        rgb = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
        depth = torch.from_numpy(np.ascontiguousarray(depth))[None]
        split = self.splits[s]
        lo, hi = split.depth_range(row)
        return {'rgb': rgb, 'depth': depth, 'mask': depth > 0, 'dataset': s,
                'outdoor': torch.tensor(split.domain_of(row) == 'outdoor'),
                'dmin': torch.tensor(lo, dtype=torch.float32), 'dmax': torch.tensor(hi, dtype=torch.float32),
                'focal': torch.tensor(self.focals[s], dtype=torch.float32),
                'camera': torch.tensor(K if K else (0.0, 0.0, 0.0, 0.0), dtype=torch.float32),
                'camera_ok': torch.tensor(K is not None)}

    def _zoom(self, rgb: np.ndarray, depth: np.ndarray, s: float, rng, K):
        """Resize a (crop/s) window to the crop. 'camera': K scales, depth unchanged (a real zoom).
        'canonical': depth / s with the focal length kept (scene-scale relabel; see the module docstring)."""
        import cv2
        H, W = depth.shape
        ch, cw = self.crop
        sh, sw = min(H, max(1, round(ch / s))), min(W, max(1, round(cw / s)))
        y, x = int(rng.integers(0, H - sh + 1)), int(rng.integers(0, W - sw + 1))
        rgb, depth = np.ascontiguousarray(rgb[y:y + sh, x:x + sw]), np.ascontiguousarray(depth[y:y + sh, x:x + sw])
        eff = math.sqrt((ch / sh) * (cw / sw))   # exact magnification after rounding
        rgb = cv2.resize(rgb, (cw, ch), interpolation=cv2.INTER_AREA if eff < 1 else cv2.INTER_LINEAR)
        depth = cv2.resize(depth, (cw, ch), interpolation=cv2.INTER_NEAREST)   # never blends valid with invalid
        Kz = cam.zoom(K, (x, y, sw, sh), (ch, cw)) if K else None
        if self.zoom_mode == 'camera':
            return rgb, depth.astype(np.float32), Kz
        if Kz:
            Kz = (K[0], K[1], Kz[2], Kz[3])   # canonical relabel keeps the original focal length
        return rgb, (depth / eff).astype(np.float32), Kz


class WeightedDistributedSampler(Sampler[int]):
    """Deterministic, resumable weighted sampling across datasets, sharded by rank.

    Each "virtual epoch" draws ``epoch_size`` items; dataset d is picked with
    probability ``weights[d]`` and a row uniformly within it. With
    ``domain_balance`` (and a dataset exposing ``groups``), a dataset's domains
    are first picked with equal probability, then a row within the domain.
    State is (epoch, offset) so a resumed run continues the exact same stream.

    The global stream of an epoch depends only on (seed, epoch, ``epoch_size``);
    rank r takes items r, r + world, ... and ``offset`` counts items this rank
    has consumed. Passing the saved ``stream_size`` keeps the global stream
    identical when the number of GPUs changes (``schedule.convert_offset``
    maps the per-rank offset); the stream is padded by wrapping when it does
    not divide evenly, so every rank gets the same number of items.
    """

    def __init__(self, dataset: TrainDataset, weights: list[float], epoch_size: int, rank: int, world: int, seed: int,
                 domain_balance: bool = False, stream_size: int | None = None) -> None:
        self.ds, self.rank, self.world, self.seed = dataset, rank, world, seed
        w = np.asarray(weights, dtype=np.float64)
        self.p = w / w.sum()
        self.epoch_size = int(stream_size) if stream_size else int(math.ceil(epoch_size / world) * world)
        self.per_rank = int(math.ceil(self.epoch_size / world))
        self.epoch, self.offset = 0, 0
        groups = getattr(dataset, 'groups', None) if domain_balance else None
        self.groups = [[g for g in gs if len(g)] for gs in groups] if groups else None

    def draw_fractions(self) -> list[dict[str, float]]:
        """Expected share of draws per dataset and domain (for the startup data report)."""
        out = []
        for d, p in enumerate(self.p):
            groups = self.groups[d] if self.groups else None
            if not groups or len(groups) <= 1:
                out.append({'all': float(p)})
            else:
                out.append({f'group{k}': float(p) / len(groups) for k in range(len(groups))})
        return out

    def __len__(self) -> int:
        return max(0, self.per_rank - self.offset)

    def set_state(self, epoch: int, offset: int) -> None:
        self.epoch, self.offset = epoch, offset

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        which = rng.choice(len(self.p), size=self.epoch_size, p=self.p)
        sizes = np.diff(self.ds.offsets)
        u = rng.random(self.epoch_size)
        rows = (u * sizes[which]).astype(np.int64)
        if self.groups is not None:
            g = rng.random(self.epoch_size)
            for d, groups in enumerate(self.groups):
                if len(groups) <= 1:
                    continue
                sel = np.flatnonzero(which == d)
                k = np.minimum((g[sel] * len(groups)).astype(np.int64), len(groups) - 1)
                for j, grp in enumerate(groups):
                    m = sel[k == j]
                    rows[m] = grp[np.minimum((u[m] * len(grp)).astype(np.int64), len(grp) - 1)]
        items = self.ds.offsets[which] + rows
        pad = self.per_rank * self.world - len(items)
        if pad > 0:
            items = np.concatenate([items, items[:pad]])
        mine = items[self.rank::self.world]
        return iter(mine[self.offset:].tolist())


class ValDataset(Dataset):
    """Whole cached images (the caller resizes to the training pixel scale with ``model.prepare_input``)."""

    def __init__(self, split: Split, short_side: int = 384) -> None:
        self.split = split
        self.short_side = short_side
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
        K = self.split.intrinsics()
        return {'rgb': rgb, 'depth': depth, 'mask': depth > 0, 'focal': self.split.focal(), 'camera': K,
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
