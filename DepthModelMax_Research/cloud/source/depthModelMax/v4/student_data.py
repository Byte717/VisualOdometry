"""Training data for the student: the V2/V3 caches (same images, scene-disjoint dev holdouts, NYU guard band) plus the
cached teacher outputs, with crop / horizontal-flip augmentation applied identically to RGB, GT depth, teacher depth,
teacher normals and the intrinsics (exact pinhole updates). Lambda only (imports the V2 dataset module, which needs cv2).

Depth is never resampled here: crops and flips leave depth values untouched; there is no zoom augmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from ..v2 import camera as cam
from ..v2.data import dataset as v2ds
from ..v3 import data as v3data
from .common import DataIntegrityError
from .config import DataSpec
from .teacher import TeacherReader
from .integrity import augmentation_seed, seeded_draws


class StudentTrainDataset(v2ds.TrainDataset):
    """V2 ``TrainDataset`` indexing/sampling interface (offsets, groups, locate) with a V4 ``__getitem__``."""

    def __init__(self, splits: List[Any], crop: Tuple[int, int], teacher: Optional[TeacherReader], flip: bool = True) -> None:
        super().__init__(splits, crop, augment=True, scale_aug=0.0, scale_aug_prob=0.0, zoom_mode='camera')
        self.teacher = teacher
        self.flip = flip
        self.calibration_quality = [cam.quality_for(s.meta) for s in splits]
        # Nominal Hypersim calibration is not an observed per-image camera.
        self.intrinsics = [k if q in ('calibrated', 'exact') else None for k, q in zip(self.intrinsics, self.calibration_quality)]

    def __getitem__(self, i: int) -> Dict[str, Any]:
        if isinstance(i, tuple):
            i, seed, epoch, draw = i
        else:
            seed, epoch, draw = 0, 0, int(i)
        s, row = self.locate(i)
        if self._arrays[s] is None:
            self._arrays[s] = self.splits[s].open()
        rgb_arr, depth_arr = self._arrays[s]
        # Stable draw IDs make augmentation independent of worker scheduling and prefetch across resume.
        rng = np.random.default_rng(augmentation_seed(seed, epoch, draw, i))
        rgb, depth = np.asarray(rgb_arr[row]), np.asarray(depth_arr[row], dtype=np.float32)
        split = self.splits[s]
        t_depth = t_norm = None
        if self.teacher is not None:
            got = self.teacher.get(split.name, row, rgb=rgb)
            if got is None:
                raise DataIntegrityError(f'{split.name} row {row}: declared teacher target is missing')
            t_depth, t_norm = got
        if t_depth is None:
            t_depth = np.zeros_like(depth)
        if t_norm is None:
            t_norm = np.zeros(depth.shape + (3,), np.float32)
        H, W = depth.shape
        ch, cw = self.crop
        if H < ch or W < cw:
            ph, pw = max(0, ch - H), max(0, cw - W)
            rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)))
            depth, t_depth = np.pad(depth, ((0, ph), (0, pw))), np.pad(t_depth, ((0, ph), (0, pw)))
            t_norm = np.pad(t_norm, ((0, ph), (0, pw), (0, 0)))
            H, W = depth.shape
        K = self.intrinsics[s]
        y, x = int(rng.integers(0, H - ch + 1)), int(rng.integers(0, W - cw + 1))
        sl = (slice(y, y + ch), slice(x, x + cw))
        rgb, depth, t_depth, t_norm = rgb[sl], depth[sl], t_depth[sl], t_norm[sl]
        if self.teacher is not None and not (t_depth > 0).any():
            raise DataIntegrityError(f'{split.name} row {row}: teacher target has no valid depth in the sampled crop')
        K = cam.crop(K, x, y) if K else None
        if self.flip and rng.random() < 0.5:
            rgb, depth, t_depth, t_norm = rgb[:, ::-1], depth[:, ::-1], t_depth[:, ::-1], t_norm[:, ::-1].copy()
            t_norm[..., 0] *= -1                                  # mirror: the x component of a normal changes sign
            K = cam.flip(K, cw) if K else None
        lo, hi = split.depth_range(row)
        depth = np.ascontiguousarray(depth)
        gt_mask = (depth >= lo) & (depth <= hi)
        return {'rgb': torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1),
                'gt': torch.from_numpy(np.where(gt_mask, depth, 0.0).astype(np.float32)), 'gt_mask': torch.from_numpy(gt_mask),
                'teacher': torch.from_numpy(np.ascontiguousarray(t_depth).astype(np.float32)),
                'teacher_normal': torch.from_numpy(np.ascontiguousarray(t_norm).astype(np.float32)).permute(2, 0, 1),
                'K': torch.tensor(K if K else (1.0, 1.0, 0.0, 0.0), dtype=torch.float32), 'k_ok': torch.tensor(K is not None),
                'dataset': s, 'calibration_quality': self.calibration_quality[s]}


def build(root: Path, spec: DataSpec, teacher: Optional[TeacherReader], crop: Tuple[int, int]) -> Tuple[StudentTrainDataset, List[Any], List[Any], Dict[str, Any]]:
    """All ablations use the same declared deterministic training subset, with or without a teacher."""
    from dataclasses import replace
    from . import teacher as T
    train, val, _, info = v3data.build(Path(root), spec.datasets, spec.split_seed, spec.max_val, spec.nyu_guard, 0)
    for s in train + val:
        if s.meta.get('official_eval'):
            raise DataIntegrityError(f'{s.path} is an official evaluation split')
    subset = T.training_subsets(train, val, spec)
    if teacher is not None:
        from .cache_integrity import require_exact_coverage
        try:
            require_exact_coverage(subset, {s.name: teacher.rows(s.name).tolist() for s in train})
        except ValueError as error:
            raise DataIntegrityError(str(error)) from error
    train = [replace(s, indices=np.asarray(subset[s.name])) for s in train]
    return StudentTrainDataset(train, tuple(crop), teacher, spec.flip), train, val, info


class SeededDrawSampler:
    def __init__(self, sampler: Any, seed: int, epoch: int, offset: int) -> None:
        self.sampler, self.seed, self.epoch, self.offset = sampler, seed, epoch, offset

    def __iter__(self):
        return iter(seeded_draws(self.sampler, self.seed, self.epoch, self.offset))

    def __len__(self):
        return len(self.sampler)


def make_loader(ds: StudentTrainDataset, sampler: Any, batch: int, workers: int, seed: int = 0, epoch: int = 0):
    # A dedicated loader RNG prevents iterator creation on resume from consuming the model RNG.
    generator = torch.Generator().manual_seed(seed + epoch)
    return torch.utils.data.DataLoader(ds, batch_size=batch, sampler=sampler, num_workers=workers,
                                       pin_memory=torch.cuda.is_available(), drop_last=True,
                                       persistent_workers=workers > 0, prefetch_factor=2 if workers else None,
                                       worker_init_fn=v3data._worker_init if workers else None, generator=generator)
