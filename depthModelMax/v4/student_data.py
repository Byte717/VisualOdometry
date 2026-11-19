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


class StudentTrainDataset(v2ds.TrainDataset):
    """V2 ``TrainDataset`` indexing/sampling interface (offsets, groups, locate) with a V4 ``__getitem__``."""

    def __init__(self, splits: List[Any], crop: Tuple[int, int], teacher: Optional[TeacherReader], flip: bool = True) -> None:
        super().__init__(splits, crop, augment=True, scale_aug=0.0, scale_aug_prob=0.0, zoom_mode='camera')
        self.teacher = teacher
        self.flip = flip

    def __getitem__(self, i: int) -> Dict[str, Any]:
        s, row = self.locate(i)
        if self._arrays[s] is None:
            self._arrays[s] = self.splits[s].open()
        rgb_arr, depth_arr = self._arrays[s]
        rng = np.random.default_rng((i * 1_000_003 + torch.initial_seed()) % 2**63)
        rgb, depth = np.asarray(rgb_arr[row]), np.asarray(depth_arr[row], dtype=np.float32)
        split = self.splits[s]
        t_depth = t_norm = None
        if self.teacher is not None:
            got = self.teacher.get(split.name, row)
            if got is not None:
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
                'dataset': s}


def build(root: Path, spec: DataSpec, teacher: Optional[TeacherReader], crop: Tuple[int, int]) -> Tuple[StudentTrainDataset, List[Any], List[Any], Dict[str, Any]]:
    """(train dataset, train splits, dev splits, info). When a teacher cache exists, training uses exactly its rows
    (so every candidate sees the same images); otherwise all training rows."""
    from dataclasses import replace
    train, val, _, info = v3data.build(Path(root), spec.datasets, spec.split_seed, spec.max_val, spec.nyu_guard, 0)
    for s in train + val:
        if s.meta.get('official_eval'):
            raise DataIntegrityError(f'{s.path} is an official evaluation split')
    if teacher is not None:
        restricted = []
        for s in train:
            rows = set(teacher.rows(s.name).tolist()) & set(int(r) for r in s.indices)
            if rows:
                restricted.append(replace(s, indices=np.array(sorted(rows))))
        if not restricted:
            raise DataIntegrityError('the teacher cache covers none of the training rows (split-name mismatch?): refusing to train on different images than the other candidates')
        train = restricted
    return StudentTrainDataset(train, tuple(crop), teacher, spec.flip), train, val, info


def make_loader(ds: StudentTrainDataset, sampler: Any, batch: int, workers: int):
    return v3data.make_loader(ds, sampler, batch, workers, 2, torch.cuda.is_available())
