"""Writer for MoGe's converted training-data format, fed by the research_reset `DepthSample` interface.

Layout (what `moge.train.dataloader.TrainDataLoaderPipeline._load_instance` reads):
    <dataset_root>/.index.txt                 one instance directory per line (relative path)
    <dataset_root>/<instance>/image.jpg       RGB
    <dataset_root>/<instance>/depth.png       16-bit log-encoded PLANAR depth (moge.utils.io.write_depth):
                                              0 = unknown (NaN), 65535 = infinite (sky), else depth
    <dataset_root>/<instance>/meta.json       {"intrinsics": 3x3 NORMALISED pinhole matrix, ...provenance...}
Normalised intrinsics (utils3d convention, pixel centres at (i + 0.5) / W):
    fx_n = fx / W, fy_n = fy / H, cx_n = (cx + 0.5) / W, cy_n = (cy + 0.5) / H, with K in pixels and 0-based centres.
Depth units: stored as given; the dataset's `depth_unit` in the training config converts to metres and marks the
dataset as metric (upstream semantics).  We always store metres, so metric datasets use depth_unit = 1 and
relative-scale datasets (SfM/MVS) omit depth_unit.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from research_reset.data import interface as DI
from research_reset.training import compat


def normalized_intrinsics(K: np.ndarray, h: int, w: int) -> np.ndarray:
    return np.array([[K[0, 0] / w, 0, (K[0, 2] + 0.5) / w], [0, K[1, 1] / h, (K[1, 2] + 0.5) / h], [0, 0, 1]], dtype=np.float32)


def write_instance(root: Path, rel: str, s: DI.DepthSample, sky: Optional[np.ndarray] = None) -> Path:
    compat.install()
    from moge.utils.io import write_depth, write_image
    problems = DI.validate(s)
    if problems:
        raise ValueError(f'{s.sample_id}: {problems}')
    if s.K is None:
        raise ValueError('MoGe training needs intrinsics for every sample')
    s = DI.to_planar(s)
    d = Path(root) / rel
    d.mkdir(parents=True, exist_ok=True)
    depth = np.where(s.valid, s.depth, np.nan).astype(np.float32)
    if sky is not None:
        depth = np.where(sky & ~s.valid, np.inf, depth)
    write_image(d / 'image.jpg', s.rgb)
    write_depth(d / 'depth.png', depth)
    h, w = s.hw
    meta = {'intrinsics': normalized_intrinsics(s.K, h, w).tolist(), 'dataset': s.dataset, 'scene': s.scene, 'camera': s.camera,
            'sample_id': s.sample_id, 'gt_source': s.gt_source, 'split': s.split, 'exposure': s.exposure, 'depth_type_stored': 'planar_m'}
    (d / 'meta.json').write_text(json.dumps(meta))
    return d


def write_index(root: Path, rels: Iterable[str], name: str = '.index.txt') -> Path:
    p = Path(root) / name
    p.write_text('\n'.join(rels) + '\n')
    return p


def write_split_indices(root: Path, rels: Iterable[str], scene_of, salt: str, dataset: str, dev_buckets=range(80, 90),
                        excluded_scenes: Iterable[str] = ()) -> dict:
    """Scene-grouped split by hashed bucket (DI.group_bucket): buckets in `dev_buckets` -> `.index.dev.txt`, buckets >= 90
    are held back (`.index.held.txt`), the rest -> `.index.train.txt`.  `excluded_scenes` (e.g. V6-locked ARKit visits or
    AV2 logs) are written to no index at all.  Select a split with the dataset config key `"index"`."""
    excluded = set(excluded_scenes)
    out = {'train': [], 'dev': [], 'held': [], 'excluded': []}
    for r in rels:
        sc = scene_of(r)
        if sc in excluded:
            out['excluded'].append(r); continue
        b = DI.group_bucket(dataset, sc, salt)
        out['dev' if b in dev_buckets else 'held' if b >= 90 else 'train'].append(r)
    for k in ('train', 'dev', 'held'):
        write_index(root, out[k], f'.index.{k}.txt')
    return {k: len(v) for k, v in out.items()}
