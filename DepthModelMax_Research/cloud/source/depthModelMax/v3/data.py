"""V3 data: the V2 caches, splits, sampler and augmentation (reused read-only), plus three V3 additions.

Reused from ``depthModelMax.v2.data.dataset`` (behaviour compatible, not modified):
* ``build_splits``: training splits and scene-disjoint validation splits; official benchmark splits
  (``official_eval``: NYU test, DIODE val, Hypersim test) are refused for training and selection;
* ``TrainDataset``: random crop / flip / zoom with EXACT intrinsics for every item (``camera`` = (fx, fy, cx, cy)
  in pixels of the returned crop); zoom_mode 'camera' (K scales, depth unchanged) or 'canonical' (depth / s);
* ``WeightedDistributedSampler``: deterministic, resumable weighted stream (epoch, offset), domain balanced;
* ``ValDataset`` and ``gpu_color_augment``.

V3 additions:
1. NYU guard band. The NYU cache has no scene names; V2 groups the 795 labelled frames into 25-frame recording
   blocks and holds out whole blocks. Frames just outside a held-out block are usually the same room, so they
   leak into training. V3 keeps the SAME validation images (comparable with V2) and drops NYU training frames
   within ``nyu_guard`` recording indices of any held-out frame (count reported at startup and in the audit).
2. Training probe: a fixed subset of training images per dataset, evaluated without augmentation at every
   validation, gives the train/validation gap (overfitting vs. data diversity diagnosis).
3. ``audit``: units, ranges, intrinsics, resolution, domain balance, official-split isolation and scene
   overlap of every cache, written to the preflight report.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..v2 import camera as cam
from ..v2.data import dataset as v2ds
from ..v2.data.common import read_meta, split_dir, validate_split

DATASET_API_REQUIRED = 4
if getattr(v2ds, 'DATASET_API', 0) < DATASET_API_REQUIRED:
    raise ImportError('depthModelMax/v2/data/dataset.py is older than V3 expects (DATASET_API >= 4)')

TrainDataset = v2ds.TrainDataset
ValDataset = v2ds.ValDataset
WeightedDistributedSampler = v2ds.WeightedDistributedSampler
gpu_color_augment = v2ds.gpu_color_augment
NYU_INDEX = re.compile(r'(\d+)(?=\.[A-Za-z]+$)')


def parse_weights(spec: str) -> dict[str, float]:
    out = {}
    for kv in spec.split(','):
        name, _, w = kv.partition(':')
        out[name.strip()] = float(w) if w else 1.0
    return out


def _nyu_indices(split: v2ds.Split) -> np.ndarray | None:
    """Original recording index of every row of the NYU split (from the manifest's source file name)."""
    try:
        rows = [json.loads(x) for x in (split.path / 'manifest.jsonl').read_text().splitlines()]
    except OSError:
        return None
    idx = []
    for r in rows:
        m = NYU_INDEX.search(str(r.get('source', '')))
        if not m:
            return None
        idx.append(int(m.group(1)))
    return np.asarray(idx)


def nyu_guard_band(train: v2ds.Split, val: v2ds.Split, guard: int) -> tuple[v2ds.Split, dict]:
    """Drop training rows whose recording index is within ``guard`` of a held-out validation row (same cache)."""
    info = {'guard': guard, 'removed': 0}
    if guard <= 0 or train.path != val.path:
        info['note'] = 'not applied (guard 0 or validation from a separate split)'
        return train, info
    idx = _nyu_indices(train)
    if idx is None:
        info['note'] = 'not applied (manifest has no nyu_NNNN source names)'
        return train, info
    held = idx[val.indices]
    keep = np.array([np.min(np.abs(held - idx[r])) > guard if len(held) else True for r in train.indices], dtype=bool)
    info['removed'] = int((~keep).sum())
    info['kept'] = int(keep.sum())
    return replace(train, indices=train.indices[keep]), info


def build(data_root: Path, datasets: str, seed: int, max_val: int, nyu_guard: int = 0, probe: int = 0):
    """(train splits, val splits, probe splits, info). ``probe`` > 0 adds ``<name>_train`` probe splits."""
    weights = parse_weights(datasets)
    train, val, info = v2ds.build_splits(Path(data_root), list(weights), seed=seed, max_val=max_val)
    for s in train + val:
        if s.meta.get('official_eval'):
            raise RuntimeError(f'{s.path} is an official evaluation split and must not be used here')
    if nyu_guard:
        for i, s in enumerate(train):
            if s.name != 'nyu':
                continue
            vs = [v for v in val if v.name == 'nyu']
            if vs:
                train[i], g = nyu_guard_band(s, vs[0], nyu_guard)
                info.setdefault('nyu', {})
                if isinstance(info['nyu'], dict):
                    info['nyu']['guard_band'] = g
    probes = []
    if probe:
        for s in train:
            rows = s.indices[np.linspace(0, len(s.indices) - 1, min(probe, len(s.indices))).astype(int)] if len(s.indices) else s.indices
            probes.append(replace(s, name=f'{s.name}_train', indices=rows))
    return train, val, probes, {'weights': weights, 'splits': info}


def make_train_dataset(train_splits, crop, zoom_mode: str, scale_aug: float, scale_aug_prob: float) -> TrainDataset:
    return TrainDataset(train_splits, tuple(crop), augment=True, scale_aug=scale_aug, scale_aug_prob=scale_aug_prob,
                        zoom_mode=zoom_mode)


def _worker_init(_worker_id: int) -> None:
    import torch
    torch.set_num_threads(1)
    try:
        import cv2
        cv2.setNumThreads(0)
    except Exception:  # noqa: BLE001
        pass


def make_loader(ds, sampler, batch: int, workers: int, prefetch: int, pin: bool):
    from torch.utils.data import DataLoader
    return DataLoader(ds, batch_size=batch, sampler=sampler, num_workers=workers, pin_memory=pin, drop_last=True,
                      persistent_workers=workers > 0, prefetch_factor=prefetch if workers else None,
                      worker_init_fn=_worker_init if workers else None)


# ----------------------------------------------------------------------------
# Audit (numpy memmap headers and small samples only)
# ----------------------------------------------------------------------------

KNOWN = [('nyu', 'train'), ('nyu', 'test'), ('diode', 'train'), ('diode', 'val_indoor'), ('diode', 'val_outdoor'),
         ('hypersim', 'train'), ('hypersim', 'val'), ('hypersim', 'test'), ('vkitti2', 'train'), ('vkitti2', 'val')]


def audit(data_root: Path, seed: int = 17, max_val: int = 300, datasets: str = 'nyu:1,diode:1.5,hypersim:1,vkitti2:0.5',
          nyu_guard: int = 5, sample: int = 8) -> dict:
    root = Path(data_root)
    rep: dict = {'root': str(root), 'caches': {}, 'issues': [], 'notes': []}
    scenes: dict[tuple, set] = {}
    for ds, sp in KNOWN:
        path = split_dir(root, ds, sp)
        ok, why = validate_split(path, quick=True)
        if not ok:
            rep['caches'][f'{ds}/{sp}'] = {'ready': False, 'why': why}
            continue
        meta = read_meta(path)
        rows = [json.loads(x) for x in (path / 'manifest.jsonl').read_text().splitlines()]
        sc = {str(r.get('scene', r.get('index'))) for r in rows}
        scenes[(ds, sp)] = sc
        K = cam.intrinsics_for(meta)
        entry = {'ready': True, 'count': meta['count'], 'hw': [meta['height'], meta['width']], 'domain': meta['domain'],
                 'depth_units': meta.get('depth_units'), 'range_m': [meta['min_depth'], meta['max_depth']],
                 'official_eval': bool(meta.get('official_eval')), 'scenes': len(sc),
                 'intrinsics_at_cache': [round(v, 2) for v in K] if K else None, 'intrinsics_quality': cam.quality_for(meta),
                 'mean_valid_fraction': meta.get('mean_valid_fraction')}
        try:
            depth = np.load(path / 'depth.npy', mmap_mode='r')
            idx = np.unique(np.linspace(0, meta['count'] - 1, min(sample, meta['count'])).astype(int))
            d = np.asarray(depth[idx], dtype=np.float32)
            v = d[d > 0]
            if v.size:
                entry['sampled_depth_m'] = {'p1': float(np.percentile(v, 1)), 'median': float(np.median(v)),
                                            'p99': float(np.percentile(v, 99)), 'max': float(v.max())}
                if v.max() > 1000 or np.median(v) > 500:
                    rep['issues'].append(f'{ds}/{sp}: sampled depths look like millimetres/centimetres, not metres')
        except (OSError, ValueError) as error:
            entry['sample_error'] = str(error)
        if ds == 'diode' or meta.get('domain') == 'mixed':
            doms = {}
            for r in rows:
                s = str(r.get('scene', ''))
                d = 'outdoor' if s.startswith('outdoor') else ('indoor' if s.startswith('indoor') else meta.get('domain'))
                doms[d] = doms.get(d, 0) + 1
            entry['domains'] = doms
        rep['caches'][f'{ds}/{sp}'] = entry
    for ds in ('nyu', 'diode', 'hypersim', 'vkitti2'):
        tr = scenes.get((ds, 'train'))
        for sp in ('test', 'val', 'val_indoor', 'val_outdoor'):
            other = scenes.get((ds, sp))
            if tr is not None and other is not None:
                shared = sorted(tr & other)
                if shared and ds != 'nyu':
                    rep['issues'].append(f'{ds}: {len(shared)} scene names appear in both train and {sp} '
                                         f'(e.g. {shared[:3]}); check for leakage')
    nyu = rep['caches'].get('nyu/train', {})
    if nyu.get('ready'):
        rep['notes'].append(f'NYU training cache has {nyu["count"]} labelled frames (the official 795-image labelled '
                            'split). Larger NYU pipelines use 24k-120k raw frames; those are not cached here and are '
                            'not downloaded without permission.')
    try:
        _, val, _, info = build(root, datasets, seed, max_val, nyu_guard, 0)
        rep['training_splits'] = info['splits']
        rep['validation'] = {s.name: len(s.indices) for s in val}
    except Exception as error:  # noqa: BLE001
        rep['issues'].append(f'could not build training splits: {type(error).__name__}: {error}')
    rep['notes'].append('Validation (checkpoint selection) uses only training-side holdouts; official splits are used '
                        'only by the final evaluation after training.')
    return rep
