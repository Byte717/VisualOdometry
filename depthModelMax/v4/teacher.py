"""Teacher-output cache for the TRAINING images (teacher inference once, never per epoch).

The teacher (default MoGe-3 ViT-L) runs in inference mode with no gradients, on the cached training images only
(``assert_training_rows`` refuses official-evaluation caches and development-validation rows: teacher predictions of
held-out images must never train or select a model). Per (dataset split) and shard, on disk:

    <cache>/<teacher_id>/<name>/shard<k>of<n>/
        depth.npy    float16 (M, H, W)  teacher metric depth in meters, 0 = invalid (teacher mask applied)
        normal.npy   int8    (M, H, W, 3) teacher normals * 127 (OpenCV camera coordinates), 0 where invalid  [optional]
        rows.npy     int32   (M,) cache-row of each entry
        meta.jsonl   one JSON per entry: row, scene, source, camera ('known:fov_x' | 'estimated'), fov_x_deg, intrinsics
                     estimated by the teacher, input size, preprocessing identifier
        done.npy     bool (M,)  completion flags (resume skips finished entries)
        INFO.json    teacher id + checkpoint SHA-256 + config digest + protocol + created
        COMPLETE     written last

Only outputs the teacher actually supports are stored (depth, mask, normal, intrinsics). Nothing is invented.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .common import DataIntegrityError, json_hash, now, read_json, write_json

PREPROC = 'cache-native image (rgb uint8 -> float [0,1]); known fov_x only for calibrated/exact intrinsics'
KNOWN_QUALITY = ('calibrated', 'exact')


def allocate(counts: Dict[str, int], weights: Dict[str, float], total: int) -> Dict[str, int]:
    """Split ``total`` cache entries across splits proportionally to the sampling weights, never above availability;
    leftover capacity is redistributed (water filling). Deterministic."""
    alloc = {k: 0 for k in counts}
    left = min(total, sum(counts.values()))
    active = {k for k, c in counts.items() if c > 0 and weights.get(k, 0) > 0}
    while left > 0 and active:
        wsum = sum(weights[k] for k in active)
        capped = False
        for k in sorted(active):
            want = int(left * weights[k] / wsum)
            room = counts[k] - alloc[k]
            if want >= room:
                alloc[k] += room
                capped = True
        if capped:
            left = min(total, sum(counts.values())) - sum(alloc.values())
            active = {k for k in active if alloc[k] < counts[k]}
            continue
        for k in sorted(active):
            alloc[k] += int(left * weights[k] / wsum)
        rest = min(total, sum(counts.values())) - sum(alloc.values())
        for k in sorted(active, key=lambda k: -weights[k]):          # distribute the rounding remainder
            if rest <= 0:
                break
            if alloc[k] < counts[k]:
                alloc[k] += 1
                rest -= 1
        break
    return alloc


def select_rows(indices: np.ndarray, n: int) -> np.ndarray:
    """``n`` rows spread evenly over the (sorted) training rows: deterministic, scene-diverse."""
    indices = np.sort(np.asarray(indices))
    if n >= len(indices):
        return indices
    return indices[np.linspace(0, len(indices) - 1, n).round().astype(int)]


def assert_training_rows(split: Any, rows: Sequence[int], dev_rows: Optional[Sequence[int]] = None) -> None:
    """Teacher caching is for training rows only."""
    if split.meta.get('official_eval'):
        raise DataIntegrityError(f'{split.path} is an official evaluation split: no teacher cache for held-out images')
    if dev_rows is not None and len(set(map(int, rows)) & set(map(int, dev_rows))):
        raise DataIntegrityError(f'{split.name}: teacher-cache rows overlap development-validation rows')


class ShardWriter:
    """Writes one shard. Resumable: entries flagged in ``done.npy`` are skipped."""

    def __init__(self, directory: Path, rows: np.ndarray, hw: Tuple[int, int], normals: bool, info: Dict[str, Any]) -> None:
        self.dir = Path(directory)
        self.rows = np.asarray(rows, dtype=np.int32)
        M, (h, w) = len(rows), hw
        self.dir.mkdir(parents=True, exist_ok=True)
        fresh = not (self.dir / 'rows.npy').exists()
        if not fresh and not np.array_equal(np.load(self.dir / 'rows.npy'), self.rows):
            raise DataIntegrityError(f'{self.dir}: existing shard has different rows (selection changed); move it aside')
        mode = 'w+' if fresh else 'r+'
        self.depth = np.lib.format.open_memmap(self.dir / 'depth.npy', mode, np.float16, (M, h, w))
        self.normal = np.lib.format.open_memmap(self.dir / 'normal.npy', mode, np.int8, (M, h, w, 3)) if normals else None
        self.done = np.lib.format.open_memmap(self.dir / 'done.npy', mode, np.bool_, (M,))
        if fresh:
            np.save(self.dir / 'rows.npy', self.rows)
            self.done[:] = False
            write_json(self.dir / 'INFO.json', {**info, 'created': now(), 'entries': int(M), 'hw': [h, w], 'normals': bool(normals)})
        self.meta_path = self.dir / 'meta.jsonl'
        self.meta: Dict[int, Dict[str, Any]] = {}
        if self.meta_path.exists():
            for line in self.meta_path.read_text().splitlines():
                try:
                    r = json.loads(line)
                    self.meta[int(r['pos'])] = r
                except (ValueError, KeyError):
                    continue

    def pending(self) -> List[int]:
        return [i for i in range(len(self.rows)) if not self.done[i]]

    def put(self, pos: int, depth: np.ndarray, normal: Optional[np.ndarray], meta: Dict[str, Any]) -> None:
        self.depth[pos] = depth.astype(np.float16)
        if self.normal is not None:
            self.normal[pos] = (np.clip(normal, -1, 1) * 127).round().astype(np.int8) if normal is not None else 0
        with open(self.meta_path, 'a') as f:
            f.write(json.dumps({'pos': pos, 'row': int(self.rows[pos]), **meta}) + '\n')
        self.done[pos] = True

    def flush(self) -> None:
        for a in (self.depth, self.normal, self.done):
            if a is not None:
                a.flush()

    def finish(self) -> None:
        self.flush()
        if not bool(self.done.all()):
            raise RuntimeError(f'{self.dir}: {int((~self.done).sum())} entries missing')
        (self.dir / 'COMPLETE').write_text(str(time.time()))


class TeacherReader:
    """Read-only access by (split name, cache row)."""

    def __init__(self, root: Path, teacher_id: str, split_names: Sequence[str]) -> None:
        self.root, self.teacher_id = Path(root) / teacher_id, teacher_id
        self.index: Dict[str, Dict[int, Tuple[int, int]]] = {}
        self.shards: List[Tuple[Any, Any]] = []
        self.infos: List[Dict[str, Any]] = []
        for name in split_names:
            self.index[name] = {}
            for shard in sorted((self.root / name).glob('shard*of*')) if (self.root / name).is_dir() else []:
                if not (shard / 'COMPLETE').is_file():
                    continue
                rows = np.load(shard / 'rows.npy')
                depth = np.load(shard / 'depth.npy', mmap_mode='r')
                normal = np.load(shard / 'normal.npy', mmap_mode='r') if (shard / 'normal.npy').exists() else None
                k = len(self.shards)
                self.shards.append((depth, normal))
                self.infos.append(read_json(shard / 'INFO.json', {}))
                for pos, r in enumerate(rows):
                    self.index[name][int(r)] = (k, pos)

    def rows(self, name: str) -> np.ndarray:
        return np.array(sorted(self.index.get(name, {})), dtype=np.int64)

    def get(self, name: str, row: int) -> Optional[Tuple[np.ndarray, Optional[np.ndarray]]]:
        hit = self.index.get(name, {}).get(int(row))
        if hit is None:
            return None
        k, pos = hit
        depth, normal = self.shards[k]
        return np.asarray(depth[pos], dtype=np.float32), (np.asarray(normal[pos], dtype=np.float32) / 127.0 if normal is not None else None)

    def identity(self) -> Dict[str, Any]:
        return {'teacher': self.teacher_id, 'entries': {k: len(v) for k, v in self.index.items()},
                'checkpoint_sha256': sorted({i.get('checkpoint_sha256') for i in self.infos if i}), 'digest': json_hash(
                    {k: sorted(v) for k, v in self.index.items()})}


def build_shard(estimator: Any, split: Any, rows: np.ndarray, out_dir: Path, info: Dict[str, Any], device: Any,
                store_normals: bool = True, log_every: int = 200, stopper: Any = None, dev_rows: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Run the teacher over ``rows`` of ``split`` (a V2 ``Split``) and write one shard. Returns a summary."""
    import torch
    from .estimators import to_rgb01
    from ..v2.camera import intrinsics_for, quality_for
    assert_training_rows(split, rows, dev_rows)
    rgb_arr, _ = split.open()
    h, w = int(split.meta['height']), int(split.meta['width'])
    K = intrinsics_for(split.meta)
    quality = quality_for(split.meta)
    use_known = K is not None and quality in KNOWN_QUALITY
    writer = ShardWriter(out_dir, rows, (h, w), store_normals, {**info, 'preprocessing': PREPROC, 'split': split.name,
                                                               'camera_policy': 'known fov_x' if use_known else 'estimated'})
    todo = writer.pending()
    t0 = time.time()
    for n, pos in enumerate(todo):
        if stopper is not None and stopper():
            writer.flush()
            return {'status': 'interrupted', 'done': int(writer.done.sum()), 'total': len(rows)}
        row = int(rows[pos])
        with torch.no_grad():
            img = to_rgb01(np.asarray(rgb_arr[row]), device)
            pred = estimator.predict(img, K if use_known else None)
        normal = pred.meta.get('normal')
        writer.put(pos, pred.depth.cpu().numpy(), normal.cpu().numpy() if (store_normals and normal is not None) else None,
                   {'scene': str(split.scenes[row]), 'camera': pred.meta['camera'], 'fov_x_deg': pred.meta.get('fov_x_deg'),
                    'intrinsics_estimated': pred.meta['intrinsics_estimated_normalized'].tolist(),
                    'hw': [h, w], 'valid_fraction': float(pred.valid.float().mean())})
        if (n + 1) % log_every == 0:
            writer.flush()
            print(f'[teacher] {split.name}: {n + 1}/{len(todo)} ({(time.time() - t0) / (n + 1):.2f}s/img)', flush=True)
    writer.finish()
    return {'status': 'ok', 'entries': len(rows), 'seconds': round(time.time() - t0, 1), 'camera_policy': 'known' if use_known else 'estimated'}
