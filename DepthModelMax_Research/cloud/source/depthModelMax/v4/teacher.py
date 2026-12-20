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
import hashlib
import importlib.metadata
import importlib.util
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .common import DataIntegrityError, json_hash, now, read_json, write_json, write_text
from . import cache_integrity as CI

PREPROC = 'cache-native image (rgb uint8 -> float [0,1]); known fov_x only for calibrated/exact intrinsics'
KNOWN_QUALITY = ('calibrated', 'exact')


def training_subsets(train: Sequence[Any], val: Sequence[Any], spec: Any) -> Dict[str, np.ndarray]:
    """One declared, deterministic subset for every ablation, independent of teacher availability."""
    from ..v3.data import parse_weights
    weights = parse_weights(spec.datasets)
    by_name = {s.name: s for s in train}
    if set(by_name) != set(weights) or any(len(s.indices) == 0 for s in train):
        raise DataIntegrityError(f'configured training datasets missing or empty: wanted {sorted(weights)}, got {sorted(by_name)}')
    alloc = allocate({s.name: len(s.indices) for s in train}, weights, spec.max_cache_images)
    if any(alloc[name] <= 0 for name in weights):
        raise DataIntegrityError(f'training subset omits a configured dataset: {alloc}')
    subsets = {s.name: select_rows(s.indices, alloc[s.name]) for s in train}
    for s in train:
        for v in val:
            try:
                CI.reject_same_cache_overlap(s.path, subsets[s.name], v.path, v.indices)
            except ValueError as error:
                raise DataIntegrityError(f'{s.name}: {error}') from error
    return subsets


def teacher_source_identity(P: Any, teacher_id: str) -> Dict[str, Any]:
    """Identify the actual local upstream source and exact checkpoint used by the teacher."""
    from . import registry
    spec = registry.get(teacher_id)
    if teacher_id != 'moge3_vitl':
        raise DataIntegrityError(f'no verified cache output contract for teacher {teacher_id}')
    ck = registry.verify(teacher_id, P.hf, compute_hash=True)
    if not ck.ok or not ck.sha256:
        raise DataIntegrityError(f'teacher checkpoint is not verified: {ck.reason}')
    found = importlib.util.find_spec('moge')
    if found is None or not found.submodule_search_locations:
        raise DataIntegrityError('installed MoGe source cannot be located for cache identity')
    root = Path(next(iter(found.submodule_search_locations)))
    source = {}
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.suffix in ('.py', '.so', '.pyd') and '__pycache__' not in p.parts:
            source[p.relative_to(root).as_posix()] = CI.sha256_file(p)
    if not source:
        raise DataIntegrityError('installed MoGe source is empty')
    try:
        version = importlib.metadata.version('moge')
    except importlib.metadata.PackageNotFoundError:
        version = 'distribution-metadata-unavailable'
    return {'id': teacher_id, 'checkpoint_sha256': ck.sha256, 'upstream_declared_commit': spec.code_commit,
            'source_sha256': CI.identity_digest(source), 'package_version': version,
            'model_config': {'checkpoint_sha256': ck.sha256, 'resolution_level': 9, 'num_tokens': None,
                             'refine_steps': 3, 'use_fp16': False}}


def expected_shards(P: Any, teacher_id: str, train: Sequence[Any], val: Sequence[Any], spec: Any,
                    shards: int) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Compute identities from actual dataset contents and image bytes, not row numbers alone."""
    from ..v2.camera import intrinsics_for, quality_for
    if shards < 1:
        raise DataIntegrityError('teacher shard count must be positive')
    selected = training_subsets(train, val, spec)
    teacher = teacher_source_identity(P, teacher_id)
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for split in train:
        rgb, _ = split.open()
        data_id = CI.dataset_files_identity(split.path)
        K, quality = intrinsics_for(split.meta), quality_for(split.meta)
        camera = {'quality': quality, 'known': K is not None and quality in KNOWN_QUALITY,
                  'intrinsics': list(K) if K is not None and quality in KNOWN_QUALITY else None}
        rows = selected[split.name]
        if len(rows) < shards:
            raise DataIntegrityError(f'{split.name}: {len(rows)} selected images cannot fill {shards} shards')
        out[split.name] = {}
        for shard in range(shards):
            part = rows[shard::shards]
            images = [hashlib.sha256(np.ascontiguousarray(rgb[int(row)]).tobytes()).hexdigest() for row in part]
            key = f'shard{shard}of{shards}'
            out[split.name][key] = {'schema': CI.SCHEMA, 'teacher': teacher, 'dataset_files': data_id,
                                    'dataset': split.name, 'split_path': str(Path(split.path).resolve()),
                                    'row_selection': [int(x) for x in part], 'image_sha256': images,
                                    'preprocessing': PREPROC, 'camera_policy': camera,
                                    'depth_units': 'planar meters, zero invalid', 'normal_convention': 'upstream MoGe normal, int8 / 127',
                                    'hw': [int(split.meta['height']), int(split.meta['width'])],
                                    'depth_dtype': 'float16', 'normal_dtype': 'int8', 'shard': shard, 'shards': shards}
    return out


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


def verify_shard(directory: Path, identity: Dict[str, Any], require_complete: bool = True) -> None:
    """Verify the identity, every row and file checksum before consuming or publishing a shard."""
    directory = Path(directory)
    try:
        info = read_json(directory / 'INFO.json')
        CI.require_identity((info or {}).get('identity'), identity)
        rows = np.load(directory / 'rows.npy', allow_pickle=False)
        depth = np.load(directory / 'depth.npy', mmap_mode='r', allow_pickle=False)
        normal = np.load(directory / 'normal.npy', mmap_mode='r', allow_pickle=False)
        done = np.load(directory / 'done.npy', mmap_mode='r', allow_pickle=False)
        expected_rows = identity['row_selection']
        h, w = identity['hw']
        count = len(expected_rows)
        if rows.dtype != np.int32 or rows.tolist() != expected_rows or len(set(expected_rows)) != count:
            raise ValueError('rows do not match the declared unique selection')
        if depth.shape != (count, h, w) or depth.dtype != np.float16:
            raise ValueError('depth shape or dtype mismatch')
        if normal.shape != (count, h, w, 3) or normal.dtype != np.int8:
            raise ValueError('normal shape or dtype mismatch')
        if done.shape != (count,) or done.dtype != np.bool_ or not bool(done.all()):
            raise ValueError('incomplete completion flags')
        for i in range(0, count, 16):
            d = np.asarray(depth[i:i + 16])
            if not np.isfinite(d).all() or (d < 0).any() or not (d > 0).any(axis=(1, 2)).all():
                raise ValueError('nonfinite, negative, or entirely invalid teacher depth')
        lines = (directory / 'meta.jsonl').read_text().splitlines()
        metadata = [json.loads(line) for line in lines]
        if len(metadata) != count or len({m['pos'] for m in metadata}) != count:
            raise ValueError('missing or duplicate teacher metadata')
        for entry in metadata:
            pos = entry['pos']
            if not isinstance(pos, int) or pos < 0 or pos >= count or entry['row'] != expected_rows[pos]:
                raise ValueError('teacher metadata row mismatch')
            if entry.get('image_sha256') != identity['image_sha256'][pos]:
                raise ValueError('teacher image identity mismatch')
        if require_complete:
            marker = read_json(directory / 'COMPLETE')
            if not isinstance(marker, dict) or marker.get('identity_sha256') != CI.identity_digest(identity):
                raise ValueError('missing or incompatible COMPLETE marker')
            for name in ('INFO.json', 'rows.npy', 'depth.npy', 'normal.npy', 'done.npy', 'meta.jsonl'):
                if marker.get('files', {}).get(name) != CI.sha256_file(directory / name):
                    raise ValueError(f'{name}: checksum mismatch')
    except (OSError, ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError) as error:
        raise DataIntegrityError(f'{directory}: invalid teacher shard: {error}') from error


class ShardWriter:
    """Write an identity-bound partial shard; publish only after full validation and checksums."""

    def __init__(self, directory: Path, rows: np.ndarray, hw: Tuple[int, int], normals: bool, info: Dict[str, Any]) -> None:
        self.dir = Path(directory)
        self.identity = info
        self.rows = np.asarray(rows, dtype=np.int32)
        M, (h, w) = len(rows), hw
        self.dir.mkdir(parents=True, exist_ok=True)
        if (self.dir / 'COMPLETE').exists():
            raise DataIntegrityError(f'{self.dir}: complete shard must be verified, never overwritten')
        fresh = not (self.dir / 'rows.npy').exists()
        if fresh and any(self.dir.iterdir()):
            raise DataIntegrityError(f'{self.dir}: incomplete shard has no rows; refusing to overwrite')
        if not fresh and not np.array_equal(np.load(self.dir / 'rows.npy'), self.rows):
            raise DataIntegrityError(f'{self.dir}: existing shard has different rows (selection changed); move it aside')
        if not fresh:
            try:
                CI.require_identity((read_json(self.dir / 'INFO.json') or {}).get('identity'), info)
                for name, shape, dtype in (('depth.npy', (M, h, w), np.float16),
                                           ('normal.npy', (M, h, w, 3), np.int8), ('done.npy', (M,), np.bool_)):
                    array = np.load(self.dir / name, mmap_mode='r', allow_pickle=False)
                    if array.shape != shape or array.dtype != dtype:
                        raise ValueError(f'{name}: incompatible partial array')
            except (ValueError, OSError) as error:
                raise DataIntegrityError(f'{self.dir}: {error}') from error
        if not normals or info.get('row_selection') != self.rows.tolist() or info.get('hw') != [h, w]:
            raise DataIntegrityError('teacher shard identity does not match rows, shape, or normal contract')
        mode = 'w+' if fresh else 'r+'
        self.depth = np.lib.format.open_memmap(self.dir / 'depth.npy', mode, np.float16, (M, h, w))
        self.normal = np.lib.format.open_memmap(self.dir / 'normal.npy', mode, np.int8, (M, h, w, 3)) if normals else None
        self.done = np.lib.format.open_memmap(self.dir / 'done.npy', mode, np.bool_, (M,))
        if fresh:
            np.save(self.dir / 'rows.npy', self.rows)
            self.done[:] = False
            write_json(self.dir / 'INFO.json', {'identity': info, 'created': now(), 'entries': int(M)})
        self.meta_path = self.dir / 'meta.jsonl'
        self.meta: Dict[int, Dict[str, Any]] = {}
        if self.meta_path.exists():
            for line in self.meta_path.read_text().splitlines():
                try:
                    r = json.loads(line)
                    if int(r['pos']) in self.meta:
                        raise DataIntegrityError(f'{self.dir}: duplicate metadata positions')
                    self.meta[int(r['pos'])] = r
                except (ValueError, KeyError) as error:
                    raise DataIntegrityError(f'{self.dir}: invalid partial metadata') from error
            # A crash may leave metadata written before the corresponding done flag. Discard only those
            # uncommitted entries, and recompute them under the already-verified identity.
            incomplete_meta = [p for p in self.meta if p < 0 or p >= len(self.rows) or not self.done[p]]
            for p in incomplete_meta:
                del self.meta[p]
            if incomplete_meta:
                write_text(self.meta_path, ''.join(json.dumps(self.meta[p]) + '\n' for p in sorted(self.meta)))
        if any(self.done[pos] and pos not in self.meta for pos in range(len(self.rows))):
            raise DataIntegrityError(f'{self.dir}: completed row has no metadata; refusing to resume corrupt shard')

    def pending(self) -> List[int]:
        return [i for i in range(len(self.rows)) if not self.done[i]]

    def put(self, pos: int, depth: np.ndarray, normal: Optional[np.ndarray], meta: Dict[str, Any]) -> None:
        if self.done[pos]:
            raise DataIntegrityError(f'{self.dir}: row already written')
        if depth.shape != tuple(self.identity['hw']) or not np.isfinite(depth).all() or (depth < 0).any() or not (depth > 0).any():
            raise DataIntegrityError('invalid teacher depth shape or values')
        if normal is not None and (normal.shape != tuple(self.identity['hw']) + (3,) or not np.isfinite(normal).all()):
            raise DataIntegrityError('invalid teacher normal shape or values')
        self.depth[pos] = depth.astype(np.float16)
        if not np.isfinite(self.depth[pos]).all():
            raise DataIntegrityError('teacher depth overflows float16')
        if self.normal is not None:
            self.normal[pos] = (np.clip(normal, -1, 1) * 127).round().astype(np.int8) if normal is not None else 0
        with open(self.meta_path, 'a') as f:
            f.write(json.dumps({'pos': pos, 'row': int(self.rows[pos]), **meta,
                                'image_sha256': self.identity['image_sha256'][pos]}) + '\n')
        self.done[pos] = True

    def flush(self) -> None:
        for a in (self.depth, self.normal, self.done):
            if a is not None:
                a.flush()

    def finish(self) -> None:
        self.flush()
        if not bool(self.done.all()):
            raise RuntimeError(f'{self.dir}: {int((~self.done).sum())} entries missing')
        verify_shard(self.dir, self.identity, require_complete=False)
        names = ('INFO.json', 'rows.npy', 'depth.npy', 'normal.npy', 'done.npy', 'meta.jsonl')
        marker = {'schema': CI.SCHEMA, 'identity_sha256': CI.identity_digest(self.identity),
                  'files': {name: CI.sha256_file(self.dir / name) for name in names}}
        write_json(self.dir / 'COMPLETE', marker)
        verify_shard(self.dir, self.identity)


class TeacherReader:
    """Read-only access by (split name, cache row)."""

    def __init__(self, root: Path, teacher_id: str, split_names: Sequence[str],
                 expected: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None) -> None:
        self.root, self.teacher_id = Path(root) / teacher_id, teacher_id
        if expected is None or set(expected) != set(split_names):
            raise DataIntegrityError('teacher reader requires the complete expected cache identities for every dataset')
        self.index: Dict[str, Dict[int, Tuple[int, int]]] = {}
        self.image_hashes: Dict[str, Dict[int, str]] = {}
        self.shards: List[Tuple[Any, Any]] = []
        self.infos: List[Dict[str, Any]] = []
        for name in split_names:
            self.index[name] = {}
            self.image_hashes[name] = {}
            actual = {p.name for p in (self.root / name).glob('shard*of*')} if (self.root / name).is_dir() else set()
            if actual != set(expected[name]):
                raise DataIntegrityError(f'{name}: shard coverage mismatch: expected {sorted(expected[name])}, got {sorted(actual)}')
            for shard_name, identity in sorted(expected[name].items()):
                shard = self.root / name / shard_name
                verify_shard(shard, identity)
                rows = np.load(shard / 'rows.npy')
                depth = np.load(shard / 'depth.npy', mmap_mode='r')
                normal = np.load(shard / 'normal.npy', mmap_mode='r') if (shard / 'normal.npy').exists() else None
                k = len(self.shards)
                self.shards.append((depth, normal))
                self.infos.append(identity)
                for pos, r in enumerate(rows):
                    if int(r) in self.index[name]:
                        raise DataIntegrityError(f'{name}: duplicate row {int(r)} across teacher shards')
                    self.index[name][int(r)] = (k, pos)
                    self.image_hashes[name][int(r)] = identity['image_sha256'][pos]
        try:
            CI.require_exact_coverage({name: [r for ident in expected[name].values() for r in ident['row_selection']]
                                       for name in split_names}, {name: self.index[name] for name in split_names})
        except ValueError as error:
            raise DataIntegrityError(str(error)) from error

    def rows(self, name: str) -> np.ndarray:
        return np.array(sorted(self.index.get(name, {})), dtype=np.int64)

    def get(self, name: str, row: int, rgb: Optional[np.ndarray] = None) -> Optional[Tuple[np.ndarray, Optional[np.ndarray]]]:
        hit = self.index.get(name, {}).get(int(row))
        if hit is None:
            return None
        if rgb is not None and hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest() != self.image_hashes[name][int(row)]:
            raise DataIntegrityError(f'{name} row {row}: source image differs from the teacher-cache identity')
        k, pos = hit
        depth, normal = self.shards[k]
        return np.asarray(depth[pos], dtype=np.float32), (np.asarray(normal[pos], dtype=np.float32) / 127.0 if normal is not None else None)

    def identity(self) -> Dict[str, Any]:
        return {'teacher': self.teacher_id, 'entries': {k: len(v) for k, v in self.index.items()},
                'checkpoint_sha256': sorted({i['teacher']['checkpoint_sha256'] for i in self.infos}), 'digest': json_hash(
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
    writer = ShardWriter(out_dir, rows, (h, w), store_normals, info)
    todo = writer.pending()
    t0 = time.time()
    for n, pos in enumerate(todo):
        if stopper is not None and stopper():
            writer.flush()
            return {'status': 'interrupted', 'done': int(writer.done.sum()), 'total': len(rows)}
        row = int(rows[pos])
        image = np.asarray(rgb_arr[row])
        if hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest() != info['image_sha256'][pos]:
            raise DataIntegrityError(f'{split.name} row {row}: image changed after teacher-cache planning')
        with torch.no_grad():
            img = to_rgb01(image, device)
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
