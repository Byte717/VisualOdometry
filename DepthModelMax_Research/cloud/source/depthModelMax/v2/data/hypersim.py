"""Hypersim (Apple ml-hypersim) selective acquisition.

Source: https://github.com/apple/ml-hypersim (CC BY-SA 3.0). The full
dataset is about 1.9 TB, so this module never downloads whole scenes: it
reads each scene ZIP's central directory over HTTP Range requests and fetches
only the tone-mapped preview JPEG and ``depth_meters`` HDF5 for each frame
(about 2-3 MB per frame instead of ~2 GB per scene).

Splits follow ``metadata_images_split_scene_v1.csv`` (scene-level train / val
/ test). ``test`` is written as ``official_eval`` and never used for training
or selection; ``val`` is used for checkpoint selection.

Depth: ``depth_meters`` is the Euclidean distance to the camera centre, not
planar depth. It is converted with the nominal Hypersim intrinsics (1024 x 768,
60 degree horizontal FOV). A few scenes use non-standard (tilt-shift)
cameras; they are slightly mis-converted by this nominal model. NaN = invalid.
Requires ``h5py``.
"""

from __future__ import annotations

import csv
import io
import random
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .common import DatasetInfo, HttpRangeFile, USER_AGENT, cache_shape, log, require_space, split_dir, validate_split, write_split

SPLIT_CSV = 'https://raw.githubusercontent.com/apple/ml-hypersim/main/evermotion_dataset/analysis/metadata_images_split_scene_v1.csv'
SCENE_URL = 'https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/{scene}.zip'
W, H = 1024, 768
FOCAL = (W / 2) / np.tan(np.pi / 6)


def _planar(distance: np.ndarray) -> np.ndarray:
    u = np.arange(W) + 0.5 - W / 2
    v = np.arange(H) + 0.5 - H / 2
    uu, vv = np.meshgrid(u, v)
    return distance * FOCAL / np.sqrt(FOCAL ** 2 + uu ** 2 + vv ** 2)


def load_split_table(cache: Path) -> list[dict]:
    path = Path(cache) / 'sources' / 'hypersim' / 'metadata_images_split_scene_v1.csv'
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(SPLIT_CSV, headers={'User-Agent': USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            path.write_bytes(r.read())
    with path.open(newline='') as f:
        return [row for row in csv.DictReader(f) if row.get('included_in_public_release', '').lower() == 'true']


def _frames(rows: list[dict], split: str, scenes: int, per_scene: int, seed: int) -> list[tuple[str, str, int]]:
    by_scene: dict[str, list[tuple[str, int]]] = {}
    for row in rows:
        if row['split_partition_name'] == split:
            by_scene.setdefault(row['scene_name'], []).append((row['camera_name'], int(row['frame_id'])))
    rng = random.Random(seed)
    names = sorted(by_scene)
    rng.shuffle(names)
    out = []
    for scene in names[:scenes]:
        frames = sorted(by_scene[scene])
        rng.shuffle(frames)
        out += [(scene, cam, fid) for cam, fid in frames[:per_scene]]
    return out


def _fetch(frames: list[tuple[str, str, int]]):
    import h5py
    current, zf = None, None
    for scene, cam, fid in frames:
        if scene != current:
            zf = zipfile.ZipFile(HttpRangeFile(SCENE_URL.format(scene=scene)))
            names = set(zf.namelist())
            current = scene
        jpg = f'{scene}/images/scene_{cam}_final_preview/frame.{fid:04d}.tonemap.jpg'
        h5 = f'{scene}/images/scene_{cam}_geometry_hdf5/frame.{fid:04d}.depth_meters.hdf5'
        if jpg not in names or h5 not in names:
            log(f'hypersim: missing {jpg} or {h5}; skipping frame')
            continue
        rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(zf.read(jpg), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        with h5py.File(io.BytesIO(zf.read(h5)), 'r') as f:
            dist = np.asarray(f['dataset'], dtype=np.float32)
        depth = _planar(dist)
        valid = np.isfinite(depth) & (depth > 0)
        yield rgb, np.nan_to_num(depth, nan=0.0), valid, {'source': jpg, 'scene': scene, 'camera': cam, 'frame': fid}


def prepare(cache: Path, scenes: int = 20, per_scene: int = 50, seed: int = 0, train_short: int = 384,
            max_gb: float | None = None) -> list[Path]:
    """Fetch ``per_scene`` frames from ``scenes`` train scenes (and proportionally fewer val/test scenes)."""
    if scenes <= 0:
        return []
    rows = load_split_table(cache)
    out = []
    plan = [('train', scenes, train_short, False), ('val', max(2, scenes // 8), train_short, False),
            ('test', max(2, scenes // 8), None, True)]
    est = sum(n * per_scene for _, n, _, _ in plan) * 3 * 2**20
    require_space(Path(cache), est, 'Hypersim frames', max_gb)
    for split, n, short, official in plan:
        target = split_dir(cache, 'hypersim', split)
        if validate_split(target)[0]:
            out.append(target)
            continue
        frames = _frames(rows, split, n, per_scene, seed)
        # Count only frames that exist; missing ones are skipped, so materialise first.
        samples = list(_fetch(frames))
        info = DatasetInfo('hypersim', 'indoor', 0.05, 60.0, 'https://github.com/apple/ml-hypersim', 'CC BY-SA 3.0',
                           official_eval=official)
        size = (H, W) if short is None else cache_shape(H, W, short, 16)
        out.append(write_split(cache, info, split, size, iter(samples), len(samples)))
    return out
