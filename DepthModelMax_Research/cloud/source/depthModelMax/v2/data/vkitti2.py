"""Virtual KITTI 2 (Naver Labs Europe), optional outdoor synthetic data.

Source: https://europe.naverlabs.com/research/computer-vision/proxy-virtual-worlds-vkitti-2/
(CC BY-NC-SA 3.0). Archives (no published checksum; size + tar integrity):
  vkitti_2.0.3_rgb.tar    7,532,472,320 bytes
  vkitti_2.0.3_depth.tar  8,145,715,200 bytes
Depth PNGs are uint16 centimetres; 65535 (655.35 m) marks sky and is invalid.
Only Camera_0 and every ``stride``-th frame are extracted. ``Scene20`` is held
out as the validation/evaluation scene; there is no official split.
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

from .common import DatasetInfo, cache_shape, download, log, safe_extract_tar, split_dir, validate_split, write_split

BASE = 'https://download.europe.naverlabs.com/virtual_kitti_2.0.3/'
ARCHIVES = {'rgb': ('vkitti_2.0.3_rgb.tar', 7_532_472_320), 'depth': ('vkitti_2.0.3_depth.tar', 8_145_715_200)}
VAL_SCENE = 'Scene20'
PATTERN = re.compile(r'(Scene\d+)/([^/]+)/frames/(rgb|depth)/Camera_0/(rgb|depth)_(\d+)\.(jpg|png)$')


def prepare(cache: Path, stride: int = 5, train_short: int = 384, max_gb: float | None = None) -> list[Path]:
    targets = {s: split_dir(cache, 'vkitti2', s) for s in ('train', 'val')}
    if all(validate_split(p)[0] for p in targets.values()):
        return list(targets.values())
    sources = Path(cache) / 'sources' / 'vkitti2'
    raw = sources / 'raw'

    def keep(name: str) -> bool:
        m = PATTERN.search(name)
        return bool(m) and int(m.group(5)) % stride == 0

    for kind, (fname, size) in ARCHIVES.items():
        archive = download(BASE + fname, sources / fname, expected_size=size, max_gb=max_gb)
        log(f'VKITTI2: extracting Camera_0, every {stride}th frame, from {fname}')
        safe_extract_tar(archive, raw, keep)
    pairs = {'train': [], 'val': []}
    for rgb_path in sorted(raw.rglob('rgb_*.jpg')):
        m = PATTERN.search(rgb_path.as_posix())
        if not m:
            continue
        scene, variation, _, _, frame, _ = m.groups()
        depth_path = next(iter(raw.rglob(f'{scene}/{variation}/frames/depth/Camera_0/depth_{frame}.png')), None)
        if depth_path:
            pairs['val' if scene == VAL_SCENE else 'train'].append((rgb_path, depth_path, scene, variation, frame))
    out = []
    for split, items in pairs.items():
        if validate_split(targets[split])[0]:
            out.append(targets[split])
            continue

        def samples(items=items):
            for rgb_path, depth_path, scene, variation, frame in items:
                rgb = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)
                raw_d = cv2.imread(str(depth_path), cv2.IMREAD_ANYDEPTH)
                depth = raw_d.astype(np.float32) / 100.0  # centimetres -> metres
                yield rgb, depth, raw_d < 65535, {'source': rgb_path.relative_to(raw).as_posix(), 'scene': scene,
                                                   'variation': variation, 'frame': int(frame)}

        info = DatasetInfo('vkitti2', 'outdoor', 0.1, 80.0, BASE, 'CC BY-NC-SA 3.0')
        size = cache_shape(375, 1242, train_short, 16)
        out.append(write_split(cache, info, split, size, samples(), len(items)))
    return out
