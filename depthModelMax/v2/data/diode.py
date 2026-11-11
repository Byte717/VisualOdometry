"""DIODE (Dense Indoor/Outdoor DEpth) download and conversion.

Source: https://diode-dataset.org / https://github.com/diode-dataset/diode-devkit (MIT license).
  val.tar.gz    2,774,625,282 bytes  MD5 5c895d09201b88973c8fe4552a67dd85  (official validation split)
  train.tar.gz 86,747,209,190 bytes  MD5 3a94632398fe1d002d89f11743f748b1  (opt-in: --diode-train)
Depth is float32 meters (``*_depth.npy``, H x W x 1) with a validity mask
(``*_depth_mask.npy``); images are 768 x 1024 PNG.

The official ``val`` split has no released test counterpart, so it is kept as
the held-out evaluation set (``val_indoor`` / ``val_outdoor``, native
resolution, ``official_eval``). Training uses ``train`` only, with
scene-disjoint validation held out by the trainer.

Archives are converted by streaming through the local tar.gz, so the
86 GB training archive is never extracted to disk.
"""

from __future__ import annotations

import io
import re
import tarfile
from pathlib import Path

import numpy as np
import cv2

from .common import DatasetInfo, download, log, split_dir, validate_split, write_split, cache_shape

BASE = 'http://diode-dataset.s3.amazonaws.com/'
ARCHIVES = {
    'val': ('val.tar.gz', 2_774_625_282, '5c895d09201b88973c8fe4552a67dd85'),
    'train': ('train.tar.gz', 86_747_209_190, '3a94632398fe1d002d89f11743f748b1'),
}
LICENSE = 'MIT (DIODE, Vasiljevic et al. 2019)'
RANGES = {'indoor': (0.1, 50.0), 'outdoor': (0.1, 300.0)}


def _info(domain: str, official: bool) -> DatasetInfo:
    lo, hi = RANGES[domain]
    return DatasetInfo('diode', domain, lo, hi, BASE, LICENSE, official_eval=official)


def _iter_samples(archive: Path, domain_dir: str):
    """Yield (rgb, depth, valid, record) from a DIODE tar.gz in archive order.

    Each sample's three files are adjacent in the archive; they are buffered by
    name until all three are present.
    """
    pending: dict[str, dict] = {}
    with tarfile.open(archive, 'r|gz') as tar:
        for member in tar:
            if not member.isfile() or f'/{domain_dir}/' not in f'/{member.name}':
                continue
            name = member.name
            m = re.match(r'(.*/)?([^/]+?)(_depth_mask\.npy|_depth\.npy|\.png)$', name)
            if not m:
                continue
            key = (m.group(1) or '') + m.group(2)
            data = tar.extractfile(member).read()
            entry = pending.setdefault(key, {})
            entry[m.group(3)] = data
            if len(entry) == 3:
                del pending[key]
                rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(entry['.png'], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                depth = np.load(io.BytesIO(entry['_depth.npy']))[..., 0].astype(np.float32)
                mask = np.load(io.BytesIO(entry['_depth_mask.npy'])).astype(bool)
                parts = key.split('/')
                scene = next((p for p in parts if p.startswith('scene_')), parts[-2] if len(parts) > 1 else key)
                yield rgb, depth, mask & (depth > 0), {'source': key, 'scene': f'{domain_dir}/{scene}',
                                                       'scan': next((p for p in parts if p.startswith('scan_')), '')}


def _count(archive: Path, domain_dir: str) -> int:
    n = 0
    with tarfile.open(archive, 'r|gz') as tar:
        for member in tar:
            if member.isfile() and f'/{domain_dir}/' in f'/{member.name}' and member.name.endswith('_depth_mask.npy'):
                n += 1
    return n


def prepare(cache: Path, include_train: bool = False, train_short: int = 384, max_gb: float | None = None) -> list[Path]:
    out = []
    sources = Path(cache) / 'sources' / 'diode'
    jobs = [('val', 'indoors', 'val_indoor', 'indoor', True, None), ('val', 'outdoor', 'val_outdoor', 'outdoor', True, None)]
    if include_train:
        # Indoor and outdoor are written as one training split; per-sample ranges come from the wider one.
        jobs += [('train', 'indoors', 'train_indoor', 'indoor', False, train_short),
                 ('train', 'outdoor', 'train_outdoor', 'outdoor', False, train_short)]
    for part, domain_dir, name, domain, official, short in jobs:
        target = split_dir(cache, 'diode', name)
        if validate_split(target)[0]:
            log(f'DIODE {name}: already complete')
            out.append(target)
            continue
        fname, size, md5 = ARCHIVES[part]
        archive = download(BASE + fname, sources / fname, expected_size=size, md5=md5, max_gb=max_gb)
        count = _count(archive, domain_dir)
        if count == 0:
            raise RuntimeError(f'no {domain_dir} samples found in {archive}')
        out.append(write_split(cache, _info(domain, official), name, (768, 1024) if short is None else cache_shape(768, 1024, short, 16),
                               _iter_samples(archive, domain_dir), count))
    if include_train:
        _link_train(cache)
    return out


def _link_train(cache: Path) -> None:
    """Merge train_indoor + train_outdoor into ``diode/train`` (the name the trainer looks for)."""
    from .common import write_split as _ws
    final = split_dir(cache, 'diode', 'train')
    if validate_split(final)[0]:
        return
    parts = [split_dir(cache, 'diode', n) for n in ('train_indoor', 'train_outdoor')]
    import json
    metas = [json.loads((p / 'meta.json').read_text()) for p in parts]

    def samples():
        for p in parts:
            rgb = np.load(p / 'rgb.npy', mmap_mode='r')
            dep = np.load(p / 'depth.npy', mmap_mode='r')
            rows = [json.loads(line) for line in (p / 'manifest.jsonl').read_text().splitlines()]
            for i, r in enumerate(rows):
                d = np.asarray(dep[i], dtype=np.float32)
                yield np.asarray(rgb[i]), d, d > 0, {k: v for k, v in r.items() if k not in ('index', 'split', 'valid_fraction')}

    info = DatasetInfo('diode', 'mixed', 0.1, 300.0, BASE, LICENSE)
    _ws(cache, info, 'train', (metas[0]['height'], metas[0]['width']), samples(), sum(m['count'] for m in metas))
