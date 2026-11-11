"""NYU Depth V2 recovery and conversion (Ultralytics PNG conversion).

Source: https://github.com/ultralytics/assets/releases/download/v0.0.0/nyu-depth-png.zip
(441,534,962 bytes; 795 train + 654 official test images; depth PNG uint16 in
millimeters). Ultralytics lists it as CC BY-NC-SA 3.0; cite Silberman et al.
2012. No checksum is published, so integrity is a full ZIP CRC test plus
count/shape/unit checks on the decoded pairs.

Recovery order (first usable wins):
1. Existing extracted PNGs in any known root (``raw/**/images/train``).
2. An existing archive in any known root that passes the ZIP CRC test.
3. A resumable download into ``<cache>/sources/``.

The archive's ``val`` folder is the official 654-image test split. It is
written as ``nyu/test`` with ``official_eval = true`` and the trainer refuses
to use it for training or checkpoint selection.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from .common import (DatasetInfo, download, log, safe_extract_zip, split_dir, validate_split,
                     write_split, zip_ok, cache_shape)

REPO = Path(__file__).resolve().parents[3]
LEGACY_ROOTS = (REPO / 'train' / 'data_nyu', REPO / 'depthModelMax' / 'data' / 'nyu_depth_v2')
URL = 'https://github.com/ultralytics/assets/releases/download/v0.0.0/nyu-depth-png.zip'
ARCHIVE_SIZE = 441_534_962
COUNTS = {'train': 795, 'val': 654}
LEGACY_SIZE = 128

INFO = DatasetInfo('nyu', 'indoor', 1e-3, 10.0, URL, 'CC BY-NC-SA 3.0 (Ultralytics conversion of NYU Depth V2)')
TEST_INFO = DatasetInfo('nyu', 'indoor', 1e-3, 10.0, URL, INFO.license, official_eval=True)


def _roots(cache: Path) -> list[Path]:
    return [*LEGACY_ROOTS, Path(cache) / 'sources' / 'nyu']


def find_extracted(cache: Path) -> Path | None:
    """Return a dataset root whose PNG pairs are complete, from any trainer's cache."""
    for root in _roots(cache):
        for candidate in sorted((root / 'raw').glob('**/images/train')) if (root / 'raw').exists() else []:
            base = candidate.parent.parent
            if all(_pair_count(base, split) == n for split, n in COUNTS.items()):
                return base
            log(f'NYU extraction at {base} is incomplete; ignoring it')
    return None


def _pairs(base: Path, split: str) -> list[tuple[Path, Path]]:
    images = base / 'images' / split
    depths = base / 'depth' / split
    out = []
    for path in sorted(p for p in images.rglob('*') if p.suffix.lower() in ('.png', '.jpg', '.jpeg')):
        depth = (depths / path.relative_to(images)).with_suffix('.png')
        if depth.is_file() and depth.stat().st_size > 0:
            out.append((path, depth))
    return out


def _pair_count(base: Path, split: str) -> int:
    return len(_pairs(base, split)) if (base / 'images' / split).is_dir() else 0


def find_archive(cache: Path) -> Path | None:
    for root in _roots(cache):
        archive = root / 'nyu-depth-png.zip'
        if archive.is_file():
            if archive.stat().st_size == ARCHIVE_SIZE and zip_ok(archive):
                return archive
            log(f'{archive} failed size/CRC check ({archive.stat().st_size} bytes); not using it')
    return None


def acquire(cache: Path, max_gb: float | None = None) -> Path:
    """Return the extracted NYU root, extracting or downloading only what is missing."""
    base = find_extracted(cache)
    if base:
        log(f'NYU: reusing extracted PNGs at {base}')
        return base
    archive = find_archive(cache)
    if archive is None:
        target = Path(cache) / 'sources' / 'nyu' / 'nyu-depth-png.zip'
        # Continue a .part left by either legacy trainer instead of restarting.
        if not (target.with_name(target.name + '.part')).exists():
            for root in LEGACY_ROOTS:
                legacy_part = root / 'nyu-depth-png.zip.part'
                if legacy_part.is_file() and legacy_part.stat().st_size <= ARCHIVE_SIZE:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(legacy_part, target.with_name(target.name + '.part'))
                    log(f'NYU: continuing partial download copied from {legacy_part}')
                    break
        archive = download(URL, target, expected_size=ARCHIVE_SIZE, max_gb=max_gb)
        if not zip_ok(archive):
            bad = archive.with_name(archive.name + f'.badzip-{int(time.time())}')
            archive.replace(bad)
            raise IOError(f'downloaded NYU archive failed the ZIP CRC test; kept as {bad}; rerun')
    raw = archive.parent / 'raw'
    log(f'NYU: extracting {archive} -> {raw}')
    safe_extract_zip(archive, raw)
    base = find_extracted(cache)
    if base is None:
        raise RuntimeError(f'NYU extraction under {raw} does not contain {COUNTS} pairs')
    return base


def _load_pair(image_path: Path, depth_path: Path) -> tuple[np.ndarray, np.ndarray]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if image is None or depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
        raise ValueError(f'cannot decode RGB + uint16 depth: {image_path}, {depth_path}')
    if image.shape[:2] != depth.shape:
        raise ValueError(f'RGB/depth size mismatch: {image_path}')
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), depth.astype(np.float32) / 1000.0  # millimeters -> meters


def _scene_of(path: Path, index: int) -> str:
    # Files are named nyu_NNNN after their index in the original 1449-frame
    # labeled set, which is ordered by recording. Contiguous index blocks are
    # the closest available scene grouping (scene names are not included).
    match = re.search(r'(\d+)$', path.stem)
    return f'block{int(match.group(1)) // 25:03d}' if match else f'block{index // 25:03d}'


def prepare(cache: Path, train_short: int = 384, max_gb: float | None = None) -> list[Path]:
    """Build ``nyu/train`` (resized, for training) and ``nyu/test`` (native size, official eval)."""
    out = []
    targets = (('train', 'train', INFO, train_short), ('val', 'test', TEST_INFO, None))
    if all(validate_split(split_dir(cache, 'nyu', name))[0] for _, name, _, _ in targets):
        log('NYU: V2 caches already complete and valid')
        return [split_dir(cache, 'nyu', name) for _, name, _, _ in targets]
    base = acquire(cache, max_gb)
    for source_split, name, info, short in targets:
        pairs = _pairs(base, source_split)
        if len(pairs) != COUNTS[source_split]:
            raise RuntimeError(f'NYU {source_split}: {len(pairs)} pairs, expected {COUNTS[source_split]}')
        first, _ = _load_pair(*pairs[0])
        size = cache_shape(*first.shape[:2], short, 16) if short else first.shape[:2]

        def samples(pairs=pairs, source_split=source_split):
            for index, (image_path, depth_path) in enumerate(pairs):
                rgb, depth = _load_pair(image_path, depth_path)
                yield rgb, depth, depth > 0, {
                    'source': str(image_path.relative_to(base)), 'depth_source': str(depth_path.relative_to(base)),
                    'scene': _scene_of(image_path, index), 'source_split': source_split,
                    'original_hw': list(depth.shape)}

        out.append(write_split(cache, info, name, tuple(size), samples(), len(pairs)))
    return out


# ----------------------------------------------------------------------------
# Legacy 128x128 caches used by train/train.py and depthModelMax/train.py
# ----------------------------------------------------------------------------

def check_legacy(root: Path) -> dict[str, str]:
    """Validate a legacy ``processed_train`` / ``processed_test`` pair."""
    result = {}
    for folder, n in (('processed_train', 795), ('processed_test', 654)):
        path = root / folder
        if not path.exists():
            result[folder] = 'missing'
            continue
        try:
            files = (path / 'files.txt').read_text(encoding='utf-8').splitlines()
            images = np.load(path / 'images.npy', mmap_mode='r')
            depth = np.load(path / 'depth.npy', mmap_mode='r')
            if len(files) != n or images.shape != (n, LEGACY_SIZE, LEGACY_SIZE, 3) or depth.shape != (n, LEGACY_SIZE, LEGACY_SIZE):
                result[folder] = f'incompatible shapes/counts: files={len(files)} images={images.shape} depth={depth.shape}'
                continue
            idx = np.linspace(0, n - 1, 16).astype(int)
            d = np.asarray(depth[idx])
            if not np.isfinite(d).all() or (d > 0).mean() < 0.3 or d.max() > 20 or np.asarray(images[idx]).reshape(16, -1).std(1).min() < 1:
                result[folder] = 'contents fail sampled checks (likely truncated or unwritten)'
                continue
            result[folder] = 'ok'
        except (OSError, ValueError) as error:
            result[folder] = f'unreadable: {error}'
    return result


def repair_legacy(root: Path, cache: Path, max_gb: float | None = None) -> None:
    """Regenerate only the invalid legacy arrays in ``root``; invalid ones are moved aside, never deleted."""
    status = check_legacy(root)
    bad = [folder for folder, state in status.items() if state != 'ok']
    if not bad:
        log(f'legacy NYU cache at {root} is valid')
        return
    base = acquire(cache, max_gb)
    for folder in bad:
        split = 'train' if folder == 'processed_train' else 'val'
        pairs = _pairs(base, split)
        tmp = root / f'{folder}.tmp'
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        rgb_array = np.lib.format.open_memmap(tmp / 'images.npy', 'w+', np.uint8, (len(pairs), LEGACY_SIZE, LEGACY_SIZE, 3))
        depth_array = np.lib.format.open_memmap(tmp / 'depth.npy', 'w+', np.float32, (len(pairs), LEGACY_SIZE, LEGACY_SIZE))
        for index, (image_path, depth_path) in enumerate(pairs):
            rgb, depth = _load_pair(image_path, depth_path)
            rgb_array[index] = cv2.resize(rgb, (LEGACY_SIZE, LEGACY_SIZE), interpolation=cv2.INTER_AREA)
            depth_array[index] = cv2.resize(depth, (LEGACY_SIZE, LEGACY_SIZE), interpolation=cv2.INTER_NEAREST)
        rgb_array.flush()
        depth_array.flush()
        del rgb_array, depth_array
        (tmp / 'files.txt').write_text('\n'.join(str(p.relative_to(base)) for p, _ in pairs), encoding='utf-8')
        final = root / folder
        if final.exists():
            aside = root / f'{folder}.invalid-{int(time.time())}'
            final.replace(aside)
            log(f'moved invalid legacy {final} -> {aside}')
        tmp.replace(final)
        log(f'regenerated legacy {final} ({status[folder]})')


def report(cache: Path) -> dict:
    return {
        'legacy': {str(root): check_legacy(root) for root in LEGACY_ROOTS},
        'extracted': str(find_extracted(cache) or ''),
        'archive': str(find_archive(cache) or ''),
        'v2': {name: validate_split(split_dir(cache, 'nyu', name))[1] for name in ('train', 'test')},
    }


if __name__ == '__main__':
    import sys
    from .common import default_cache_root
    print(json.dumps(report(Path(sys.argv[1]) if len(sys.argv) > 1 else default_cache_root()), indent=2))
