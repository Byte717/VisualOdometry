"""Shared download, validation, and cache-writing helpers.

Every processed dataset split is stored as one directory:

    <cache>/<dataset>/<split>/
        rgb.npy        uint8   (N, H, W, 3)
        depth.npy      float16 (N, H, W)  meters, 0 = invalid
        manifest.jsonl one JSON object per sample (source file, scene, split)
        meta.json      dataset metadata, shapes, counts, depth range
        COMPLETE       written last; a split without it is never reused

Splits are written into ``<split>.tmp-<pid>`` and renamed into place, so an
interrupted preparation never leaves a directory that looks complete.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np

CACHE_VERSION = 1
USER_AGENT = 'VisualOdometry-DepthModelMaxV2/1.0'


def log(msg: str) -> None:
    print(f'[data] {msg}', flush=True)


# ----------------------------------------------------------------------------
# Storage checks
# ----------------------------------------------------------------------------

def free_bytes(path: Path) -> int:
    path = Path(path)
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def require_space(path: Path, needed: int, what: str, max_gb: float | None) -> None:
    """Refuse a download that does not fit, or exceeds the explicit cap.

    Filesystem free space on a NAS is not the same as a personal quota; the
    shell scripts print ``quota`` output separately, and ``max_gb`` is the
    user-controlled upper bound for any one download.
    """
    gib = needed / 2**30
    if max_gb is not None and gib > max_gb:
        raise RuntimeError(
            f'{what} needs {gib:.1f} GiB, above --max-download-gb={max_gb}. '
            'Raise the limit explicitly after checking your quota.')
    free = free_bytes(path)
    if free < needed * 1.1:
        raise RuntimeError(f'{what} needs {gib:.1f} GiB but only {free / 2**30:.1f} GiB is free at {path}')


# ----------------------------------------------------------------------------
# Downloads
# ----------------------------------------------------------------------------

def _request(url: str, start: int = 0, timeout: int = 60):
    headers = {'User-Agent': USER_AGENT}
    if start:
        headers['Range'] = f'bytes={start}-'
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)


def remote_size(url: str) -> int | None:
    try:
        request = urllib.request.Request(url, method='HEAD', headers={'User-Agent': USER_AGENT})
        with urllib.request.urlopen(request, timeout=30) as response:
            length = response.headers.get('Content-Length')
            return int(length) if length else None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def file_md5(path: Path, chunk: int = 8 * 2**20) -> str:
    digest = hashlib.md5()
    with Path(path).open('rb') as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path, *, expected_size: int | None = None, md5: str | None = None,
             max_gb: float | None = None, retries: int = 5) -> Path:
    """Download ``url`` to ``destination`` with HTTP Range resume.

    Data goes to ``<destination>.part``. When the server answers a Range
    request with 206 the download continues; with 200 it restarts from zero,
    so a server without Range support can never splice two responses. The
    file only takes its final name after size (and MD5, when published)
    checks pass.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        if expected_size and destination.stat().st_size != expected_size:
            raise RuntimeError(f'{destination} exists with size {destination.stat().st_size}, expected {expected_size}; '
                               'move it aside manually if it is corrupt (it is never deleted automatically)')
        return destination
    partial = destination.with_name(destination.name + '.part')
    total = expected_size or remote_size(url)
    if total:
        require_space(destination.parent, total - (partial.stat().st_size if partial.exists() else 0), destination.name, max_gb)
    for attempt in range(1, retries + 1):
        start = partial.stat().st_size if partial.exists() else 0
        if total and start > total:
            log(f'{partial.name} is larger than the remote file; restarting it')
            partial.unlink()
            start = 0
        if total and start == total:
            break
        try:
            with _request(url, start) as response:
                resumed = start > 0 and response.status == 206
                if start and not resumed:
                    log('server ignored Range request; restarting download from zero')
                    start = 0
                mode = 'ab' if resumed else 'wb'
                log(f'downloading {url} -> {destination} ({"resume at " + _gb(start) if resumed else "from start"}, '
                    f'total {_gb(total) if total else "unknown"})')
                last = time.time()
                with partial.open(mode) as output:
                    done = start
                    while block := response.read(4 * 2**20):
                        output.write(block)
                        done += len(block)
                        if time.time() - last > 15:
                            log(f'  {destination.name}: {_gb(done)}' + (f' / {_gb(total)}' if total else ''))
                            last = time.time()
            if total is None or partial.stat().st_size == total:
                break
            log(f'connection closed at {_gb(partial.stat().st_size)} of {_gb(total)}; retrying')
        except (urllib.error.URLError, OSError, TimeoutError) as error:
            log(f'download attempt {attempt}/{retries} failed: {error}')
            if attempt == retries:
                raise
            time.sleep(min(60, 5 * attempt))
    size = partial.stat().st_size
    if total and size != total:
        raise IOError(f'{partial} has {size} bytes, expected {total}; rerun to resume')
    if md5:
        log(f'verifying MD5 of {partial.name}...')
        actual = file_md5(partial)
        if actual != md5:
            bad = partial.with_name(partial.name + f'.badmd5-{int(time.time())}')
            partial.replace(bad)
            raise IOError(f'MD5 mismatch for {url}: {actual} != {md5}; kept as {bad}')
    partial.replace(destination)
    return destination


def _gb(n: int | None) -> str:
    return 'unknown' if n is None else f'{n / 2**30:.2f} GiB'


class HttpRangeFile:
    """Minimal seekable read-only file over HTTP Range requests.

    ``zipfile`` only needs the central directory and the members it reads, so
    this lets Hypersim frames be fetched without downloading a 2 GB scene zip.
    """

    def __init__(self, url: str, size: int | None = None) -> None:
        self.url = url
        self.size = size or remote_size(url)
        if not self.size:
            raise IOError(f'cannot determine size of {url}')
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b''
        end = min(self.size, self.pos + n) - 1
        for attempt in range(5):
            try:
                request = urllib.request.Request(self.url, headers={'User-Agent': USER_AGENT, 'Range': f'bytes={self.pos}-{end}'})
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206:
                        raise IOError('server does not support Range requests')
                    data = response.read()
                break
            except (urllib.error.URLError, OSError, TimeoutError):
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
        self.pos += len(data)
        return data

    def close(self) -> None:
        pass


# ----------------------------------------------------------------------------
# Archive integrity and safe extraction
# ----------------------------------------------------------------------------

def zip_ok(path: Path, full: bool = True) -> bool:
    """ZIP integrity: central directory parses and (optionally) every CRC matches."""
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None if full else len(archive.infolist()) > 0
    except (zipfile.BadZipFile, OSError, EOFError):
        return False


def safe_extract_zip(archive: Path, destination: Path, members: Iterable[str] | None = None) -> None:
    """Extract without path traversal or symlinks; reuse files whose size matches."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    wanted = set(members) if members is not None else None
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            if wanted is not None and member.filename not in wanted:
                continue
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(root) or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f'unsafe archive entry: {member.filename}')
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file() and target.stat().st_size == member.file_size:
                continue
            temporary = target.with_name(target.name + '.part')
            with zipped.open(member) as source, temporary.open('wb') as output:
                shutil.copyfileobj(source, output)
            temporary.replace(target)


def safe_extract_tar(archive: Path, destination: Path, keep=lambda name: True) -> None:
    """Stream-extract regular files only; reuse files whose size matches."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(archive, 'r|*') as tarred:
        for member in tarred:
            if not member.isfile() or not keep(member.name):
                continue
            target = (destination / member.name).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f'unsafe archive entry: {member.name}')
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file() and target.stat().st_size == member.size:
                continue
            temporary = target.with_name(target.name + '.part')
            with tarred.extractfile(member) as source, temporary.open('wb') as output:
                shutil.copyfileobj(source, output)
            temporary.replace(target)


# ----------------------------------------------------------------------------
# Resizing (aspect-ratio preserving)
# ----------------------------------------------------------------------------

def cache_shape(height: int, width: int, short_side: int, multiple: int = 14) -> tuple[int, int]:
    """Scale so the short side is ``short_side``; round both sides to ``multiple``.

    Rounding changes the aspect ratio by at most ``multiple / side``, which is
    below 2% for the 336-pixel default and avoids padding at the backbone.
    """
    scale = short_side / min(height, width)
    h = max(multiple, int(round(height * scale / multiple)) * multiple)
    w = max(multiple, int(round(width * scale / multiple)) * multiple)
    return h, w


def resize_pair(rgb: np.ndarray, depth: np.ndarray, valid: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Area-resize RGB; nearest-resize depth so invalid pixels never blend into valid ones."""
    h, w = size
    rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    depth = np.where(valid & np.isfinite(depth), depth, 0).astype(np.float32)
    depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
    return rgb, depth


# ----------------------------------------------------------------------------
# Cache writing and validation
# ----------------------------------------------------------------------------

@dataclass
class DatasetInfo:
    name: str
    domain: str            # indoor | outdoor | mixed
    min_depth: float       # meters; smaller values are masked
    max_depth: float       # meters; larger values are masked
    source: str            # URL or description
    license: str
    official_eval: bool = False  # True for held-out benchmark splits (never train or select on these)


def split_dir(cache: Path, dataset: str, split: str) -> Path:
    return Path(cache) / dataset / split


def write_split(cache: Path, info: DatasetInfo, split: str, size: tuple[int, int],
                samples: Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, dict]], count: int) -> Path:
    """Write ``count`` samples (rgb uint8 HxWx3, depth float m, valid bool, record) atomically."""
    final = split_dir(cache, info.name, split)
    if validate_split(final, quick=True)[0]:
        log(f'{info.name}/{split} already complete; not rewriting')
        return final
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name(f'{split}.tmp-{os.getpid()}')
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    h, w = size
    rgb_arr = np.lib.format.open_memmap(tmp / 'rgb.npy', 'w+', np.uint8, (count, h, w, 3))
    dep_arr = np.lib.format.open_memmap(tmp / 'depth.npy', 'w+', np.float16, (count, h, w))
    written = 0
    stats = []
    last = time.time()
    with (tmp / 'manifest.jsonl').open('w', encoding='utf-8') as manifest:
        for rgb, depth, valid, record in samples:
            if written >= count:
                break
            rgb, depth = resize_pair(rgb, depth, valid, size)
            depth = np.where((depth >= info.min_depth) & (depth <= info.max_depth), depth, 0)
            rgb_arr[written] = rgb
            dep_arr[written] = depth.astype(np.float16)
            frac = float((depth > 0).mean())
            record = {**record, 'index': written, 'split': split, 'valid_fraction': round(frac, 4)}
            manifest.write(json.dumps(record) + '\n')
            stats.append(frac)
            written += 1
            if time.time() - last > 20:
                log(f'  {info.name}/{split}: {written}/{count}')
                last = time.time()
    if written != count:
        raise RuntimeError(f'{info.name}/{split}: expected {count} samples, produced {written}')
    rgb_arr.flush()
    dep_arr.flush()
    del rgb_arr, dep_arr
    meta = {
        'cache_version': CACHE_VERSION, 'dataset': info.name, 'split': split, 'count': count,
        'height': h, 'width': w, 'domain': info.domain, 'min_depth': info.min_depth,
        'max_depth': info.max_depth, 'source': info.source, 'license': info.license,
        'official_eval': info.official_eval, 'depth_units': 'meters (float16, 0 = invalid)',
        'mean_valid_fraction': float(np.mean(stats)) if stats else 0.0, 'created': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    (tmp / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    ok, why = validate_split(tmp, quick=False, require_marker=False)
    if not ok:
        raise RuntimeError(f'freshly written {info.name}/{split} failed validation: {why}')
    (tmp / 'COMPLETE').write_text(str(time.time()), encoding='utf-8')
    if final.exists():
        # Only incomplete or invalid splits reach this point; keep them for inspection.
        aside = final.with_name(f'{split}.invalid-{int(time.time())}')
        final.replace(aside)
        log(f'moved previous invalid {final} to {aside}')
    tmp.replace(final)
    log(f'wrote {info.name}/{split}: {count} samples at {h}x{w} -> {final}')
    return final


def validate_split(path: Path, quick: bool = False, require_marker: bool = True) -> tuple[bool, str]:
    """Check presence, header shapes, counts, and (unless quick) sampled contents."""
    path = Path(path)
    if require_marker and not (path / 'COMPLETE').is_file():
        return False, 'missing COMPLETE marker'
    try:
        meta = json.loads((path / 'meta.json').read_text(encoding='utf-8'))
        if meta.get('cache_version') != CACHE_VERSION:
            return False, f'cache version {meta.get("cache_version")} != {CACHE_VERSION}'
        count, h, w = meta['count'], meta['height'], meta['width']
        rgb = np.load(path / 'rgb.npy', mmap_mode='r')
        depth = np.load(path / 'depth.npy', mmap_mode='r')
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        return False, f'unreadable: {error}'
    if rgb.shape != (count, h, w, 3) or rgb.dtype != np.uint8:
        return False, f'rgb.npy shape/dtype {rgb.shape} {rgb.dtype}'
    if depth.shape != (count, h, w) or depth.dtype != np.float16:
        return False, f'depth.npy shape/dtype {depth.shape} {depth.dtype}'
    # np.load maps the header-declared size; a truncated file raises above or here.
    expected = {'rgb.npy': count * h * w * 3, 'depth.npy': count * h * w * 2}
    for name, payload in expected.items():
        if (path / name).stat().st_size < payload:
            return False, f'{name} truncated'
    try:
        lines = (path / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()
    except OSError:
        return False, 'manifest missing'
    if len(lines) != count:
        return False, f'manifest has {len(lines)} rows, expected {count}'
    if not quick and count:
        idx = np.unique(np.linspace(0, count - 1, min(count, 32)).astype(int))
        d = np.asarray(depth[idx], dtype=np.float32)
        r = np.asarray(rgb[idx])
        if not np.isfinite(d).all():
            return False, 'non-finite depth values'
        valid = d > 0
        if valid.mean() < 0.01:
            return False, 'sampled depth almost entirely invalid'
        if d[valid].min() < meta['min_depth'] * 0.999 or d[valid].max() > meta['max_depth'] * 1.001:
            return False, 'sampled depth outside declared range'
        if (r.reshape(len(idx), -1).std(1) < 1).any():
            return False, 'a sampled RGB image is constant (likely unwritten)'
    return True, 'ok'


def read_meta(path: Path) -> dict:
    return json.loads((Path(path) / 'meta.json').read_text(encoding='utf-8'))


def default_cache_root() -> Path:
    env = os.environ.get('MAX_DATA')
    if env:
        return Path(env)
    return Path.home() / 'vo_max' / 'data'


if __name__ == '__main__':
    sys.exit(0)
