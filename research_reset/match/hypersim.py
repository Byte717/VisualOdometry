"""Prepare Hypersim training frames; use --scenes N for a resumable trial.

45 official train scenes x 60 photos (5 kept out of training), by HTTP range requests from Apple's scene archives (never a whole one).  Dataset
licence CC BY-SA 3.0.  Drafted by an outside job (GPT-6.2-sol-pro) and reviewed.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import json
import re
import shutil
import stat
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests
from urllib3.exceptions import HTTPError

from research_reset.match.bench import SCRATCH
from research_reset.prep import net

REVISION = '3463c5c4a75f3cbfc65ed31cfd6e87204b3a2254'
METADATA = f'https://raw.githubusercontent.com/apple/ml-hypersim/{REVISION}'
SPLIT = 'evermotion_dataset/analysis/metadata_images_split_scene_v1.csv'
CAMERAS = 'contrib/mikeroberts3000/metadata_camera_parameters.csv'
ASSETS = 'https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes'
SCENES, PER_SCENE = 45, 60
DEV_SCENES = 5                 # the last five scenes in selection order are never trained on: a second development set
W, H = 640, 480
DOWNLOAD_CAP = DISK_CAP = 8_000_000_000
WORKING_CAP = 30_000_000_000
METADATA_CAP = 8_000_000
BOOKKEEPING = 1 << 20   # space for directory entries, the byte ledger and provenance between scans
SCENE_SALT = 'hypersim-v1-train'
CONTENT_RANGE = re.compile(r'bytes (\d+)-(\d+)/(\d+)')


class DiskBudget:
    def __init__(self, root, working_root, other_bytes):
        self.root, self.working_root, self.other_bytes = root, working_root, other_bytes

    @staticmethod
    def allocation(path):
        entry = path.lstat()
        return max(entry.st_size, entry.st_blocks * 512)

    def refresh(self):
        self.prepared, self.working = 0, self.other_bytes
        pending = [(self.working_root, False)]
        while pending:
            directory, inside = pending.pop()
            for path in directory.iterdir():
                entry = path.lstat()
                size = max(entry.st_size, entry.st_blocks * 512)
                self.working += size
                in_hypersim = inside or path == self.root
                if in_hypersim:
                    self.prepared += size
                if stat.S_ISDIR(entry.st_mode):
                    pending.append((path, in_hypersim))
        self.check()

    def check(self, extra=0):
        needed = extra + BOOKKEEPING
        if self.prepared + needed > DISK_CAP:
            raise net.BudgetExceeded(f'Hypersim disk cap {DISK_CAP} B would be exceeded')
        if self.working + needed > WORKING_CAP:
            raise net.BudgetExceeded(f'working-set disk cap {WORKING_CAP} B would be exceeded')
        if needed > shutil.disk_usage(self.root).free:
            raise net.BudgetExceeded(f'not enough free space on {self.root} for {needed} B')

    def write(self, path, data):
        """Budget the atomic temporary file while the previous version still exists."""
        self.check(len(data))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.part')
        before = sum(self.allocation(p) for p in (path, tmp) if p.exists())
        tmp.write_bytes(data)
        tmp.replace(path)
        delta = self.allocation(path) - before
        self.prepared += delta
        self.working += delta

    def write_json(self, path, value):
        self.write(path, json.dumps(value, allow_nan=False).encode() + b'\n')


class RangeStore(net.Store):
    """Charge streamed ranges before sending them and reject full responses unread."""

    def __init__(self, root, disk):
        super().__init__(root, DOWNLOAD_CAP)
        self.disk = disk
        self.identities = {}

    def _range(self, url, start, end):
        count = end - start
        self.disk.check()
        self.charge(count)
        headers = {'Range': f'bytes={start}-{end - 1}'}
        request = self.session.prepare_request(requests.Request('GET', url, headers=headers))
        settings = self.session.merge_environment_settings(request.url, {}, True, None, None)
        # Bypass Session's redirect handling, which can drain a redirect body even
        # when allow_redirects=False. The adapter leaves every body unread.
        with self.session.get_adapter(request.url).send(request, timeout=(15, 90), **settings) as response:
            match = CONTENT_RANGE.fullmatch(response.headers.get('Content-Range', ''))
            if response.status_code != 206 or not match:
                raise IOError(f'{url}: expected HTTP 206 for {headers["Range"]}, got {response.status_code}')
            first, last, total = map(int, match.groups())
            if ((first, last) != (start, end - 1) or total < end
                    or response.headers.get('Content-Length') != str(count)
                    or 'Transfer-Encoding' in response.headers
                    or response.headers.get('Content-Encoding', 'identity').lower() != 'identity'
                    or (url.startswith(ASSETS + '/') and start == 0 and end == total)):
                raise IOError(f'{url}: invalid response for {headers["Range"]}: {match[0]}')
            identity = (total, response.headers.get('ETag'))
            if url in self.identities and identity != self.identities[url]:
                raise IOError(f'{url}: object size or ETag changed during range reads')
            try:
                data = response.raw.read(count, decode_content=False)
            except HTTPError as error:
                raise IOError(f'{url}: read failed for {headers["Range"]}: {error}') from error
            if len(data) != count:
                raise IOError(f'{url}: short read for {headers["Range"]}: {len(data)} != {count}')
        self.identities[url] = identity
        return data

    def size_of(self, url):
        if url not in self.identities:
            self._range(url, 0, 1)
        return self.identities[url][0]

    def get_range(self, url, start, end):
        total = self.size_of(url)
        if not 0 <= start < end <= total:
            raise ValueError(f'{url}: invalid byte range [{start}, {end}) for size {total}')
        if url.startswith(ASSETS + '/') and (start, end) == (0, total):
            raise IOError(f'{url}: refusing a whole-archive range')
        return self._range(url, start, end)


class ExactRangeFile(net.RangeFile):
    """The ZIP reader's exact spans, without RangeFile's block read-ahead."""

    def read(self, n=-1):
        if self.pos < 0:
            raise OSError('negative ZIP seek')
        remaining = self.size - self.pos
        count = remaining if n < 0 else min(n, remaining)
        if count <= 0:
            return b''
        data = self.store.get_range(self.url, self.pos, self.pos + count)
        self.pos += count
        return data


class SceneZip(net.RemoteZip):
    def __init__(self, store, url):                      # net.RemoteZip builds its own block-reading file: replace it
        self.url, self.store = url, store
        self.f = ExactRangeFile(store, url)
        self.z = zipfile.ZipFile(self.f)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def metadata(store, disk, relative_url):
    url = f'{METADATA}/{relative_url}'
    path = store.root / 'metadata' / REVISION / relative_url.rsplit('/', 1)[1]
    if path.exists():
        data = path.read_bytes()
    else:
        size = store.size_of(url)
        if not 1 < size <= METADATA_CAP:
            raise ValueError(f'{url}: unexpected metadata size {size}')
        disk.check(size)
        data = store.get_range(url, 0, size)
        store.record(url=url, dest=str(path.relative_to(store.root)), bytes=len(data), sha256=sha256(data))
        disk.write(path, data)
    return csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline=''))


def train_frames(rows):
    """Public train IDs only, with the official scene firewall checked."""
    splits, frames = {}, defaultdict(set)
    for row in rows:
        if row['included_in_public_release'] != 'True':
            continue
        scene, split = row['scene_name'], row['split_partition_name']
        if splits.setdefault(scene, split) != split:
            raise ValueError(f'{scene}: more than one official split')
        if split != 'train':
            continue
        camera, frame = row['camera_name'], int(row['frame_id'])
        if not (re.fullmatch(r'ai_\d{3}_\d{3}', scene)
                and re.fullmatch(r'cam_\d{2}', camera) and 0 <= frame <= 9999):
            raise ValueError(f'unexpected Hypersim ID: {scene}/{camera}/{frame}')
        frames[scene].add((camera, frame))
    return frames


def camera_matrix(projection, width, height):
    """Derive a conventional pixel-centre K in (right, down, forward) coordinates."""
    if projection.shape != (4, 4) or not np.isfinite(projection).all():
        raise ValueError('missing or nonfinite projection')
    # Drop clip-z: only clip-x, clip-y and the perspective divisor affect the raster.
    screen = projection[[0, 1, 3]]
    if screen[2, 2] >= 0:
        raise ValueError('projection does not look along negative camera z')
    screen = screen / -screen[2, 2]
    if not np.allclose(screen[:, 3], 0, atol=1e-10, rtol=0):
        raise ValueError('projection does not share a single optical centre')
    ndc_from_cv = screen[:, :3] @ np.diag([1, -1, -1])
    if not np.allclose(ndc_from_cv[2], [0, 0, 1], atol=1e-10, rtol=0):
        raise ValueError('tilt-shift projection divides by a direction other than camera z')
    if not np.allclose(ndc_from_cv[[0, 1], [1, 0]], 0, atol=1e-10, rtol=0):
        raise ValueError('projection has skew or crossed image axes')
    # The raycasting notebook samples NDC at pixel centres inside [-1, 1].
    pixel_from_ndc = np.array([[width / 2, 0, (width - 1) / 2],
                               [0, -height / 2, (height - 1) / 2], [0, 0, 1]])
    K = pixel_from_ndc @ ndc_from_cv
    K[2] = [0, 0, 1]
    K[0, 1] = K[1, 0] = 0
    if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError('projection has invalid focal lengths')
    return K


def calibration(row):
    if row is None:
        raise ValueError('missing camera metadata')
    width, height = (float(row[f'settings_output_img_{axis}']) for axis in ('width', 'height'))
    if not (width.is_integer() and height.is_integer() and min(width, height) >= 4):
        raise ValueError('invalid native dimensions')
    if (float(row['camera_physical_distortion'] or 0) or row['camera_physical_lens_file']
            or float(row['settings_camera_type']) != 0):
        raise ValueError('nonstandard or distorted lens')
    projection = np.array([[float(row[f'M_proj_{i}{j}']) for j in range(4)] for i in range(4)])
    rays = np.array([[float(row[f'M_cam_from_uv_{i}{j}']) for j in range(3)] for i in range(3)])
    K = camera_matrix(projection, width, height)
    # Apple's matching ray map must invert the raster projection up to a positive scale.
    check = projection[[0, 1, 3], :3] @ rays
    if check[2, 2] <= 0 or not np.allclose(check / check[2, 2], np.eye(3), atol=1e-8, rtol=0):
        raise ValueError('released projection and ray map disagree')
    return int(width), int(height), K


def z_per_metre(K, width, height):
    """Forward component of unit rays at the native pixel centres."""
    x = (np.arange(width) - K[0, 2]) / K[0, 0]
    y = (np.arange(height) - K[1, 2]) / K[1, 1]
    return 1 / np.sqrt(1 + x[None, :] ** 2 + y[:, None] ** 2)


def distance_to_mm(distance, z_scale):
    z = np.asarray(distance, dtype=np.float64) * z_scale
    valid = np.isfinite(z) & (z >= 0.1) & (z <= 20)
    depth = np.zeros(z.shape, np.uint16)
    depth[valid] = np.rint(z[valid] * 1000).astype(np.uint16)
    return depth


def vga_grid(width, height, K):
    """Common centred crop, native depth samples and output pixel-centre K."""
    size = min(width // 4, height // 3)
    cw, ch = 4 * size, 3 * size
    x, y = (width - cw) // 2, (height - ch) // 2
    sx, sy = W / cw, H / ch
    transform = np.array([[sx, 0, sx * (0.5 - x) - 0.5],
                          [0, sy, sy * (0.5 - y) - 0.5], [0, 0, 1]])
    # floor((pixel + 0.5) / scale) selects the nearest native centre; ties go right/down.
    ys = y + (2 * np.arange(H) + 1) * ch // (2 * H)
    xs = x + (2 * np.arange(W) + 1) * cw // (2 * W)
    return (slice(y, y + ch), slice(x, x + cw)), np.ix_(ys, xs), transform @ K


def member_names(scene, camera, frame):
    base = f'{scene}/images/scene_{camera}'
    return (f'{base}_final_preview/frame.{frame:04d}.tonemap.jpg',
            f'{base}_geometry_hdf5/frame.{frame:04d}.depth_meters.hdf5')


def select_frames(scene, pairs, archive):
    # RemoteZip.z is a ZipFile: infolist() is its real central-directory API.
    seen, usable = set(), set()
    for info in archive.infolist():
        if info.filename in seen:
            raise zipfile.BadZipFile(f'duplicate member: {info.filename}')
        seen.add(info.filename)
        if not info.is_dir() and info.file_size:
            usable.add(info.filename)
    eligible = [pair for pair in sorted(pairs) if all(n in usable for n in member_names(scene, *pair))]
    if len(eligible) < PER_SCENE:
        return []
    return [list(eligible[(2 * i + 1) * len(eligible) // (2 * PER_SCENE)]) for i in range(PER_SCENE)]


def read_member(remote, name):
    info = remote.z.getinfo(name)
    before = remote.store.state['bytes']
    data = remote.read(name)  # ZipFile.read checks the local header and CRC; RemoteZip records provenance.
    if len(data) != info.file_size:
        raise zipfile.BadZipFile(f'{name}: wrong uncompressed size')
    return data, {'member': name, 'sha256': sha256(data), 'bytes': len(data),
                  'compressed_bytes': info.compress_size, 'range_bytes': remote.store.state['bytes'] - before}


def frame_paths(scene, camera, frame):
    prefix = f'frames/{scene}/{camera}/{frame:04d}'
    return f'{prefix}_rgb.jpg', f'{prefix}_d.png', f'{prefix}.json'


def cached_frame(root, scene, camera, frame):
    image, depth, checkpoint = frame_paths(scene, camera, frame)
    path = root / checkpoint
    if not path.is_file():
        return None
    row = json.loads(path.read_text())
    if row['id'] != f'{scene}/{camera}/{frame:04d}' or (row['image'], row['depth']) != (image, depth):
        raise ValueError(f'{path}: checkpoint does not match its frame')
    for key in ('image', 'depth'):
        output = root / row[key]
        if (not output.is_file() or output.stat().st_size != row['prepared'][key]['bytes']
                or net.sha256_file(output) != row['prepared'][key]['sha256']):
            return None
    return row


def prepare_frame(remote, disk, h5py, scene, pair, grid, z_scale):
    import cv2

    camera, frame = pair
    rgb_member, depth_member = member_names(scene, camera, frame)
    rgb_bytes, rgb_source = read_member(remote, rgb_member)
    depth_bytes, depth_source = read_member(remote, depth_member)
    rgb = cv2.imdecode(np.frombuffer(rgb_bytes, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    with h5py.File(io.BytesIO(depth_bytes), 'r') as file:
        dataset = file['dataset']
        if dataset.shape != z_scale.shape or dataset.dtype.kind != 'f':
            raise ValueError(f'{depth_member}: unexpected depth layout {dataset.shape} {dataset.dtype}')
        distance = dataset[...]
    if rgb is None or rgb.shape != (*distance.shape, 3):
        raise ValueError(f'{rgb_member}: RGB is not on the native depth grid {distance.shape}')

    crop, sample, K = grid
    depth = distance_to_mm(distance[sample], z_scale[sample])
    valid = float(np.count_nonzero(depth)) / depth.size
    if not valid:
        raise ValueError(f'{depth_member}: no valid planar depth in the VGA crop')
    rgb = cv2.resize(rgb[crop], (W, H), interpolation=cv2.INTER_CUBIC)
    ok_rgb, jpg = cv2.imencode('.jpg', rgb, [cv2.IMWRITE_JPEG_QUALITY, 95])
    ok_depth, png = cv2.imencode('.png', depth)
    if not ok_rgb or not ok_depth:
        raise IOError(f'{scene}/{camera}/{frame:04d}: image encoding failed')

    image, depth_name, checkpoint = frame_paths(scene, camera, frame)
    row = {'id': f'{scene}/{camera}/{frame:04d}', 'split': 'train', 'group': scene,
           'video': f'{scene}/{camera}', 'sky': None, 'gt': 'hypersim', 'sharp': True,
           'image': image, 'depth': depth_name, 'K': np.round(K, 5).tolist(), 'E': None,
           'valid': round(valid, 4), 'url': remote.url,
           'sources': {'image': rgb_source, 'depth': depth_source}, 'prepared': {}}
    for key, data in (('image', jpg.tobytes()), ('depth', png.tobytes())):
        disk.write(disk.root / row[key], data)
        row['prepared'][key] = {'bytes': len(data), 'sha256': sha256(data)}
    disk.write_json(disk.root / checkpoint, row)
    return row


def fetch_scene(store, disk, h5py, scene, pairs, width, height, K):
    path = store.root / 'selection' / f'{scene}.json'
    plan = json.loads(path.read_text()) if path.exists() else None
    url = f'{ASSETS}/{scene}.zip'
    if plan is not None:
        if plan['url'] != url:
            raise ValueError(f'{path}: archive URL changed')
        if not plan['frames']:
            return []
        selected = {tuple(pair) for pair in plan['frames']}
        if len(plan['frames']) != PER_SCENE or len(selected) != PER_SCENE or not selected <= pairs:
            raise ValueError(f'{path}: selection no longer matches the public train IDs')
        cached = [cached_frame(store.root, scene, *pair) for pair in plan['frames']]
        if all(row is not None for row in cached):
            return cached

    disk.refresh()
    before = store.state['bytes']
    remote = SceneZip(store, url)
    with remote.z:
        identity = list(store.identities[url])
        if plan is None:
            plan = {'url': url, 'identity': identity, 'frames': select_frames(scene, pairs, remote.z),
                    'directory_range_bytes': store.state['bytes'] - before}
            disk.write_json(path, plan)
            cached = [None] * len(plan['frames'])
        elif plan['identity'] != identity:
            raise IOError(f'{scene}: archive size or ETag changed since selection')
        if not plan['frames']:
            return []
        grid = vga_grid(width, height, K)
        z_scale = z_per_metre(K, width, height)
        return [row if row is not None else prepare_frame(remote, disk, h5py, scene, pair, grid, z_scale)
                for pair, row in zip(plan['frames'], cached)]


def run(working_root, other_bytes, limit, h5py):
    root = working_root / 'hypersim_vga'
    if root.is_symlink():
        raise ValueError(f'{root}: use a working root with a local hypersim_vga directory')
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        disk = DiskBudget(root, working_root, other_bytes)
        disk.refresh()
        store = RangeStore(root, disk)
        with store.session:
            frames = train_frames(metadata(store, disk, SPLIT))
            cameras = {}
            for row in metadata(store, disk, CAMERAS):
                scene = row['scene_name']
                if scene in cameras:
                    raise ValueError(f'duplicate camera calibration for {scene}')
                cameras[scene] = row
            manifest, count = [], 0
            for scene in net.deterministic_pick(frames, str, len(frames), SCENE_SALT):
                if len(frames[scene]) < PER_SCENE:
                    continue
                try:
                    width, height, K = calibration(cameras.get(scene))
                except (ValueError, KeyError) as error:
                    print(f'{scene}: excluded ({error})', flush=True)
                    continue
                rows = fetch_scene(store, disk, h5py, scene, frames[scene], width, height, K)
                if not rows:
                    print(f'{scene}: excluded (fewer than {PER_SCENE} public RGB/depth pairs)', flush=True)
                    continue
                if count >= SCENES - DEV_SCENES:
                    rows = [{**row, 'split': 'dev'} for row in rows]
                manifest.extend(rows)
                count += 1
                print(f'{count}/{limit} scenes, {len(manifest)} frames, {store.state["bytes"]:,} bytes charged', flush=True)
                if count == limit:
                    break
            if count != limit or len(manifest) != limit * PER_SCENE:
                raise RuntimeError(f'expected {limit} scenes of {PER_SCENE} frames; found {count} scenes and {len(manifest)} frames')
            name = 'frames.jsonl' if limit == SCENES else f'frames.trial-{limit}.jsonl'
            disk.refresh()
            disk.write(root / name, ''.join(json.dumps(row, allow_nan=False) + '\n' for row in manifest).encode())
            print(root / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', type=int, default=SCENES, metavar='N',
                        help=f'prepare the first N eligible scenes (1–{SCENES}; default {SCENES})')
    parser.add_argument('--working-root', type=Path, default=SCRATCH,
                        help='inventory this working tree and write its hypersim_vga/ subdirectory')
    parser.add_argument('--other-bytes', type=int, default=0,
                        help='peak campaign bytes stored outside the inventoried working root')
    args = parser.parse_args(argv)
    if not 1 <= args.scenes <= SCENES or args.other_bytes < 0:
        parser.error(f'--scenes must be in [1, {SCENES}] and --other-bytes must be nonnegative')
    try:
        import h5py
    except ImportError:
        parser.exit(1, 'Hypersim needs h5py to decode depth; install it with python -m pip install h5py\n')
    try:
        run(args.working_root.resolve(), args.other_bytes, args.scenes, h5py)
    except (OSError, RuntimeError, ValueError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(1, f'Hypersim: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
