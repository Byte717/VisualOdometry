"""Stage only the frozen RealX3D confirmation members, without model access."""

import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time

import cv2
import numpy as np

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.stream import SelectiveStore
from research_reset.prep.net import sha256_file
from .realx3d_geometry import SPARSE, registration
from .realx3d_probe import BASE, HERE, REVISION, SCRATCH, SIZES


ROOMS = {
    'Chocolate': 321_459_511,
    'Cupcake': 414_927_725,
    'GearWorks': 252_147_793,
    'Laboratory': 407_401_735,
    'Limon': 206_431_339,
    'MilkCookie': 338_337_352,
    'Popcorn': 349_765_399,
}
JPEG = 'train/0001.JPG'
DEPTH = 'depth/0001.png'
CAMERA = 'transforms_train.json'
SPARSE_REL = tuple('/'.join(PurePosixPath(path).parts[1:]) for path in SPARSE)
WORK = SCRATCH.parent / 'E019'
TRANSFER_CAP = 2_120_000_000
STORAGE_CAP = 3_000_000_000
FILE_LIMIT = 48 * 1024**2
DEPTH_PREFIX_CAP = 64 * 1024**2
SOURCE_LIMIT = sum(SIZES.values()) + len(ROOMS) * DEPTH_PREFIX_CAP


class PrefixReader:
    """Append verified HTTP ranges to a local file and replay cached bytes on restart."""

    def __init__(self, store, source, path, length, cap, deadline):
        self.store, self.source, self.path = store, source, path
        self.deadline, self.limit = deadline, min(length, cap)
        self.handle = path.open('r+b' if path.exists() else 'w+b')
        self.retained = path.stat().st_size
        self.position = 0

    def read(self, length):
        if time.monotonic() > self.deadline:
            raise TimeoutError('Reached E019 transfer time ceiling')
        needed = min(self.position + length, self.limit)
        if needed > self.retained:
            end = min(self.retained + 8 * 1024**2, self.limit)
            while needed > end:
                end += min(8 * 1024**2, self.limit - end)
            while self.retained < end:
                next_end = min(self.retained + 8 * 1024**2, end)
                block = self.store.get_range(self.source, self.retained, next_end)
                self.handle.seek(self.retained)
                self.handle.write(block)
                self.handle.flush()
                self.retained = next_end
        self.handle.seek(self.position)
        data = self.handle.read(needed - self.position)
        self.position += len(data)
        return data


def extracted_bytes():
    return sum(p.stat().st_size for p in (WORK / 'members').rglob('*') if p.is_file())


def extract(store, url, prefix, total, cap, targets, deadline):
    """Select members by explicit last-three-component paths, never extract arbitrary filenames."""
    found = {key for key, path in targets.items() if path.is_file() and 0 < path.stat().st_size <= FILE_LIMIT}
    if found == set(targets):
        return sorted(found)
    if store.size_of(url) != total:
        raise OSError(f'Size changed in pinned release: {url}')
    reader = PrefixReader(store, url, prefix, total, cap, deadline)
    try:
        with tarfile.open(fileobj=reader, mode='r|gz', bufsize=1 << 20) as archive:
            for item in archive:
                name = PurePosixPath(item.name)
                if name.is_absolute() or '..' in name.parts:
                    raise ValueError(f'Unexpected path in official archive: {item.name}')
                keys = [key for key in targets if item.name == key or item.name.endswith('/' + key)]
                if not keys or keys[0] in found:
                    continue
                key = keys[0]
                if len(keys) != 1 or not item.isfile() or not 0 < item.size <= FILE_LIMIT:
                    raise ValueError(f'Unexpected target member: {item.name}')
                if SOURCE_LIMIT + extracted_bytes() + item.size > STORAGE_CAP:
                    raise OSError('E019 extracted data would exceed the staging ceiling')
                dest = targets[key]
                dest.parent.mkdir(parents=True, exist_ok=True)
                pending = dest.with_suffix(dest.suffix + '.part')
                source = archive.extractfile(item)
                with pending.open('wb') as output:
                    shutil.copyfileobj(source, output, length=1 << 20)
                if pending.stat().st_size != item.size:
                    raise OSError(f'Truncated selected member {item.name}')
                pending.replace(dest)
                store.record(url=url, member=item.name, dest=str(dest), bytes=item.size, sha256=sha256_file(dest))
                found.add(key)
                print(f'Extracted {key}; charged={store.state["bytes"]:,}', flush=True)
                if found == set(targets):
                    break
    except (tarfile.ReadError, EOFError):
        if reader.retained != reader.limit or reader.limit == total:
            raise
    finally:
        reader.handle.close()
    return sorted(found)


def room_eligibility(room):
    root = WORK / 'members' / room
    depth_file = root / DEPTH
    depth = cv2.imread(str(depth_file), cv2.IMREAD_UNCHANGED) if depth_file.is_file() else None
    if depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
        return dict(eligible=False, reason='missing or invalid uint16 depth raster')
    audits, cameras, retained = {}, {}, {DEPTH: sha256_file(depth_file)}
    for level in SIZES:
        folder = root / level
        names = (CAMERA, JPEG, *SPARSE_REL)
        missing = [name for name in names if not (folder / name).is_file()]
        if missing:
            return dict(eligible=False, reason=f'{level} missing {missing}')
        image = cv2.imread(str(folder / JPEG))
        meta = json.loads((folder / CAMERA).read_text())
        frames = [f for f in meta['frames'] if f['file_path'].lower().endswith(JPEG.lower())]
        if image is None or image.shape[:2] != (int(meta['h']), int(meta['w'])) or len(frames) != 1:
            return dict(eligible=False, reason=f'{level} JPEG and pose do not match the manifest')
        cameras[level] = dict(pose=frames[0]['transform_matrix'],
                              intrinsics=[meta[key] for key in ('fl_x', 'fl_y', 'cx', 'cy')])
        try:
            audits[level] = registration({key: (folder / rel).read_bytes() for key, rel in zip(SPARSE, SPARSE_REL)},
                                         depth, image.shape)
        except ValueError as exc:
            return dict(eligible=False, reason=f'{level} {exc}')
        retained.update({f'{level}/{name}': sha256_file(folder / name) for name in names})
    valid = cameras['mild'] == cameras['strong'] and all(
        a['reprojection_median_px'] < 1 and a['axial']['abs_rel_median'] <= .01 for a in audits.values())
    return dict(eligible=valid, valid_depth_pixels=int(np.count_nonzero(depth)), grid=list(depth.shape),
                matched_cameras=cameras['mild'] == cameras['strong'], registration=audits, retained=retained)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    args = parser.parse_args(argv[1:])
    cv2.setNumThreads(1)
    out = HERE / 'experiments' / 'E019'
    if (out / 'done.json').exists():
        raise FileExistsError('E019 is already complete')
    WORK.mkdir(parents=True, exist_ok=True)
    prior = json.loads((HERE / 'experiments' / 'E018' / 'audit.json').read_text())
    if shutil.disk_usage(WORK).free < STORAGE_CAP + 20_000_000_000:
        raise OSError('Not enough scratch headroom to stage E019')
    if SOURCE_LIMIT + extracted_bytes() > STORAGE_CAP:
        raise OSError('E019 compressed prefix and extracted-byte budget exhausted')
    deadline = time.monotonic() + 1800
    store = SelectiveStore(WORK, TRANSFER_CAP)
    results = dict(role='confirmation_preparation_only', source_revision=REVISION, code_identity=code_identity(),
                   source_sha256=sha256_file(args.snapshot), rooms={}, local_files={}, model_outputs=0)
    for level, size in SIZES.items():
        source_prefix = SCRATCH / f'pair_{level}.prefix'
        prefix = WORK / f'{level}.prefix'
        if not prefix.exists():
            if sha256_file(source_prefix) != prior['conditions'][level]['prefix_sha256']:
                raise ValueError(f'Preserved E018 prefix identity changed: {source_prefix}')
            shutil.copyfile(source_prefix, prefix)
        targets = {f'{room}/{member}': WORK / 'members' / room / level / member
                   for room in ROOMS for member in (CAMERA, JPEG, *SPARSE_REL)}
        results['local_files'][level] = extract(store, BASE + f'data4_defocus_{level}.tar.gz', prefix,
                                              size, size, targets, deadline)
        save(out / 'progress.json', dict(results, charged_bytes=store.state['bytes']))
    for room, size in ROOMS.items():
        source = BASE.replace('data_4/', 'pointclouds/') + f'{room}.tar.gz'
        targets = {f'{room}/{DEPTH}': WORK / 'members' / room / DEPTH}
        extract(store, source, WORK / f'{room}_depth.prefix', size, DEPTH_PREFIX_CAP, targets, deadline)
        results['rooms'][room] = room_eligibility(room)
        print(f'{room}: eligibility {results["rooms"][room]["eligible"]}', flush=True)
        save(out / 'progress.json', dict(results, charged_bytes=store.state['bytes']))
    save(out / 'done.json', dict(results, charged_bytes=store.state['bytes'],
                                 eligible_rooms=sum(room['eligible'] for room in results['rooms'].values())))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
