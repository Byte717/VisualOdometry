"""Prepare independent pinhole inputs and axial labels from measured panoramas."""

import argparse
from collections import defaultdict
import io
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np
import pyarrow.parquet as pq

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.stream import SelectiveStore
from research_reset.prep.net import RangeFile, sha256_file


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended' / 'E022'
REVISION = 'cecf270f8b9b1b6cb620a3769adf61ae81c56d66'
BASE = f'https://huggingface.co/datasets/prs-eth/ZuriPano/resolve/{REVISION}/data/'
SIZES = (117_373_717, 121_249_103, 111_356_327, 109_288_848, 113_079_454)
SIDE = 576
YAWS = (0, 90, 180, 270)


class BoundedParquet(io.RawIOBase):
    def __init__(self, store, url, expected):
        self.ranges = RangeFile(store, url)
        if self.ranges.size != expected:
            raise OSError(f'Parquet object size differs from pinned index: {url}')

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.ranges.tell()

    def seek(self, offset, whence=io.SEEK_SET):
        self.ranges.seek(offset, whence)
        return self.ranges.tell()

    def read(self, size=-1):
        left = self.ranges.size - self.tell()
        size = left if size < 0 else min(size, left)
        data = bytearray()
        while len(data) < size:
            data.extend(self.ranges.read(min(size-len(data), 8_388_608)))
        return bytes(data)


def projection_maps(shape, side, yaw):
    y, x = np.indices((side, side), dtype=np.float64)
    x = 2*(x+.5)/side - 1
    y = 2*(y+.5)/side - 1
    radians = math.radians(yaw)
    wx = math.cos(radians)*x + math.sin(radians)
    wz = math.cos(radians) - math.sin(radians)*x
    longitude = np.arctan2(wx, wz)
    latitude_down = np.arctan2(y, np.hypot(wx, wz))
    sx = (longitude/(2*math.pi) + .5)*shape[1] - .5
    sy = (latitude_down/math.pi + .5)*shape[0] - .5
    cosine_to_camera = 1/np.sqrt(1+x*x+y*y)
    return sx.astype(np.float32), sy.astype(np.float32), cosine_to_camera.astype(np.float32)


def crop(image, radial, mask, yaw, side=SIDE):
    map_x, map_y, cosine = projection_maps(radial.shape, side, yaw)
    rgb = cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    ranges = cv2.remap(radial, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP)
    valid = (cv2.remap(mask, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP) == 255)
    valid &= (ranges > 0) & (ranges < 65535)
    metres = ranges.astype(np.float32) * (200./65535.)
    axial = np.where(valid, metres * cosine, np.nan)
    return rgb, axial, valid, cosine


def open_shard(store, index):
    url = BASE + f'test-{index:05}-of-00005.parquet'
    return pq.ParquetFile(BoundedParquet(store, url, SIZES[index]), pre_buffer=False)


def freeze_ids(store, dest):
    if dest.exists():
        return json.loads(dest.read_text())
    locations = defaultdict(list)
    for shard in range(len(SIZES)):
        with open_shard(store, shard) as archive:
            for group in range(archive.num_row_groups):
                ids = archive.read_row_group(group, columns=['id'], use_threads=False)['id'].to_pylist()
                for offset, key in enumerate(ids):
                    match = re.fullmatch(r'(.+?)\s*-\s*s(\d+)', key, re.IGNORECASE)
                    if not match:
                        raise ValueError(f'Unexpected location/scan key: {key}')
                    locations[match[1].strip()].append(dict(id=key, shard=shard, group=group, row=offset))
    if len(locations) != 11 or sum(map(len, locations.values())) != 100:
        raise ValueError(f'Publisher ID index differs from the stated 11 location groups and 100 scans: {list(locations)}')
    ordered = sorted(locations)
    samples = [dict(sorted(locations[name], key=lambda s:s['id'])[0], location=name,
                    role='audit_only' if name == ordered[0] else 'confirmation') for name in ordered]
    manifest = dict(revision=REVISION, samples=samples,
                    site_counts={k: len(locations[k]) for k in ordered}, id_only_transfer_bytes=store.state['bytes'])
    save(dest, manifest)
    return manifest


def decode(row, name, flags):
    value = row[name]
    array = cv2.imdecode(np.frombuffer(value['bytes'], np.uint8), flags)
    if array is None:
        raise ValueError(f'Invalid {name} PNG/JPEG in publisher row')
    return cv2.cvtColor(array, cv2.COLOR_BGR2RGB) if name == 'rgb' else array


def stage_row(row, record):
    rgb = decode(row, 'rgb', cv2.IMREAD_COLOR)
    radial, mask = (decode(row, key, cv2.IMREAD_UNCHANGED) for key in ('depth', 'mask'))
    if rgb.shape != (2048, 4096, 3) or radial.shape != rgb.shape[:2] or mask.shape != radial.shape:
        raise ValueError('RGB, 16-bit radial depth, and mask raster must match documented panorama dimensions')
    if radial.dtype != np.uint16 or mask.dtype != np.uint8 or not np.isin(mask, [0, 255]).all():
        raise ValueError('Publisher range or confidence raster did not match the expected type')
    cameras = []
    for yaw in YAWS:
        image, z, valid, cosine = crop(rgb, radial, mask, yaw)
        out = SCRATCH / f'view_{record["shard"]}_{record["group"]}_{record["row"]}_{yaw:03}.npz'
        progress = out.with_suffix('.part')
        with progress.open('wb') as file:
            np.savez_compressed(file, rgb=image, z=z, intrinsics=np.array(
                [[.5, 0., .5], [0., .5, .5], [0., 0., 1.]], dtype=np.float32))
        progress.replace(out)
        cameras.append(dict(yaw=yaw, path=str(out), bytes=out.stat().st_size, sha256=sha256_file(out),
                            valid_pixels=int(valid.sum()), pixels=valid.size,
                            range_as_axial_abs_rel=float(np.mean(1./cosine[valid] - 1.)) if valid.any() else None,
                            label_quantiles_m=np.quantile(z[valid], [.05, .5, .95]).tolist() if valid.any() else None))
    return dict(record, views=cameras, stage_status='eligible' if all(c['valid_pixels'] >= 1000 for c in cameras)
                else 'insufficient_reliable_depth')


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    args = parser.parse_args(argv[1:])
    cv2.setNumThreads(1)
    out = HERE / 'experiments' / 'E022'
    if (out / 'done.json').exists():
        raise FileExistsError('E022 is already complete')
    store = SelectiveStore(SCRATCH, 800_000_000)
    manifest = freeze_ids(store, out / 'enrollment.json')
    groups = defaultdict(list)
    for sample in manifest['samples']:
        groups[sample['shard'], sample['group']].append(sample)
    prepared = []
    for shard, group in groups:
        with open_shard(store, shard) as archive:
            values = archive.read_row_group(group, columns=['id', 'rgb', 'depth', 'mask'], use_threads=False)
            for sample in groups[shard, group]:
                row = values.slice(sample['row'], 1).to_pylist()[0]
                if row['id'] != sample['id']:
                    raise ValueError('Sharded row differs from the frozen ID selection')
                if sum(p.stat().st_size for p in SCRATCH.glob('*.npz')) + 15_000_000 > 300_000_000:
                    raise OSError('E022 retained crop ceiling reached')
                try:
                    prepared.append(stage_row(row, sample))
                except ValueError as error:
                    prepared.append(dict(sample, stage_status='codec_failure', reason=str(error)))
                print(f'{sample["id"]}: {prepared[-1]["stage_status"]}', flush=True)
                save(out / 'progress.json', prepared)
    save(out / 'done.json', dict(status='complete', source_sha256=sha256_file(args.snapshot),
                                 revision=REVISION, code_identity=code_identity(), charged_bytes=store.state['bytes'],
                                 model_outputs=0, scans=prepared))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
