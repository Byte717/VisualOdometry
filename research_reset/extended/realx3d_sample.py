"""Decode the predeclared RealX3D audit pair within a strict range budget."""

from pathlib import PurePosixPath
import shutil

import cv2
import numpy as np

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.stream import SelectiveStore
from research_reset.prep.net import sha256_file
from .realx3d_probe import BASE, HERE, PREFIX, REVISION, SCRATCH, SIZES, members


STEM = 'Ujikintoki'
TARGETS = (f'{STEM}/train/0001.JPG', f'{STEM}/val/0001.JPG')
DEPTH = f'{STEM}/depth/0001.png'


def seek_members(store, name, url, total, limit, wanted):
    path = SCRATCH / f'{name}.prefix'
    if not path.exists():
        if store.size_of(url) != total:
            raise ValueError('Archive size differs from the public index')
        previous = SCRATCH / f'{name.removeprefix("pair_")}.prefix'
        if previous.is_file():
            shutil.copyfile(previous, path)
    have = path.stat().st_size if path.exists() else 0
    matches = {}
    while True:
        if have:
            data, found = members(path.read_bytes(), 128 * 1024**2)
            matches = {key: [p for p in found if p.endswith('/' + key) or p == key] for key in wanted}
            if any(len(v) > 1 for v in matches.values()):
                raise ValueError(f'Ambiguous archived name: {matches}')
            if all(matches.values()) or have >= limit:
                break
        end = min(have + PREFIX, limit)
        block = store.get_range(url, have, end)
        with path.open('ab') as f:
            f.write(block)
        have = end
    evidence = dict(url=url, archive_bytes=total, prefix_bytes=have, prefix_sha256=sha256_file(path),
                    indexed_members=len(found), chosen=matches, entries=list(found)[:8])
    blobs = {key: data[start:end] for key, values in matches.items() for file in values
             for start, end in (found[file],)}
    return evidence, blobs


def decode_rgb(blob):
    value = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if value is None:
        raise ValueError('Failed to decode complete RGB member')
    gray = cv2.cvtColor(value, cv2.COLOR_BGR2GRAY)
    return value, dict(shape=list(value.shape), mean_gray=float(gray.mean()),
                       laplacian_variance=float(cv2.Laplacian(gray, cv2.CV_32F).var()))


def main(argc: int, *argv: str) -> int:
    store = SelectiveStore(SCRATCH, 60_000_000)
    evidence, images, rgb = {}, {}, {}
    for level, total in SIZES.items():
        evidence[level], assets = seek_members(store, f'pair_{level}', BASE + f'data4_defocus_{level}.tar.gz',
                                              total, 5 * PREFIX, TARGETS)
        images[level], rgb[level] = {}, {}
        for path, blob in assets.items():
            images[level][path], rgb[level][path] = decode_rgb(blob)
    url = BASE.replace('data_4/', 'pointclouds/') + STEM + '.tar.gz'
    evidence['geometry'], depth_parts = seek_members(store, 'pair_geometry', url, 256_257_709, 3 * PREFIX, (DEPTH,))
    depth = None
    if DEPTH in depth_parts:
        z = cv2.imdecode(np.frombuffer(depth_parts[DEPTH], np.uint8), cv2.IMREAD_UNCHANGED)
        if z is None or z.ndim != 2 or z.dtype != np.uint16 or not z.any():
            raise ValueError('Unexpected depth PNG type or support')
        depth = dict(shape=list(z.shape), valid_pixels=int(np.count_nonzero(z)), dtype=str(z.dtype),
                     declared_depth_m_quantiles=(np.quantile(z[z > 0], [.05, .5, .95]) / 1000.).tolist())

    compare = {}
    for p in sorted(set(images['mild']) & set(images['strong'])):
        a, b = (images[level][p] for level in ('mild', 'strong'))
        if a.shape != b.shape:
            raise ValueError('Corresponding exports have different image grids')
        compare[p] = dict(equal_pixels=bool(np.array_equal(a, b)),
                          average_absolute_rgb_difference=float(abs(a.astype(np.int16) - b).mean()))
    result = dict(status='complete', role='audit_only', source_revision=REVISION, code_identity=code_identity(),
                  script_sha256=sha256_file(HERE / 'realx3d_sample.py'), scene=STEM,
                  cumulative_realx3d_bytes=store.state['bytes'], archives=evidence, rgb=rgb,
                  rgb_comparison=compare, depth=depth)
    save(HERE / 'experiments' / 'E008' / 'audit.json', result)
    print(result, flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
