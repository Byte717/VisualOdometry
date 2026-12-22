"""Build a scene-grouped Booster panel from the public balanced stereo release."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from research_reset.prep.net import RemoteZip, deterministic_pick, sha256_file
from research_reset.training.moge_format import normalized_intrinsics
from .probe import BOOSTER, HERE, SCRATCH, save, scratch_headroom
from .stream import SelectiveStore, copy_member, read_member

CAP = 1_360_000_000
MEMBER_LIMIT = 64_000_000
AUDIT_SCENE = 'Bathroom'


def panel_plan(index):
    members = {name: (compressed, expanded) for name, compressed, expanded in index}
    prefix = 'train/balanced/'
    grouped = defaultdict(list)
    for name in sorted(members):
        if name.startswith(prefix) and name.endswith('/disp_00.npy'):
            scene = name.split('/')[2]
            group = re.sub(r'\d+$', '', scene).lower()
            if group == AUDIT_SCENE.lower():
                continue
            base = prefix + scene + '/'
            paths = dict(rgb=base + 'camera_00/im0.png', disparity=name,
                         calib=base + 'calib_00-02.xml', material=base + 'mask_cat.png')
            if any(p not in members or max(members[p]) > MEMBER_LIMIT for p in paths.values()):
                raise ValueError(f'Booster member missing or oversized: {scene}')
            grouped[group].append(dict(scene=scene, group=group, members=paths,
                                       compressed_bytes=sum(members[p][0] for p in paths.values())))
    groups = deterministic_pick(grouped, str, 24, 's12-booster-groups-v1')
    if len(groups) != 24:
        raise ValueError('Not enough labeled Booster scene groups')
    return [
        dict(deterministic_pick(grouped[group], lambda r: r['scene'], 1, 's12-booster-image-v1')[0],
             role='confirm' if index < 10 else 'final')
        for index, group in enumerate(groups)
    ]


def calibration(body):
    """Read the authors' rectified projection and verify the millimetre baseline."""
    fs = cv2.FileStorage(body.decode('ascii'), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    try:
        if not fs.isOpened():
            raise ValueError('Invalid Booster calibration XML')
        left = fs.getNode('proj_matL').mat()
        right = fs.getNode('proj_matR').mat()
        baseline = fs.getNode('baselineLR').real() / 1000.
        w, h = (int(fs.getNode(key).real()) for key in ('wL', 'hL'))
    finally:
        fs.release()
    if (left is None or right is None or left.shape != (3, 4) or right.shape != (3, 4)
            or not np.isfinite([left, right]).all() or not np.isfinite(baseline)
            or min(w, h) <= 0 or not 0 < baseline < 1
            or min(left[0, 0], left[1, 1]) <= 0
            or not np.allclose(left[:, :3], right[:, :3])
            or not np.allclose(left[:, 3], 0)
            or not np.isclose(-right[0, 3] / right[0, 0] / 1000., baseline, rtol=1e-5)):
        raise ValueError('Booster balanced camera does not satisfy z = fx B / d')
    return left[:, :3], baseline, (h, w)


def pack(rgb, disparity, material, k, baseline):
    # The released balanced image and disparity are already rectified. Use
    # nearest depth samples on the common raster to avoid mixing surfaces.
    h, w = disparity.shape
    if rgb.shape != (h, w, 3) or material.shape != (h, w):
        raise ValueError('Booster source rasters disagree')
    size = (1024, round(1024 * h / w))
    d = cv2.resize(disparity, size, interpolation=cv2.INTER_NEAREST_EXACT)
    valid = np.isfinite(d) & (d > 0)
    depth = np.full(d.shape, np.nan, np.float32)
    np.divide(k[0, 0] * baseline, d, out=depth, where=valid)
    return dict(rgb=cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), z=depth,
                material=cv2.resize(material, size, interpolation=cv2.INTER_NEAREST_EXACT),
                intrinsics=normalized_intrinsics(k, h, w))


def stage(store, rows, root):
    archive = RemoteZip(store, BOOSTER)
    output = root / 'prepared'
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for row in rows:
        scratch_headroom(100_000_000)
        path = output / (row['scene'] + '.npz')
        marker = path.with_suffix('.json')
        if marker.exists():
            record = json.loads(marker.read_text())
            if any(record[k] != v for k, v in row.items()) or sha256_file(path) != record['sha256']:
                raise ValueError(f'Booster cached sample differs from plan: {path}')
        else:
            k, baseline, shape = calibration(read_member(archive, row['members']['calib'], 10_000))
            # Reclaim decoded-source scratch each frame; the resulting NPZ and
            # the original member hashes form the retained preparation record.
            with TemporaryDirectory(dir=root) as temp:
                files = {name: Path(temp) / member.rsplit('/', 1)[-1] for name, member in row['members'].items()}
                hashes = {name: copy_member(archive, member, files[name], MEMBER_LIMIT)
                          for name, member in row['members'].items()}
                rgb = cv2.imread(str(files['rgb']), cv2.IMREAD_COLOR)
                material = cv2.imread(str(files['material']), cv2.IMREAD_GRAYSCALE)
                disparity = np.load(files['disparity'], mmap_mode='r', allow_pickle=False)
                if rgb is None or material is None or disparity.shape != shape or disparity.dtype != np.float32:
                    raise ValueError(f'Invalid Booster encoding: {row["scene"]}')
                arrays = pack(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), disparity, material, k, baseline)
                del disparity
            valid = np.isfinite(arrays['z']) & (arrays['z'] > 0)
            if int(valid.sum()) < 256:
                raise ValueError(f'Booster sample has too little measured support: {row["scene"]}')
            part = path.with_suffix('.part')
            with part.open('wb') as handle:
                np.savez_compressed(handle, **arrays)
            part.replace(path)
            record = dict(row, source_hashes=hashes, valid_pixels=int(valid.sum()), baseline_m=baseline,
                          sha256=sha256_file(path), bytes=path.stat().st_size)
            save(marker, record)
        records.append(record)
        save(root / 'manifest.json', dict(complete=len(records) == len(rows), samples=records,
                                           charged_bytes=store.state['bytes']))
    return records


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=int, metavar='APPROVED_BYTES')
    args = parser.parse_args(argv[1:])
    index = json.loads((SCRATCH / 'metadata' / 'booster_index.json').read_text())
    plan = panel_plan(index)
    target = HERE / 'booster_plan.json'
    if target.exists() and json.loads(target.read_text()) != plan:
        raise ValueError('Booster plan already frozen')
    save(target, plan)
    print(json.dumps(dict(groups=len(plan), compressed_bytes=sum(r['compressed_bytes'] for r in plan),
                          cap_bytes=CAP)), flush=True)
    if args.stage is not None:
        if not 0 < args.stage <= CAP:
            parser.error(f'Expected a cumulative byte allowance of at most {CAP}')
        cv2.setNumThreads(1)
        store = SelectiveStore(SCRATCH / 'booster', args.stage)
        stage(store, plan, store.root)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
