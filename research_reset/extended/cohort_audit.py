"""E014: audit real RGB and depth archives without running a model."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
import re
import time

import cv2
import numpy as np
from scipy.io import loadmat, whosmat

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.stream import SelectiveStore, copy_member
from research_reset.prep.net import RemoteZip, sha256_file


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended' / 'E014'
REAL3EXT = ('https://lttm.dei.unipd.it/paper_data/real3ext/data/REAL3EXT.zip', 447_563_290)
GOOSE = (
    ('https://goose-dataset.de/storage/gooseEx_2d_val.zip', 1_461_287_553),
    ('https://goose-dataset.de/storage/gooseEx_3d_val.zip', 853_249_779),
)
CAP_BYTES = 20_000_000
FILE_LIMITS = {'zed_left.png': 2_500_000, 'gt.mat': 18_000_000}


def open_archive(store, reference):
    url, expected_bytes = reference
    archive = RemoteZip(store, url)
    if archive.f.size != expected_bytes:
        raise OSError(f'Publisher object changed size: {url}')
    return archive


def inspect_real3ext(store):
    archive = open_archive(store, REAL3EXT)
    leafs = ('zed_left.png', 'gt.mat')
    conditions = defaultdict(dict)
    for member in archive.names():
        path = PurePosixPath(member)
        if path.name.lower() in leafs:
            conditions[path.parent][path.name.lower()] = member
    scenes = defaultdict(list)
    for condition, members in conditions.items():
        parent = conditions.get(condition.parent, {})
        if leafs[0] in members and leafs[1] not in members and leafs[1] in parent:
            members[leafs[1]] = parent[leafs[1]]
        if set(members) == set(leafs):
            scenes[condition.parent].append(condition)
    eligible = sorted(scene for scene, folders in scenes.items() if len(folders) >= 2)
    if not eligible:
        raise ValueError(f'No repeated scene; candidate condition folders: {list(conditions)[:8]}')
    chosen = eligible[0]
    records, depths, images, fetched = [], [], [], {}
    for index, condition in enumerate(sorted(scenes[chosen])[:2]):
        files, digests = {}, {}
        for leaf in leafs:
            dest = store.root / f'condition_{index + 1}' / leaf
            member = conditions[condition][leaf]
            if member in fetched:
                dest, digests[leaf] = fetched[member]
            elif not dest.exists():
                digests[leaf] = copy_member(archive, member, dest, FILE_LIMITS[leaf])
            else:
                digests[leaf] = sha256_file(dest)
            files[leaf] = dest
            fetched[member] = dest, digests[leaf]
        img = cv2.imread(str(files[leafs[0]]))
        metadata = whosmat(files[leafs[1]])
        arrays = [name for name, shape, kind in metadata if len(shape) == 2 and min(shape) > 1
                  and kind in ('double', 'single', 'uint16', 'int16')]
        if img is None or len(arrays) != 1:
            raise ValueError(f'Unexpected ZED or MATLAB payload: {metadata}')
        declared_depth = loadmat(files[leafs[1]], variable_names=arrays)[arrays[0]]
        valid = np.isfinite(declared_depth) & (declared_depth > 0)
        records.append(dict(condition=str(condition), members=conditions[condition], sha256=digests,
                            file_bytes={key: path.stat().st_size for key, path in files.items()},
                            rgb_shape=list(img.shape), raster_shape=list(declared_depth.shape),
                            depth_dtype=str(declared_depth.dtype), matlab_variable=arrays[0],
                            claimed_median_m=float(np.median(declared_depth[valid]) / 1000) if valid.any() else None,
                            valid_depth_pixels=int(valid.sum()), mean_rgb=float(img.mean())))
        depths.append(declared_depth)
        images.append(img)
    comparison = {}
    if depths[0].shape == depths[1].shape:
        a, b = depths
        valid = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
        comparison.update(shared_depth_pixels=int(valid.sum()), equal_depth_pixels=int((a[valid] == b[valid]).sum()))
    if images[0].shape == images[1].shape:
        comparison['rgb_mean_absolute_pixel_difference'] = float(
            np.abs(images[0].astype(np.int16) - images[1].astype(np.int16)).mean())
    return dict(role='audit_only', bytes=archive.f.size, matched_conditions={
        str(scene): len(folders) for scene, folders in scenes.items()}, excluded_scene=str(chosen),
        calibration=[name for name in archive.names() if name.lower().endswith(('.xml', '.yaml'))][:12],
        samples=records, comparison=comparison)


def inspect_goose(store):
    records = []
    for spec, extensions in zip(GOOSE, ({'.png', '.jpg', '.jpeg'}, {'.bin', '.pcd', '.ply'})):
        archive = open_archive(store, spec)
        files = [PurePosixPath(i.filename) for i in archive.z.infolist() if not i.is_dir()]
        raw = [path for path in files if path.suffix.lower() in extensions and 'labels' not in path.parts]
        frames = {}
        suffixes = Counter()
        for path in raw:
            match = re.fullmatch(r'(.+_\d{16,20})_(.+)', path.stem)
            if match:
                frame = match[1]
                if frame in frames:
                    raise ValueError(f'Duplicate GOOSE key: {frame}')
                frames[frame] = str(path)
                suffixes[match[2]] += 1
        records.append((frames, dict(url=spec[0], bytes=archive.f.size, members=len(files),
                                    raw_payload=len(raw), sequences=dict(Counter(path.parent.name for path in raw)),
                                    capture_suffixes=dict(suffixes),
                                    examples=list(map(str, raw[:6])),
                                    cal_metadata=[str(p) for p in files if
                                                  p.suffix.lower() in {'.yaml', '.yml', '.json', '.xml'}][:20])))
    rgb, geometry = records
    pairs = [{'id': key, 'rgb': rgb[0][key], 'cloud': geometry[0][key]}
             for key in sorted(rgb[0].keys() & geometry[0].keys())]
    save(HERE / 'experiments' / 'E014' / 'goose_ex_index.json', dict(pairs=pairs))
    return dict(role='index_only', rgb=rgb[1], geometry=geometry[1],
                shared_sequence_names=sorted(set(rgb[1]['sequences']) & set(geometry[1]['sequences'])),
                exact_timestamp_and_frame_matches=len(pairs))


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--reuse-goose-audit', type=Path)
    args = parser.parse_args(argv[1:])
    out = HERE / 'experiments' / 'E014'
    receipt = out / 'audit.json'
    if receipt.exists():
        raise FileExistsError('E014 audit already has a receipt')
    store = SelectiveStore(SCRATCH, CAP_BYTES)
    evidence = dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(), outputs_scored=0)
    audits = [('real3ext', inspect_real3ext)]
    if args.reuse_goose_audit:
        import json

        evidence['goose_ex'] = json.loads(args.reuse_goose_audit.read_text())['goose_ex']
        evidence['goose_ex_previous_receipt_sha256'] = sha256_file(args.reuse_goose_audit)
    else:
        audits.append(('goose_ex', inspect_goose))
    started = time.monotonic()
    exit_code = 0
    for name, inspect in audits:
        try:
            evidence[name] = inspect(store)
        except (OSError, ValueError) as error:
            evidence[name] = dict(status='incomplete', reason=str(error))
            exit_code = 1
        evidence.update(charged_bytes=store.state['bytes'], seconds=time.monotonic() - started)
        save(receipt, evidence)
        print(f'{name}: {evidence[name].get("status", "audited")}; cumulative bytes {store.state["bytes"]:,}',
              flush=True)
    return exit_code


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
