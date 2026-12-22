"""Use ZIP ranges to audit held-out-source access, never score a model."""

import argparse
from collections import defaultdict
import json
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.stream import SelectiveStore, copy_member
from research_reset.prep.net import RemoteZip, sha256_file


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended' / 'E024'
REVISION = '1830410720d9dc14e9c3a2a37ecaecaa27be43bf'
URL = f'https://huggingface.co/datasets/ouou123/Holo360D/resolve/{REVISION}/test/'
SOURCES = {'Indoor_016': 7_637_161_165, 'Outdoor_004': 19_005_260_031}
FIELDS = {'rgb': {'.jpg', '.jpeg'}, 'mesh_depth': {'.exr'}, 'pointcloud_depth': {'.exr'},
          'poses': {'.txt'}, 'mask': {'.png', '.jpg', '.jpeg'}}


def inspect(scene, store):
    archive = RemoteZip(store, URL + scene + '.zip')
    if archive.f.size != SOURCES[scene]:
        raise ValueError(f'Pinned Holo360D archive size differs: {scene}')
    options = defaultdict(dict)
    examples = []
    for item in archive.z.infolist():
        if item.is_dir():
            continue
        path = PurePosixPath(item.filename)
        if len(examples) < 12:
            examples.append(str(path))
        folder = path.parent.name
        if path.suffix.lower() in FIELDS.get(folder, ()):
            if path.stem in options[folder]:
                raise ValueError(f'Ambiguous same-modality frame key {path.stem}')
            options[folder][path.stem] = item.filename
    trajectory = len(options['poses']) == 1
    match_fields = tuple(tag for tag in FIELDS if tag != 'poses' or not trajectory)
    shared = set.intersection(*(set(options[tag]) for tag in match_fields))
    evidence = dict(zip_bytes=archive.f.size, modality_counts={key: len(options[key]) for key in FIELDS},
                    shared_frames=len(shared), examples=examples)
    if not shared:
        return dict(evidence, status='no_matched_files')
    key = min(shared)
    retained, rasters = {}, {}
    for tag in FIELDS:
        name = next(iter(options[tag].values())) if tag == 'poses' and trajectory else options[tag][key]
        dest = store.root / scene / f'{tag}{PurePosixPath(name).suffix}'
        digest = sha256_file(dest) if dest.exists() else copy_member(archive, name, dest, 48_000_000)
        retained[tag] = dict(member=name, bytes=dest.stat().st_size, sha256=digest)
        if tag == 'poses':
            if trajectory:
                lines = [line.split() for line in dest.read_text().splitlines()
                         if line.strip() and not line.strip().startswith('#')]
                matched = [fields for fields in lines if PurePosixPath(fields[0]).stem == key
                           or fields[0] == key]
                retained[tag].update(exact_timestamp_rows=len(matched), trajectory_rows=len(lines),
                                     first_row_field_count=len(lines[0]) if lines else 0)
            else:
                # Numeric text, record layout without assuming that it is an SE(3) matrix.
                pose = np.loadtxt(dest)
                retained[tag]['numeric_shape'] = list(pose.shape)
            continue
        raster = cv2.imread(str(dest), cv2.IMREAD_UNCHANGED)
        if raster is None:
            return dict(evidence, retained=retained, status='undecodable_selected_raster', modality=tag)
        retained[tag].update(shape=list(raster.shape), dtype=str(raster.dtype))
        rasters[tag] = raster
    mesh, lidar = (rasters[key] for key in ('mesh_depth', 'pointcloud_depth'))
    if mesh.shape != lidar.shape or mesh.ndim != 2:
        return dict(evidence, retained=retained, status='incompatible_depth_rasters')
    measured = np.isfinite(lidar) & (lidar > 0)
    rendered = np.isfinite(mesh) & (mesh > 0)
    common = measured & rendered
    metrics = dict(point_positive_pixels=int(measured.sum()), mesh_positive_pixels=int(rendered.sum()),
                   common_positive_pixels=int(common.sum()))
    if common.any():
        metrics.update(point_q05_50_95=np.quantile(lidar[measured], [.05, .5, .95]).tolist(),
                       mesh_q05_50_95=np.quantile(mesh[rendered], [.05, .5, .95]).tolist(),
                       mesh_vs_point_abs_rel_median=float(np.median(np.abs(mesh[common]/lidar[common]-1.))))
    return dict(evidence, status='decoded', audit_only_frame=key, retained=retained, **metrics)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--reuse-indoor-audit', type=Path)
    args = parser.parse_args(argv[1:])
    cv2.setNumThreads(1)
    store = SelectiveStore(SCRATCH, 200_000_000)
    out = HERE / 'experiments' / 'E024' / 'audit.json'
    if out.exists():
        raise FileExistsError('E024 already has an audit receipt')
    result = dict(role='audit_only', source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                  revision=REVISION, scenes={}, model_outputs=0)
    if args.reuse_indoor_audit:
        prior = json.loads(args.reuse_indoor_audit.read_text())
        if prior['revision'] != REVISION or prior['scenes']['Indoor_016']['status'] != 'decoded':
            raise ValueError('Cannot reuse an incomplete or different indoor receipt')
        result['scenes']['Indoor_016'] = prior['scenes']['Indoor_016']
        result['indoor_receipt_sha256'] = sha256_file(args.reuse_indoor_audit)
    for scene in SOURCES:
        if scene in result['scenes']:
            continue
        try:
            result['scenes'][scene] = inspect(scene, store)
        except (ValueError, OSError, cv2.error) as error:
            result['scenes'][scene] = dict(status='incomplete', error=str(error))
        result['charged_bytes'] = store.state['bytes']
        save(out, result)
        print(scene, result['scenes'][scene]['status'], store.state['bytes'], flush=True)
    return 0 if all(s['status'] == 'decoded' for s in result['scenes'].values()) else 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
