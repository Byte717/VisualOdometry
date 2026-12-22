"""Prepare a fixed Holo360D final set, keeping both depth provenance tracks."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import PurePosixPath, Path

import cv2
import numpy as np

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.stream import SelectiveStore
from research_reset.prep.net import BudgetExceeded, RemoteZip, sha256_file
from .holo360_audit import FIELDS, REVISION, URL
from .zuripano import SIDE, YAWS, projection_maps


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended' / 'E025'
ARCHIVES = {
    'Indoor_001': 9_413_230_780,
    'Indoor_002': 36_102_538_197,
    'Indoor_007': 35_463_829_632,
    'Indoor_008': 60_351_714_975,
    'Indoor_009': 22_397_632_330,
    'Indoor_015': 9_948_094_137,
    'Indoor_018': 11_674_074_096,
    'Indoor_041': 25_769_783_342,
    'Indoor_044': 29_742_193_914,
    'Indoor_048': 28_972_287_501,
    'Indoor_053': 23_547_238_571,
    'Outdoor_001': 33_422_346_660,
    'Outdoor_009': 27_041_898_633,
}
RASTERS = ('rgb', 'mask', 'mesh_depth', 'pointcloud_depth')
ASSET_CAP = 48_000_000
OUTPUT_CAP = 600_000_000


def pick_frame(archive):
    by_field = defaultdict(dict)
    for info in archive.z.infolist():
        if info.is_dir():
            continue
        path = PurePosixPath(info.filename)
        sensor = path.parent.name
        if sensor in RASTERS and path.suffix.lower() in FIELDS[sensor]:
            if path.stem in by_field[sensor]:
                raise ValueError(f'Duplicate raster identity: {sensor}/{path.stem}')
            by_field[sensor][path.stem] = info
    common = set.intersection(*(set(by_field[field]) for field in RASTERS))
    if not common:
        raise ValueError(f'No common raster timestamp: {[(f,len(by_field[f])) for f in RASTERS]}')
    key = min(common)
    return key, {field: by_field[field][key] for field in RASTERS}, len(common)


def read_rasters(archive, infos):
    evidence, images = {}, {}
    for tag, item in infos.items():
        if not 0 < item.file_size <= ASSET_CAP or item.compress_size > ASSET_CAP:
            raise ValueError(f'Selected archive member outside size ceiling: {item.filename}')
        with archive.z.open(item) as handle:
            data = b''.join(iter(lambda: handle.read(4 * 1024**2), b''))
        value = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if value is None:
            raise ValueError(f'Cannot decode {item.filename}')
        evidence[tag] = dict(name=item.filename, bytes=len(data), shape=list(value.shape),
                             dtype=str(value.dtype), sha256=hashlib.sha256(data).hexdigest())
        images[tag] = value
    erp = images['rgb'].shape[:2]
    if (images['rgb'].ndim != 3 or images['rgb'].shape[2] != 3 or erp[1] != 2*erp[0]
            or any(images[k].shape != erp for k in RASTERS[1:])
            or any(images[k].dtype != np.float32 for k in ('pointcloud_depth', 'mesh_depth'))
            or images['mask'].dtype != np.uint8):
        raise ValueError('RGB, mask, and range rasters do not match the pinned geometry convention')
    return {**images, 'rgb': cv2.cvtColor(images['rgb'], cv2.COLOR_BGR2RGB)}, evidence


def projected_inputs(images, yaw):
    radial = images['pointcloud_depth']
    x, y, cosine = projection_maps(radial.shape, SIDE, yaw)
    valid = cv2.remap(images['mask'], x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP) >= 128
    rgb = cv2.remap(images['rgb'], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    labels = {}
    for key, source in (('z', 'pointcloud_depth'), ('mesh_z', 'mesh_depth')):
        r = cv2.remap(images[source], x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP)
        labels[key] = np.where(valid & np.isfinite(r) & (r > 0), r * cosine, np.nan)
    return dict(rgb=rgb, intrinsics=np.array([[.5, 0., .5], [0., .5, .5], [0., 0., 1.]], np.float32),
                **labels)


def prepare_group(scene, expected, store):
    archive = RemoteZip(store, URL + scene + '.zip')
    if archive.f.size != expected:
        raise ValueError(f'Size changed in pinned ZIP: {scene}')
    frame, infos, total = pick_frame(archive)
    images, sources = read_rasters(archive, infos)
    views = []
    for yaw in YAWS:
        crop = projected_inputs(images, yaw)
        if sum(path.stat().st_size for path in SCRATCH.glob('*.npz')) + 6_000_000 > OUTPUT_CAP:
            raise OSError('Retained final crops would exceed staging ceiling')
        dest = SCRATCH / f'{scene}_{yaw:03}.npz'
        pending = dest.with_suffix('.part')
        with pending.open('wb') as handle:
            np.savez_compressed(handle, **crop)
        pending.replace(dest)
        views.append(dict(yaw=yaw, path=str(dest), bytes=dest.stat().st_size, sha256=sha256_file(dest),
                          point_pixels=int(np.isfinite(crop['z']).sum()),
                          mesh_pixels=int(np.isfinite(crop['mesh_z']).sum()), pixels=SIDE**2))
    status = 'eligible' if all(v['point_pixels'] >= 1000 for v in views) else 'label_coverage_failure'
    return dict(group=scene, matched_source_timestamps=total, selected_frame=frame, sources=sources,
                stage_status=status, views=views)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    args = parser.parse_args(argv[1:])
    cv2.setNumThreads(1)
    out = HERE / 'experiments' / 'E025'
    if (out / 'inputs.json').exists():
        raise FileExistsError('Final inputs already staged')
    store = SelectiveStore(SCRATCH, 650_000_000)
    state = dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                 role='final_only', revision=REVISION, excluded_audits=['Indoor_016', 'Outdoor_004'],
                 unavailable=['Outdoor_019'], reserved=dict(ARCHIVES), groups=[], model_outputs=0)
    save(out / 'reservation.json', state)
    for scene, size in ARCHIVES.items():
        try:
            state['groups'].append(prepare_group(scene, size, store))
        except (OSError, ValueError, BudgetExceeded, cv2.error) as error:
            state['groups'].append(dict(group=scene, stage_status='source_or_codec_failure', detail=str(error)))
        state['charged_bytes'] = store.state['bytes']
        print(f'{scene}: {state["groups"][-1]["stage_status"]}, charged {state["charged_bytes"]:,}', flush=True)
        save(out / 'progress.json', state)
    save(out / 'inputs.json', state)
    return 0 if all(group['stage_status'] == 'eligible' for group in state['groups']) else 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
