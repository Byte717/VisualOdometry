"""E018: audit RGB/geometry correspondence for one RealX3D camera."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.stream import SelectiveStore
from research_reset.prep.net import sha256_file
from .realx3d_probe import BASE, HERE, PREFIX, REVISION, SCRATCH, SIZES
from .realx3d_sample import DEPTH, STEM, decode_rgb, seek_members


RGB = f'{STEM}/train/0001.JPG'
CAMERA = f'{STEM}/transforms_train.json'
SPARSE = tuple(f'{STEM}/sparse/0/{stem}.txt' for stem in ('cameras', 'images', 'points3D'))
CAP = 54_525_957 + 96 * 1024**2


def records(blob):
    return (line.strip().split() for line in blob.decode().splitlines()
            if line.strip() and not line.lstrip().startswith('#'))


def get_colmap(assets):
    camera_text, image_text, points_text = [assets[name] for name in SPARSE]
    rows = iter(line.split() for line in image_text.decode().splitlines() if not line.lstrip().startswith('#'))
    matches = []
    for header in rows:
        if not header:
            continue
        features = next(rows)
        if len(header) != 10 or len(features) % 3 != 0:
            raise ValueError('Unexpected COLMAP image record structure')
        if PurePosixPath(header[-1]).name.lower() == '0001.jpg':
            matches.append((header, features))
    if len(matches) != 1:
        raise ValueError(f'No unique COLMAP image record: {len(matches)} matches')
    header, features = matches[0]
    image_points = np.array(features, dtype=np.float64).reshape(-1, 3)
    camera_rows = [r for r in records(camera_text) if r[0] == header[-2]]
    if len(camera_rows) != 1:
        raise ValueError(f'No unique COLMAP camera for {header[-1]}')
    _, model, width, height, *params = camera_rows[0]
    if model == 'PINHOLE':
        fx, fy, cx, cy = map(float, params)
    elif model == 'SIMPLE_PINHOLE':
        fx, cx, cy = map(float, params)
        fy = fx
    else:
        raise ValueError(f'Unexpected undistorted camera model: {model}')
    wanted = {int(row[2]) for row in image_points if row[2] >= 0}
    tracks = {int(row[0]): tuple(map(float, row[1:4]))
              for row in records(points_text) if int(row[0]) in wanted}
    points_2d, points_3d = zip(*[(row[:2], tracks[int(row[2])]) for row in image_points if int(row[2]) in tracks])
    qw, qx, qy, qz, tx, ty, tz = map(float, header[1:8])
    xyz = Rotation.from_quat([qx, qy, qz, qw]).apply(points_3d) + [tx, ty, tz]
    valid = xyz[:, 2] > 0
    xy = np.asarray(points_2d)[valid]
    xyz = xyz[valid]
    reprojection = xyz[:, :2] / xyz[:, 2:] * [fx, fy] + [cx, cy]
    return xy, xyz, reprojection, dict(width=int(width), height=int(height), model=model, image_name=header[-1],
                                      intrinsics=[fx, fy, cx, cy], extrinsic=list(map(float, header[1:8])),
                                      tracks=int(len(xy)))


def registration(assets, depth, rgb_shape):
    xy, xyz, projected, source = get_colmap(assets)
    width, height = source['width'], source['height']
    image_h, image_w = rgb_shape[:2]
    z_h, z_w = depth.shape
    if (width, height) == (image_w, image_h):
        threshold = 2.
    elif (width, height) == (z_w, z_h):
        threshold = 8.
    else:
        raise ValueError(f'COLMAP dimensions match neither JPEG nor PNG: {(width, height)}')
    original_error = np.linalg.norm(projected - xy, axis=1)
    quarter_error = np.linalg.norm(projected - xy / 4, axis=1)
    source['as_stored_reprojection_median_px'] = float(np.median(original_error))
    # The publisher's quarter export can retain original-grid 2D track positions.
    if (width, height) == (image_w, image_h) and np.median(quarter_error) < 1 < np.median(original_error):
        xy = xy / 4
        source['track_coordinate_multiplier'] = .25
        error = quarter_error
    else:
        source['track_coordinate_multiplier'] = 1.
        error = original_error
    source['reprojection_median_px'] = float(np.median(error))
    sample_x = np.floor(xy[:, 0] * z_w / width).astype(int)
    sample_y = np.floor(xy[:, 1] * z_h / height).astype(int)
    good = ((sample_x >= 0) & (sample_x < z_w) & (sample_y >= 0) & (sample_y < z_h) & (error < threshold))
    measured = depth[sample_y[good], sample_x[good]].astype(np.float64) / 1000.
    xyz = xyz[good][measured > 0]
    measured = measured[measured > 0]
    if len(measured) < 64:
        raise ValueError(f'Insufficient registered COLMAP/laser support: {len(measured)}')
    source['matched_laser_tracks'] = int(len(measured))
    for name, track_depth in (('axial', xyz[:, 2]), ('radial', np.linalg.norm(xyz, axis=1))):
        scale = float(np.exp(np.median(np.log(measured / track_depth))))
        discrepancy = abs(scale * track_depth / measured - 1.)
        source[name] = dict(colmap_to_metres=scale, abs_rel_mean=float(discrepancy.mean()),
                            abs_rel_median=float(np.median(discrepancy)),
                            abs_rel_q90=float(np.quantile(discrepancy, .9)))
    return source


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    args = parser.parse_args(argv[1:])
    out = HERE / 'experiments' / 'E018' / 'audit.json'
    if out.exists():
        raise FileExistsError('E018 already has an audit receipt')
    store = SelectiveStore(SCRATCH, CAP)
    initial_bytes = store.state['bytes']
    prior = json.loads((HERE / 'experiments' / 'E008' / 'audit.json').read_text())
    geometry = prior['archives']['geometry']
    _, depth_parts = seek_members(store, 'pair_geometry', geometry['url'], geometry['archive_bytes'],
                                  geometry['prefix_bytes'], (DEPTH,))
    depth = cv2.imdecode(np.frombuffer(depth_parts[DEPTH], np.uint8), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
        raise ValueError('Expected uint16 RealX3D depth raster')
    report = dict(role='audit_only', status='incomplete', source_sha256=sha256_file(args.snapshot),
                  code_identity=code_identity(), source_revision=REVISION, scene=STEM, image=RGB, label=DEPTH,
                  depth_shape=list(depth.shape), depth_sha256=hashlib.sha256(depth_parts[DEPTH]).hexdigest(),
                  conditions={})
    images, manifests = {}, {}
    for level, total in SIZES.items():
        prefix = SCRATCH / f'pair_{level}.prefix'
        old_bytes = prior['archives'][level]['prefix_bytes']
        limit = old_bytes + 12 * PREFIX
        with prefix.open('rb') as handle:
            if hashlib.sha256(handle.read(old_bytes)).hexdigest() != prior['archives'][level]['prefix_sha256']:
                raise ValueError(f'Existing audited prefix changed: {prefix}')
        info, assets = seek_members(store, f'pair_{level}', BASE + f'data4_defocus_{level}.tar.gz', total,
                                    limit, (RGB, CAMERA, *SPARSE))
        report['conditions'][level] = info
        if RGB in assets and CAMERA in assets:
            image, decoded = decode_rgb(assets[RGB])
            manifest = json.loads(assets[CAMERA])
            frames = [f for f in manifest['frames'] if f['file_path'].lower().endswith('train/0001.jpg')]
            info.update(rgb=decoded, rgb_sha256=hashlib.sha256(assets[RGB]).hexdigest())
            if len(frames) != 1 or image.shape[:2] != (int(manifest['h']), int(manifest['w'])):
                info['camera_problem'] = 'JPEG raster or frame disagrees with quarter-grid manifest'
            else:
                images[level] = image
                manifests[level] = (frames[0]['transform_matrix'], [manifest[k] for k in ('fl_x', 'fl_y', 'cx', 'cy')])
                if all(key in assets for key in SPARSE):
                    try:
                        info['registration'] = registration(assets, depth, image.shape)
                    except ValueError as exc:
                        info['registration_problem'] = str(exc)
        report.update(additional_bytes=store.state['bytes'] - initial_bytes, cumulative_bytes=store.state['bytes'])
        if set(images) == set(SIZES):
            a, b = (images[k] for k in SIZES)
            report.update(identical_camera=manifests['mild'] == manifests['strong'],
                          rgb_mean_absolute_difference=float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()))
        save(out, report)
    verified = (report.get('identical_camera') and
                all('registration' in info for info in report['conditions'].values()))
    report['status'] = 'complete' if verified else 'partial_audit'
    save(out, report)
    print(f'{report["status"]}: {list(images)}; {report["additional_bytes"]:,} new bytes', flush=True)
    return 0 if verified else 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
