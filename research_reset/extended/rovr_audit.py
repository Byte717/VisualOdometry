"""Validate the public ROVR demonstration sample's range and axial depth conventions."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import yaml

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.stream import SelectiveStore
from research_reset.prep.net import sha256_file


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCRATCH = ROOT / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended' / 'rovr'
REVISION = '4e129744aa708ee63451639b744a4ed70bf7184a'
BASE = f'https://raw.githubusercontent.com/rovr-network/ROVR-Open-Dataset/{REVISION}'
ROUTE = '20250517173254-1025040009-34-lUNe'
STAMP = '1747503144.191762987'
ASSETS = {
    'rgb.png': (f'Samples/{ROUTE}/images/{STAMP}.png', 2460268, '7ac589b8cc3917ff439e8b2d0399970e3f33fee6'),
    'depth.png': (f'Samples/{ROUTE}/depth/{STAMP}.png', 157852, '45b40d7e2a41d94ad290c81a7e6b102b5d6bad9d'),
    'points.pcd': (f'Samples/{ROUTE}/pointclouds/{STAMP}.pcd', 2142245, 'e1b984832b83462613653f5b448741e3126950db'),
    'int.yaml': ('ROVR_intrinsics_extrinsics/1025040009/int.yaml', 226, 'c01cd9ec8a775223d5f815e162cf9800d92302d3'),
    'ext.yaml': ('ROVR_intrinsics_extrinsics/1025040009/ext.yaml', 249, 'f7ecf56d40c7b8c6e2d5af66559697c2f66df8d1'),
}


def read_points(path):
    with path.open() as stream:
        fields = []
        count = None
        for line in stream:
            if line.startswith('FIELDS '):
                fields = line.split()[1:]
            if line.startswith('POINTS '):
                count = int(line.split()[1])
            if line.strip() == 'DATA ascii':
                cols = tuple(fields.index(axis) for axis in ('x', 'y', 'z'))
                points = np.loadtxt(stream, usecols=cols, dtype=np.float32)
                if points.shape != (count, 3) or not np.isfinite(points).all():
                    raise ValueError('Invalid point array')
                return points
    raise ValueError('Missing DATA ascii header')


def raster(ids, values, shape):
    result = np.full(np.prod(shape), np.inf, dtype=np.float32)
    np.minimum.at(result, ids, values)
    return np.where(np.isfinite(result), result, 0.).reshape(shape)


def audit():
    true_png = cv2.imread(str(SCRATCH / 'depth.png'), cv2.IMREAD_UNCHANGED)
    rgb = cv2.imread(str(SCRATCH / 'rgb.png'), cv2.IMREAD_COLOR)
    if true_png.shape != rgb.shape[:2] or true_png.dtype != np.uint16:
        raise ValueError('Published image and uint16 depth do not share a grid')
    h, w = true_png.shape
    points = read_points(SCRATCH / 'points.pcd')
    mapped = np.column_stack((-points[:, 1], -points[:, 2], points[:, 0]))
    intr = yaml.safe_load((SCRATCH / 'int.yaml').read_text())
    ext = yaml.safe_load((SCRATCH / 'ext.yaml').read_text())['lidar_to_camera']
    camera = np.array([[intr['FX'], 0, intr['CX']], [0, intr['FY'], intr['CY']], [0, 0, 1.]])
    dist = np.array([intr[key] for key in ('K1', 'K2', 'P1', 'P2', 'K3', 'K4', 'K5', 'K6')])
    rotation, translation = np.deg2rad(ext['rvec']), np.asarray(ext['tvec'])
    rot, _ = cv2.Rodrigues(rotation)
    uv, _ = cv2.projectPoints(mapped, rotation, translation, camera, dist)
    uv = np.rint(uv.reshape(-1, 2))
    u, v = uv.T
    in_bounds = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    ids = (v[in_bounds] * w + u[in_bounds]).astype(np.int64)
    radial = raster(ids, np.linalg.norm(mapped[in_bounds], axis=1), (h, w))
    published_replay = (radial * 1000).astype(np.uint16)
    axial_z = np.sum(mapped * rot[2], axis=1) + translation[2]
    front = in_bounds & (axial_z > 0)
    axial_px = (v[front] * w + u[front]).astype(np.int64)
    axial = raster(axial_px, axial_z[front], (h, w))
    radial_common = (true_png > 0) & (published_replay > 0)
    axial_common = (true_png > 0) & (axial > 0)
    mm = np.abs(published_replay[radial_common].astype(np.int32) - true_png[radial_common])
    mm_true = true_png[axial_common].astype(np.float64) / 1000.
    relative = np.abs(mm_true / axial[axial_common] - 1.)
    if not (radial_common.any() and axial_common.any()):
        raise ValueError('Publisher label and provisional projection do not overlap')
    return dict(shape=[h, w], raw_points=len(points), raw_in_bounds=int(in_bounds.sum()),
                raw_in_bounds_behind=int((in_bounds & ~front).sum()), released_valid=int((true_png > 0).sum()),
                replay_radial_valid=int((published_replay > 0).sum()), replay_axial_valid=int((axial > 0).sum()),
                radial_common=int(radial_common.sum()), axial_common=int(axial_common.sum()),
                radial_replay_exact=float((mm == 0).mean()), radial_replay_within_1mm=float((mm <= 1).mean()),
                radial_replay_median_difference_mm=float(np.median(mm)),
                radial_replay_quantile_abs_error_mm=np.quantile(mm, [.5, .9, .99]).tolist(),
                radial_pixel_ranges_above_uint16=int((radial > 65.535).sum()),
                released_nonzero_on_overrange=int(((radial > 65.535) & (true_png > 0)).sum()),
                radial_in_range_not_released=int(((radial > 0) & (radial <= 65.535) & (true_png == 0)).sum()),
                axial_common_z_quantile_m=np.quantile(axial[axial_common], [.05, .5, .95]).tolist(),
                released_as_axial_absrel_and_quantiles=[float(relative.mean()), *np.quantile(relative, [.5, .9]).tolist()])


def main(argc: int, *argv: str) -> int:
    store = SelectiveStore(SCRATCH, 5_100_000)
    files = {}
    for name, (relative, expected, git_blob) in ASSETS.items():
        url = BASE + '/' + relative
        path = store.get_file(url, SCRATCH / name, expect_size=expected)
        data = path.read_bytes()
        digest = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
        if digest != git_blob:
            raise ValueError(f'Unexpected Git blob contents: {name}')
        files[name] = dict(url=url, bytes=len(data), sha256=sha256_file(path))
    result = dict(status='complete', role='audit_only', source_revision=REVISION, route=ROUTE, stamp=STAMP,
                  code_identity=code_identity(), script_sha256=sha256_file(Path(__file__)),
                  charged_bytes=store.state['bytes'], files=files, **audit())
    save(HERE / 'experiments' / 'E004' / 'rovr_audit.json', result)
    print(result, flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
