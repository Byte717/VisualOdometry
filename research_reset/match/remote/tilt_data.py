"""Rendered rooms whose cameras have tilted lenses, turned into ordinary photos (PREREG stage 11).

    python -m research_reset.match.remote.tilt_data [--limit N]      # fetch and prepare
    python -m research_reset.match.remote.tilt_data --check SCENE    # test the camera model on the renderer's 3-D points

Apple's released projection covers these cameras exactly, but its divisor leans away from the viewing axis, so no single
focal length and principal point describe them; in some scenes the camera's pose matrix is sheared as well (not a pure
rotation), which the projection does not include.  All rays still pass through one point, so an ordinary pinhole camera at
that point, turned to look through the middle of the released picture, sees the same scene through a homography.  Each
frame is resampled into that camera (640 x 480, principal point at the centre, the widest view with no blank edge), and
depth is the released distance measured along the new viewing axis.

Writes DepthModelMax_Research/.scratch/tilt_data_20261230/hypersim_vga/ with frames.jsonl (all 'train'); no list that
another run reads is touched.  Scenes that share a building with a development or confirmation scene are left out.  This
file lives in remote/ so that it does not change the code fingerprint of the training runs.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / 'DepthModelMax_Research/.scratch/tilt_data_20261230'
os.environ['JEPA_SCRATCH'] = str(ROOT)              # the shared download ledger goes with the data

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from research_reset.match import bench, hypersim  # noqa: E402
from research_reset.prep import net  # noqa: E402

CAP = 7_000_000_000         # bytes downloaded and kept, whichever is larger
MAX_FOCAL = 900.0           # at 640 wide (about 39 degrees across); narrower views are too unlike a photo
W, H = hypersim.W, hypersim.H
CV_FROM_GL = np.diag([1.0, -1.0, -1.0])
PLANAR_SCALE = hypersim.z_per_metre          # kept: the functions of this name in hypersim are replaced below


def volume(scene: str) -> str:
    return scene.rsplit('_', 1)[0]          # scenes of one volume can share a building


def pixel_from_ray(row) -> tuple[int, int, np.ndarray]:
    """Width, height and the 3 x 3 matrix taking a ray (right, down, forward) to homogeneous pixel-centre coordinates."""
    width, height = (int(float(row['settings_output_img_%s' % a])) for a in ('width', 'height'))
    if float(row['camera_physical_distortion'] or 0) or row['camera_physical_lens_file'] or float(row['settings_camera_type']) != 0:
        raise ValueError('nonstandard or distorted lens')
    projection = np.array([[float(row['M_proj_%d%d' % (i, j)]) for j in range(4)] for i in range(4)])
    rays = np.array([[float(row['M_cam_from_uv_%d%d' % (i, j)]) for j in range(3)] for i in range(3)])
    screen = projection[[0, 1, 3]]
    if not np.isfinite(screen).all() or screen[2, 2] >= 0:
        raise ValueError('projection does not look along negative camera z')
    screen = screen / -screen[2, 2]
    if not np.allclose(screen[:, 3], 0, atol=1e-10, rtol=0):
        raise ValueError('projection does not share a single optical centre')
    check = projection[[0, 1, 3], :3] @ rays
    if check[2, 2] <= 0 or not np.allclose(check / check[2, 2], np.eye(3), atol=1e-8, rtol=0):
        raise ValueError('released projection and ray map disagree')
    pixel_from_ndc = np.array([[width / 2, 0, (width - 1) / 2], [0, -height / 2, (height - 1) / 2], [0, 0, 1]])
    return width, height, pixel_from_ndc @ screen[:, :3] @ CV_FROM_GL


def unshear(matrix: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """The same matrix for rays in true (orthonormal) camera axes.

    Apple's pose takes camera coordinates to world ones: world = centre + pose @ camera.  Split into rotation @ stretch,
    a true camera frame is the rotation alone, and the released camera coordinates are stretch^-1 of that frame's."""
    _, values, vt = np.linalg.svd(pose)
    stretch = vt.T @ np.diag(values) @ vt
    return matrix @ CV_FROM_GL @ np.linalg.inv(stretch) @ CV_FROM_GL


def intrinsics(focal: float) -> np.ndarray:
    return np.array([[focal, 0, (W - 1) / 2], [0, focal, (H - 1) / 2], [0, 0, 1]])


def project(matrix: np.ndarray, rotation: np.ndarray, focal: float, x: np.ndarray, y: np.ndarray):
    """Source pixels of the virtual camera's pixels (x, y), and whether every one lies in front."""
    ray = np.stack([(x - (W - 1) / 2) / focal, (y - (H - 1) / 2) / focal, np.ones_like(x)])
    s = np.tensordot(matrix @ rotation, ray, axes=1)
    return s[0] / s[2], s[1] / s[2], bool((s[2] > 0).all())


def virtual_camera(matrix: np.ndarray, width: int, height: int) -> tuple[np.ndarray, float]:
    """Rotation (virtual to released camera axes) and focal length of the widest ordinary view inside the picture."""
    aim = np.linalg.solve(matrix, [(width - 1) / 2, (height - 1) / 2, 1.0])
    if aim[2] <= 0:
        raise ValueError('the middle of the picture is behind the camera')
    forward = aim / np.linalg.norm(aim)
    right = np.cross([0.0, 1.0, 0.0], forward)
    right /= np.linalg.norm(right)
    rotation = np.column_stack([right, np.cross(forward, right), forward])
    cx, cy = np.array([0.0, W - 1, 0, W - 1]), np.array([0.0, 0, H - 1, H - 1])      # a homography keeps it convex

    def fits(focal):
        x, y, front = project(matrix, rotation, focal, cx, cy)
        return front and x.min() >= 0 and y.min() >= 0 and x.max() <= width - 1 and y.max() <= height - 1

    low, high = 20.0, 1e5
    if not fits(high):
        raise ValueError('no view fits inside the picture')
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (low, middle) if fits(middle) else (middle, high)
    return rotation, high


def resample(matrix: np.ndarray, width: int, height: int) -> dict:
    rotation, focal = virtual_camera(matrix, width, height)
    if focal > MAX_FOCAL:
        raise ValueError('view too narrow: focal %.0f' % focal)
    x, y = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    sx, sy, front = project(matrix, rotation, focal, x, y)
    assert front
    nearest = (np.clip(np.floor(sy + 0.5), 0, height - 1).astype(np.intp), np.clip(np.floor(sx + 0.5), 0, width - 1).astype(np.intp))
    return {'shape': (height, width), 'map': (sx.astype(np.float32), sy.astype(np.float32)), 'nearest': nearest,
            'rotation': rotation, 'focal': focal, 'K': intrinsics(focal)}


def read_array(remote, h5py, name: str):
    with h5py.File(io.BytesIO(hypersim.read_member(remote, name)[0]), 'r') as file:
        return file['dataset'][...]


def frame_grid(remote, h5py, scene: str, camera: str, frame: int, view: dict) -> dict:
    """This frame's resampling: one per scene, unless the camera's pose is sheared and the shear differs by frame."""
    if camera not in view['poses']:
        name = '%s/_detail/%s/camera_keyframe_orientations.hdf5' % (scene, camera)
        view['poses'][camera] = read_array(remote, h5py, name).astype(float)
    matrix = unshear(view['matrix'], view['poses'][camera][frame])
    key = tuple(np.round(matrix, 3).ravel())
    if key not in view['grids']:
        view['grids'][key] = resample(matrix, *view['size'])
    return view['grids'][key]


def prepare_frame(remote, disk, h5py, scene, pair, view, z_scale):
    """hypersim.prepare_frame with the resampling above; view is the scene's entry from install(), z_scale is unused."""
    camera, frame = pair
    grid = frame_grid(remote, h5py, scene, camera, frame, view)
    rgb_member, depth_member = hypersim.member_names(scene, camera, frame)
    rgb_bytes, rgb_source = hypersim.read_member(remote, rgb_member)
    depth_bytes, depth_source = hypersim.read_member(remote, depth_member)
    rgb = cv2.imdecode(np.frombuffer(rgb_bytes, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    with h5py.File(io.BytesIO(depth_bytes), 'r') as file:
        dataset = file['dataset']
        if dataset.shape != grid['shape'] or dataset.dtype.kind != 'f':
            raise ValueError('%s: unexpected depth layout %s %s' % (depth_member, dataset.shape, dataset.dtype))
        distance = dataset[...]
    if rgb is None or rgb.shape != (*distance.shape, 3):
        raise ValueError('%s: RGB is not on the native depth grid %s' % (rgb_member, distance.shape))
    K = grid['K']
    depth = hypersim.distance_to_mm(distance[grid['nearest']], PLANAR_SCALE(K, W, H))
    valid = float(np.count_nonzero(depth)) / depth.size
    if not valid:
        raise ValueError('%s: no valid depth in the view' % depth_member)
    image = cv2.remap(rgb, *grid['map'], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    ok_rgb, jpg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    ok_depth, png = cv2.imencode('.png', depth)
    if not ok_rgb or not ok_depth:
        raise IOError('%s/%s/%04d: image encoding failed' % (scene, camera, frame))
    image_name, depth_name, checkpoint = hypersim.frame_paths(scene, camera, frame)
    row = {'id': '%s/%s/%04d' % (scene, camera, frame), 'split': 'train', 'group': scene, 'video': '%s/%s' % (scene, camera),
           'sky': None, 'gt': 'hypersim', 'sharp': True, 'image': image_name, 'depth': depth_name,
           'K': np.round(K, 5).tolist(), 'E': None, 'valid': round(valid, 4), 'url': remote.url,
           'sources': {'image': rgb_source, 'depth': depth_source}, 'prepared': {}}
    for key, data in (('image', jpg.tobytes()), ('depth', png.tobytes())):
        disk.write(disk.root / row[key], data)
        row['prepared'][key] = {'bytes': len(data), 'sha256': hypersim.sha256(data)}
    disk.write_json(disk.root / checkpoint, row)
    return row


def install() -> None:
    """Point hypersim.fetch_scene (its caching and checks) at the resampling; its K is the ray matrix here."""
    hypersim.vga_grid = lambda width, height, matrix: {'matrix': matrix, 'size': (width, height), 'poses': {}, 'grids': {}}
    hypersim.z_per_metre = lambda matrix, width, height: None
    hypersim.prepare_frame = prepare_frame


def excluded_volumes() -> tuple[set, set]:
    old = [json.loads(line) for line in (bench.SCRATCH / 'hypersim_vga/frames.jsonl').read_text().splitlines()]
    held = json.loads((REPO / 'DepthModelMax_Research/.scratch/merged_train_20261229/summary.json').read_text())
    held = held['hypersim']['held_out_scenes']
    dev = {r['group'] for r in old if r['split'] != 'train'}
    assert dev and held
    return {r['group'] for r in old}, {volume(g) for g in dev | set(held)}


def candidates(public, cameras, used: set, barred: set) -> list:
    """(scene, width, height, matrix) of the tilted-lens training scenes, in the level field's deterministic order."""
    out = []
    for scene in net.deterministic_pick(public, str, len(public), hypersim.SCENE_SALT):
        if scene in used or volume(scene) in barred or len(public[scene]) < hypersim.PER_SCENE:
            continue
        try:
            hypersim.calibration(cameras.get(scene))
            continue                                             # an ordinary camera: not this module's business
        except (ValueError, KeyError) as error:
            if 'tilt-shift' not in str(error):
                continue
        try:
            width, height, matrix = pixel_from_ray(cameras[scene])
            if virtual_camera(matrix, width, height)[1] > MAX_FOCAL:
                continue
        except ValueError as error:
            print('scene %s excluded: %s' % (scene, error), flush=True)
            continue
        out.append((scene, width, height, matrix))
    return out


def session():
    work = ROOT
    root = work / 'hypersim_vga'
    root.mkdir(parents=True, exist_ok=True)
    hypersim.DOWNLOAD_CAP = hypersim.DISK_CAP = CAP
    disk = hypersim.DiskBudget(root, work, 0)
    disk.refresh()
    return root, disk, hypersim.RangeStore(root, disk)


def fetch(limit) -> int:
    import h5py
    install()
    root, disk, store = session()
    used, barred = excluded_volumes()
    rows, good, failed, started = [], 0, [], time.time()

    def report(finished=False, full=False):
        disk.write(root / 'frames.jsonl', ''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows).encode())
        status = {'done': good, 'planned': target, 'failed': failed, 'frames': len(rows), 'bytes': store.state['bytes'],
                  'cap': CAP, 'started': started, 'updated': time.time(), 'pid': os.getpid(), 'finished': finished, 'full': full}
        (ROOT / 'status.json').write_text(json.dumps(status) + '\n')

    full = False
    with store.session:
        public = hypersim.train_frames(hypersim.metadata(store, disk, hypersim.SPLIT))
        cameras = {r['scene_name']: r for r in hypersim.metadata(store, disk, hypersim.CAMERAS)}
        picked = candidates(public, cameras, used, barred)
        target = min(limit or len(picked), len(picked))
        print('%d tilted-lens scenes to use, taking %d' % (len(picked), target), flush=True)
        report()
        for scene, width, height, matrix in picked:
            if good >= target:
                break
            try:
                got = hypersim.fetch_scene(store, disk, h5py, scene, public[scene], width, height, matrix)
            except net.BudgetExceeded as error:
                full = True
                print('cap reached: %s' % error, flush=True)
                break
            except (OSError, RuntimeError, ValueError, KeyError, zipfile.BadZipFile) as error:
                failed.append(scene)
                print('scene %s skipped: %r' % (scene, error), flush=True)
                if len(failed) > 30:
                    print('too many failures: stopping', flush=True)
                    break
                continue
            if got:
                rows.extend(got)
                good += 1
                print('%d/%d scenes, %d frames, %.2f GB' % (good, target, len(rows), store.state['bytes'] / 1e9), flush=True)
                report()
    report(finished=True, full=full)
    print('done: %d scenes, %d frames, %.2f GB, %d skipped' % (good, len(rows), store.state['bytes'] / 1e9, len(failed)), flush=True)
    return 0 if good >= target or full else 1


def check(scene: str) -> int:
    """The renderer also releases each pixel's 3-D point and each camera's pose: they must agree with the matrices.

    The points are stored at half precision, so medians and the share of pixels within two are what is judged."""
    import h5py
    root, disk, store = session()
    with store.session:
        public = hypersim.train_frames(hypersim.metadata(store, disk, hypersim.SPLIT))
        cameras = {r['scene_name']: r for r in hypersim.metadata(store, disk, hypersim.CAMERAS)}
        width, height, matrix = pixel_from_ray(cameras[scene])
        remote = hypersim.SceneZip(store, '%s/%s.zip' % (hypersim.ASSETS, scene))
        with remote.z:
            camera, frame = hypersim.select_frames(scene, public[scene], remote.z)[0]
            base = '%s/images/scene_%s_geometry_hdf5/frame.%04d.' % (scene, camera, frame)
            points = read_array(remote, h5py, base + 'position.hdf5').astype(float)
            distance = read_array(remote, h5py, base + 'depth_meters.hdf5').astype(float)
            centre = read_array(remote, h5py, '%s/_detail/%s/camera_keyframe_positions.hdf5' % (scene, camera))[frame].astype(float)
            pose = read_array(remote, h5py, '%s/_detail/%s/camera_keyframe_orientations.hdf5' % (scene, camera))[frame].astype(float)
            text = hypersim.read_member(remote, '%s/_detail/metadata_scene.csv' % scene)[0].decode()
    metres = float(dict(line.split(',', 1) for line in text.strip().splitlines()[1:])['meters_per_asset_unit'])
    grid = resample(unshear(matrix, pose), width, height)
    offset = (points - centre) * metres
    released = offset @ np.linalg.inv(pose).T @ CV_FROM_GL                       # the released camera's own coordinates
    ok = np.isfinite(released).all(-1) & (distance > 0.1) & (distance <= 20)
    s = released[ok] @ matrix.T
    v, u = np.nonzero(ok)
    miss = np.hypot(s[:, 0] / s[:, 2] - u, s[:, 1] / s[:, 2] - v)
    ratio = np.abs(np.linalg.norm(offset[ok], axis=1) / distance[ok] - 1)
    # the prepared view itself: every output pixel's point must land on that pixel, at the depth we store
    left, _, right = np.linalg.svd(pose)
    true_axes = offset @ (left @ right) @ CV_FROM_GL
    virtual = true_axes[grid['nearest']] @ grid['rotation']
    stored = distance[grid['nearest']] * PLANAR_SCALE(grid['K'], W, H)
    good = np.isfinite(virtual).all(-1) & ok[grid['nearest']]
    spot = virtual[good] @ grid['K'].T
    ys, xs = np.nonzero(good)
    off = np.hypot(spot[:, 0] / spot[:, 2] - xs, spot[:, 1] / spot[:, 2] - ys)
    deeper = np.abs(virtual[good][:, 2] / stored[good] - 1)
    result = {'scene': scene, 'camera': camera, 'frame': int(frame), 'focal': round(grid['focal'], 1),
              'pose_stretch': np.round(np.linalg.svd(pose, compute_uv=False)[[0, -1]], 4).tolist(),
              'released_miss_px_median': round(float(np.median(miss)), 3), 'released_within_2px': round(float((miss < 2).mean()), 4),
              'distance_mismatch_median': round(float(np.median(ratio)), 5),
              'view_miss_px_median': round(float(np.median(off)), 3), 'view_within_2px': round(float((off < 2).mean()), 4),
              'view_depth_mismatch_median': round(float(np.median(deeper)), 5), 'view_pixels_judged': int(good.sum()),
              'bytes_downloaded_so_far': store.state['bytes']}
    result['passed'] = bool(result['released_miss_px_median'] < 0.6 and result['distance_mismatch_median'] < 0.005
                            and result['view_miss_px_median'] < 0.6 and result['view_depth_mismatch_median'] < 0.005)
    print(json.dumps(result))
    return 0 if result['passed'] else 1


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--limit', type=int, default=None, help='only this many scenes (a trial)')
    ap.add_argument('--check', metavar='SCENE', help='verify the camera model on one scene instead of preparing')
    a = ap.parse_args(argv[1:])
    return check(a.check) if a.check else fetch(a.limit)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
