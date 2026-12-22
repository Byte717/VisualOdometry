"""Real-file readers for the pilot datasets (session 3): Hypersim and TartanAir.

Everything here was written against REAL files (see research_reset/manifests/real_samples_s3.json) and every convention is
asserted by a check in `scripts/s3_validate_real.py`.  Nothing is inferred from documentation alone where a check exists.

Hypersim (CC BY-SA 3.0)
  * `depth_meters.hdf5` (float16) is Euclidean distance to the optical centre (RANGE), NaN where no surface was hit.
  * camera rays: `M_cam_from_uv` (metadata_camera_parameters.csv) maps screen coordinates (u, v, 1), u in [-1, 1] left->right,
    v in [-1, 1] bottom->top at pixel centres, to an OpenGL camera-space ray (camera looks along -z, y up).
    Some scenes (tilt-shift) have a non-affine map; the rays are then those of a standard pinhole camera K viewing through a
    small virtual rotation R_q (RQ decomposition of N^-1).  Samples are expressed in that virtual pinhole frame c' = R_q c, in which
    planar depth, intrinsics and normals are mutually consistent and MoGe's pinhole assumption is exact.
  * `normal_cam.hdf5`: OpenGL camera frame; converted with diag(1, -1, -1) to OpenCV, then rotated by R_q.
TartanAir (BSD-3-Clause per the Hugging Face dataset card)
  * depth `.npy`: planar z-depth in metres (float16-quantised values stored as float32); sky = 16128 (float16 saturation) -> +inf here;
    pinhole fx = fy = 320, principal point at the image centre of a 640x480 image, i.e. (319.5, 239.5) in 0-based pixel-centre coordinates.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image

from research_reset.data import interface as DI

TARTANAIR_SKY_M = 10000.0          # anything at or above this is the saturated sky sentinel (observed: exactly 16128 m)


def _h5(path: Path) -> np.ndarray:
    import h5py
    with h5py.File(path, 'r') as f:
        return f['dataset'][:]


def hypersim_camera(csv_path: Path, scene: str) -> Dict:
    for row in csv.DictReader(open(csv_path)):
        if row['scene_name'] == scene:
            M = np.array([[float(row[f'M_cam_from_uv_{i}{j}']) for j in range(3)] for i in range(3)])
            return {'M_gl': M, 'W': int(float(row['settings_output_img_width'])), 'H': int(float(row['settings_output_img_height'])),
                    'meters_per_asset_unit': float(row['settings_units_info_meters_scale'])}
    raise KeyError(scene)


def hypersim_pinhole(M_gl: np.ndarray, W: int, H: int, *, allow_skew=False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (K, R_q, N): pinhole intrinsics (pixels, 0-based pixel-centre convention), the virtual rotation R_q (original OpenCV
    camera -> virtual pinhole camera) and N with  ray_cv(px, py) ∝ N @ [px + .5, py + .5, 1]  (px, py: 0-based pixel indices)."""
    from scipy.linalg import rq
    F = np.diag([1.0, -1.0, -1.0])                                    # OpenGL -> OpenCV camera axes
    B = np.array([[2.0 / W, 0, -1.0], [0, -2.0 / H, 1.0], [0, 0, 1.0]])   # continuous pixel coords -> (u, v, 1)
    N = F @ M_gl @ B
    if (N @ np.array([W / 2, H / 2, 1.0]))[2] < 0:
        N = -N                                                         # rays point forward
    K, Rq = rq(np.linalg.inv(N))
    D = np.diag(np.sign(np.diag(K)))
    K, Rq = K @ D, D @ Rq
    if np.linalg.det(Rq) < 0:
        raise ValueError('improper rotation in ray-matrix factorisation')
    K = K / K[2, 2]
    K0 = K.copy(); K0[0, 2] -= 0.5; K0[1, 2] -= 0.5                    # continuous -> 0-based centre convention used by DI / moge_format
    if not allow_skew:
        if abs(K[0, 1]) > 1e-6 * K[0, 0]:
            raise ValueError(f'skew {K[0, 1]}')
        K0[0, 1] = 0.0
    return K0, Rq, N


def hypersim_rays(N: np.ndarray, Rq: np.ndarray, W: int, H: int) -> np.ndarray:
    """Unit rays in the ORIGINAL OpenCV camera frame, (H, W, 3)."""
    px, py = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    r = np.stack([px, py, np.ones_like(px)], -1) @ N.T
    return r / np.linalg.norm(r, axis=-1, keepdims=True)


def load_hypersim(root: Path, scene: str, frame: int, cam: str = 'cam_00', rgb: str = 'tonemap', *,
                  rectify_skew=False):
    """-> (DepthSample [planar depth in the virtual pinhole frame], extras{normal_gt (virtual OpenCV frame), entity, range, K_naive})."""
    root = Path(root)
    cp = hypersim_camera(root / 'metadata_camera_parameters.csv', scene)
    W, H = cp['W'], cp['H']
    K, Rq, N = hypersim_pinhole(cp['M_gl'], W, H, allow_skew=rectify_skew)
    g = root / scene / 'images' / f'scene_{cam}_geometry_hdf5' / f'frame.{frame:04d}.'
    rng = _h5(Path(str(g) + 'depth_meters.hdf5')).astype(np.float32)          # float16 on disk
    have_extras = Path(str(g) + 'normal_cam.hdf5').exists() and Path(str(g) + 'render_entity_id.hdf5').exists()   # validation-only files
    nrm = _h5(Path(str(g) + 'normal_cam.hdf5')).astype(np.float32) if have_extras else None
    ent = _h5(Path(str(g) + 'render_entity_id.hdf5')) if have_extras else None
    img = np.array(Image.open(root / scene / 'images' / f'scene_{cam}_final_preview' / f'frame.{frame:04d}.{rgb}.jpg').convert('RGB'))
    assert img.shape[:2] == rng.shape == (H, W), (img.shape, rng.shape, (H, W))
    valid = np.isfinite(rng)
    rays = hypersim_rays(N, Rq, W, H)
    z_virtual = np.where(valid, rng * (rays @ Rq.T)[..., 2], 0).astype(np.float32)     # planar depth along the virtual optical axis
    nrm_virtual = (nrm * np.array([1.0, -1.0, -1.0], dtype=np.float32)) @ Rq.T.astype(np.float32) if have_extras else None
    skew = float(K[0, 1])
    if rectify_skew and abs(skew) > 1e-6 * K[0, 0]:
        import cv2

        rectified = K.copy()
        rectified[0, 1] = 0.
        transform = rectified @ np.linalg.inv(K)
        # Both rasters use the same virtual camera and optical axis. Change
        # pixel coordinates only; keep axial depth and mask nearest-sampled.
        img = cv2.warpPerspective(img, transform, (W, H), flags=cv2.INTER_LINEAR)
        z_virtual = cv2.warpPerspective(z_virtual, transform, (W, H), flags=cv2.INTER_NEAREST)
        valid = cv2.warpPerspective(valid.astype(np.uint8), transform, (W, H), flags=cv2.INTER_NEAREST) > 0
        if have_extras:
            nrm_virtual = cv2.warpPerspective(nrm_virtual, transform, (W, H), flags=cv2.INTER_NEAREST)
            ent = cv2.warpPerspective(ent.astype(np.float64), transform, (W, H), flags=cv2.INTER_NEAREST,
                                      borderValue=-1).astype(ent.dtype)
        K = rectified
    elif rectify_skew:
        K[0, 1] = 0.
    s = DI.DepthSample(rgb=img, depth=z_virtual, valid=valid, K=K, depth_type='planar', dataset='Hypersim', scene=scene, camera=cam,
                       sample_id=f'Hypersim/{scene}/{cam}/{frame:04d}', gt_source='synthetic', split='train', exposure='training',
                       meta={'raw_depth_type': 'range', 'virtual_rotation_deg': float(np.degrees(np.arccos(np.clip((np.trace(Rq) - 1) / 2, -1, 1)))),
                             'meters_per_asset_unit': cp['meters_per_asset_unit'], 'rgb_variant': rgb})
    if rectify_skew:
        s.meta['original_skew_px'] = skew
    return s, {'normal_gt': nrm_virtual, 'entity': ent, 'range': rng, 'Rq': Rq, 'rays_orig': rays, 'K_standard': 886.81}


def load_tartanair(root: Path, env: str, level: str, traj: str, frame: int):
    root = Path(root)
    d = np.load(root / env / level / traj / 'depth_left' / f'{frame:06d}_left_depth.npy').astype(np.float32)
    img = np.array(Image.open(root / env / level / traj / 'image_left' / f'{frame:06d}_left.png').convert('RGB'))
    assert img.shape[:2] == d.shape == (480, 640), (img.shape, d.shape)
    sky = d >= TARTANAIR_SKY_M
    valid = np.isfinite(d) & (d > 0) & ~sky
    K = DI.K_from_vector([320.0, 320.0, 319.5, 239.5])
    s = DI.DepthSample(rgb=img, depth=np.where(valid, d, 0).astype(np.float32), valid=valid, K=K, depth_type='planar', dataset='TartanAir',
                       scene=f'{env}/{level}/{traj}', camera='left', sample_id=f'TartanAir/{env}/{level}/{traj}/{frame:06d}', gt_source='synthetic',
                       split='train', exposure='training', meta={'sky_pixels': int(sky.sum()), 'sky_sentinel_max': float(d.max())})
    return s, {'sky': sky, 'raw': d}


# ------------------------------------------------------------------------------------------------ geometry checks
def ransac_plane_inliers(points: np.ndarray, tol_rel: float = 0.01, iters: int = 300, seed: int = 0) -> float:
    """Fraction of `points` (N, 3) within `tol_rel * median(z)` of the best RANSAC plane."""
    rng = np.random.default_rng(seed)
    n = len(points)
    tol = tol_rel * float(np.median(points[:, 2]))
    best = 0
    for _ in range(iters):
        p = points[rng.choice(n, 3, replace=False)]
        nv = np.cross(p[1] - p[0], p[2] - p[0])
        nn = np.linalg.norm(nv)
        if nn < 1e-9:
            continue
        nv /= nn
        d = np.abs((points - p[0]) @ nv)
        best = max(best, int((d < tol).sum()))
    return best / n


def planar_vs_range_test(depth: np.ndarray, valid: np.ndarray, K: np.ndarray, n_sub: int = 6000, seed: int = 0) -> Dict[str, float]:
    """Interpret `depth` as planar z-depth and as Euclidean range; report the best-plane inlier fraction for each hypothesis.
    The correct hypothesis yields flat floors/walls as planes; the wrong one bends them (up to 1/cos(half-FOV) at the corners)."""
    h, w = depth.shape
    v, u = np.nonzero(valid)
    rs = np.random.default_rng(seed)
    sel = rs.choice(len(u), min(n_sub, len(u)), replace=False)
    u, v = u[sel], v[sel]
    d = depth[v, u].astype(np.float64)
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(d)], -1)
    p_planar = ray * d[:, None]
    p_range = ray / np.linalg.norm(ray, axis=-1, keepdims=True) * d[:, None]
    return {'planar_inliers': ransac_plane_inliers(p_planar, seed=seed), 'range_inliers': ransac_plane_inliers(p_range, seed=seed)}
