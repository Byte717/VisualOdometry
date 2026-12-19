"""Raw-dataset -> DepthSample conversion primitives and the per-dataset specification of the MoGe-2 mixture.

Each conversion is pure (arrays in, DepthSample out) and unit-tested on synthetic fixtures with known geometry.
Reading the actual distributed files needs real samples to confirm paths/keys; those confirmations are listed as
`needs_real_sample_check` in `SPECS` and in DATASET_READINESS.md.  Nothing here claims a dataset is ready.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, Optional

import numpy as np

from research_reset.data import interface as DI


def png16_to_metres(raw: np.ndarray, metres_per_unit: float, invalid_values=(0,)) -> (np.ndarray, np.ndarray):
    """uint16 depth image -> (depth m float32, valid bool).  E.g. ARKitScenes/ScanNet++: 1 mm units, 0 invalid;
    Taskonomy depth_zbuffer: 1/512 m units, 65535 invalid."""
    raw = np.asarray(raw)
    valid = ~np.isin(raw, invalid_values)
    return np.where(valid, raw.astype(np.float32) * metres_per_unit, 0).astype(np.float32), valid


def disparity_to_depth(disp: np.ndarray, f_px: float, baseline_m: float, min_disp: float = 1e-6) -> (np.ndarray, np.ndarray):
    """Rectified stereo: z = f * B / d (planar depth of the left camera).  IRS, UnrealStereo4K-style labels."""
    valid = np.isfinite(disp) & (disp > min_disp)
    return np.where(valid, f_px * baseline_m / np.where(valid, disp, 1.0), 0).astype(np.float32), valid


def lidar_to_depth(points_cam: np.ndarray, K: np.ndarray, hw, min_z: float = 0.1) -> (np.ndarray, np.ndarray):
    """Project LiDAR points already expressed in the (undistorted, pinhole) camera frame to a sparse PLANAR depth
    map; when several points hit one pixel the nearest wins (z-buffer).  A2D2 / Argoverse 2 / Waymo style labels."""
    h, w = hw
    p = points_cam[points_cam[:, 2] > min_z]
    u = np.floor(K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2] + 0.5).astype(np.int64)
    v = np.floor(K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2] + 0.5).astype(np.int64)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z = u[ok], v[ok], p[ok, 2]
    depth = np.full((h, w), np.inf, dtype=np.float64)
    np.minimum.at(depth, (v, u), z)
    valid = np.isfinite(depth)
    return np.where(valid, depth, 0).astype(np.float32), valid


def transform_points(points_world: np.ndarray, T_cam_from_world: np.ndarray) -> np.ndarray:
    return points_world @ T_cam_from_world[:3, :3].T + T_cam_from_world[:3, 3]


def make_sample(rgb, depth, valid, K, depth_type, dataset, scene, sample_id, gt_source, camera=None, max_range=None, **meta) -> DI.DepthSample:
    s = DI.DepthSample(rgb=rgb, depth=depth.astype(np.float32), valid=valid, K=K, depth_type=depth_type, dataset=dataset,
                       scene=scene, camera=camera, sample_id=sample_id, gt_source=gt_source, gt_max_range_m=max_range,
                       split='train', exposure='training', meta=meta)
    return DI.to_planar(s)


@dataclasses.dataclass
class Spec:
    label_type: str                 # upstream MoGe-2 config label type (A synthetic, B SfM/scan, C LiDAR)
    weight: float                   # upstream MoGe-2 config sampling weight
    metric: bool                    # upstream `depth_unit` present
    raw_depth: str                  # distributed convention
    converter: str                  # primitive(s) used
    scene_key: str                  # grouping unit for splits
    deps: tuple = ()                # python packages beyond the shared environment
    notes: str = ''


SPECS: Dict[str, Spec] = {
    'A2D2': Spec('C', 0.8, True, 'LiDAR npz per frame (camera frame after undistortion)', 'lidar_to_depth', 'drive'),
    'ARKitScenes': Spec('B', 8.6, True, 'uint16 PNG mm (laser-scan render) + per-frame pincam intrinsics', 'png16_to_metres(1e-3)', 'visit_id',
                        notes='exclude V6-locked visits'),
    'Argoverse2': Spec('C', 7.4, True, 'LiDAR feather sweeps + ego/camera calibration', 'transform_points + lidar_to_depth', 'log_id',
                       deps=('pyarrow',), notes='exclude V6-locked logs; ring cameras pinhole after undistortion (V6 verified)'),
    'MegaDepth': Spec('C', 5.6, False, 'HDF5 float depth, SfM scale', 'h5 read (relative)', 'scene', deps=('h5py',)),
    'Taskonomy': Spec('B', 10.0, True, 'uint16 PNG depth_zbuffer 1/512 m, 65535 invalid (depth_euclidean is RANGE)', 'png16_to_metres(1/512, 65535)',
                      'building', notes="upstream sets finite_depth_mask='only_known'"),
    'Waymo': Spec('C', 6.4, True, 'range images / point clouds in TFRecords', 'transform_points + lidar_to_depth', 'segment',
                  deps=('tensorflow or waymo-open-dataset tools',)),
    'ScanNetpp': Spec('B', 4.8, True, 'mesh renders for undistorted DSLR / iPhone depth uint16 mm', 'png16_to_metres(1e-3)', 'scene_id',
                      notes='DSLR images are fisheye; undistortion required'),
    'BlendedMVS': Spec('B', 12.0, False, 'PFM depth, MVS scale', 'pfm read (relative)', 'scene'),
    'ObjaverseV1': Spec('A', 4.8, False, 'renders (object-centric)', 'renderer output', 'object_id'),
    'GTA-SfM': Spec('A', 2.8, True, 'HDF5 depth + poses', 'h5 read', 'sequence', deps=('h5py',)),
    'Hypersim': Spec('A', 5.0, True, 'HDF5 distance_from_camera = RANGE (m, asset units x scale)', 'h5 read + range->planar', 'scene',
                     deps=('h5py',), notes='range, not planar; non-standard per-scene camera tilt-shift in some scenes'),
    'IRS': Spec('A', 5.6, True, 'EXR disparity', 'disparity_to_depth', 'scene', deps=('OpenEXR or imageio[exr]',)),
    'KenBurns': Spec('A', 1.6, False, 'EXR depth', 'exr read', 'scene', deps=('OpenEXR',)),
    'MatrixCity': Spec('A', 1.3, True, 'EXR depth (cm)', 'exr read * 0.01', 'block', deps=('OpenEXR',)),
    'MidAir': Spec('A', 4.0, True, 'float16 PNG-encoded RANGE (m)', 'decode + range->planar', 'trajectory'),
    'MVS-Synth': Spec('A', 1.2, True, 'EXR depth', 'exr read', 'sequence', deps=('OpenEXR',)),
    'Structured3D': Spec('A', 4.8, True, 'uint16 PNG mm (perspective renders)', 'png16_to_metres(1e-3)', 'scene'),
    'Synthia': Spec('A', 1.2, True, 'uint16 PNG cm', 'png16_to_metres(1e-2)', 'sequence'),
    'TartanAir': Spec('A', 5.0, True, 'npy float32 planar depth (m)', 'np.load', 'environment/trajectory'),
    'UrbanSyn': Spec('A', 2.1, True, 'EXR depth', 'exr read', 'sequence', deps=('OpenEXR',)),
    'ApolloSynthetic': Spec('A', 4.0, True, 'PNG depth (format to confirm)', 'tbd', 'sequence'),
    'Synscapes': Spec('A', 2.0, True, 'EXR depth', 'exr read', 'image', deps=('OpenEXR',)),
    'UnrealStereo4K': Spec('A', 1.7, True, 'NPY disparity', 'disparity_to_depth', 'scene'),
    'EDEN': Spec('A', 1.2, False, 'MAT/NPY depth', 'tbd', 'scene'),
}


def published_weights() -> Dict[str, float]:
    return {k: v.weight for k, v in SPECS.items()}
