"""Check independently measured targets without using any model predictions."""

import numpy as np
import pandas as pd

from research_reset.prep.av2 import Argoverse2
from research_reset.evaluation.metrics import DEPTH_BINS
from .acquire import HERE, RAW, save_json
from .supervision import verified
from .train import manifest, read_arrays


def shift_left(z, fraction):
    """Test spatial specificity by misregistering one observation, without wraparound."""
    shifted = np.full_like(z, np.inf)
    dx = round(z.shape[1] * fraction)
    shifted[:, :-dx] = z[:, dx:]
    return shifted


def av2_projection(row, staged):
    """Independent inverse-rigid composition and direct two-grid rasterization."""
    city_log = RAW/'av2'/row['scene']
    intr, sensor, pose = Argoverse2(None, RAW)._calib(row['scene'])
    camera, frame_time = row['info']['cam'], row['info']['cam_ts']
    calibration = intr.loc[camera]
    camera_pose = pose(frame_time)
    extrinsic = sensor[camera]
    height, width = int(calibration.height_px), int(calibration.width_px)
    nh, nw = staged[0].shape
    hashes = []
    for instant, z in zip((row['info']['lidar_ts'], row['secondary_sweep_ns']), staged):
        if not pose.t[0] <= instant <= pose.t[-1] or not pose.t[0] <= frame_time <= pose.t[-1]:
            raise ValueError('AV2 pose time outside observations')
        points = pd.read_feather(city_log/'lidar'/f'{instant}.feather', columns=['x', 'y', 'z']).to_numpy()
        if not np.isfinite(points).all():
            raise ValueError('Nonfinite AV2 source points')
        sweep = pose(instant)
        city = np.einsum('ij,nj->ni', sweep[:3, :3], points) + sweep[:3, 3]
        ego = np.einsum('ji,nj->ni', camera_pose[:3, :3], city - camera_pose[:3, 3])
        xyz = np.einsum('ji,nj->ni', extrinsic[:3, :3], ego - extrinsic[:3, 3])
        x, y, depth = xyz[xyz[:, 2] > .1].T
        u = np.floor(calibration.fx_px * x / depth + calibration.cx_px + .5).astype(np.int64)
        v = np.floor(calibration.fy_px * y / depth + calibration.cy_px + .5).astype(np.int64)
        ok = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        grid = np.full((nh, nw), np.inf, np.float32)
        coords = (((v[ok] + .5) / height * nh).astype(int), ((u[ok] + .5) / width * nw).astype(int))
        np.minimum.at(grid, coords, depth[ok].astype(np.float32))
        joint = np.isfinite(z) & np.isfinite(grid)
        mismatch = int(np.count_nonzero(np.isfinite(z) != np.isfinite(grid)))
        max_depth_difference = float(np.max(np.abs(z[joint] - grid[joint])))
        if mismatch or max_depth_difference > .001:
            raise ValueError(f'Projection disagrees: {row["id"]}, {instant}, {mismatch}, {max_depth_difference}')
        hashes.append(dict(pose_ns=int(instant), camera_offset_ms=(instant-frame_time)/1e6,
                           matching_pixels=int(joint.sum()), differing_support=mismatch,
                           max_depth_difference_m=max_depth_difference))
    return hashes


def coverage_by_depth(primary, secondary, clean):
    strata = []
    shared = np.isfinite(secondary) & (secondary > 0)
    for low, high in zip(DEPTH_BINS, DEPTH_BINS[1:]):
        support = (primary >= low) & (primary < high)
        strata.append(dict(min_m=low, max_m=high if np.isfinite(high) else None,
                           primary=int(support.sum()), shared=int((support & shared).sum()),
                           removed=int((support & ~np.isfinite(clean)).sum())))
    return strata


def main(argc: int, *argv: str) -> int:
    result = []
    for row in manifest():
        if row['role'] != 'train':
            continue
        _, z, other, _ = read_arrays(row)
        sparse = row['dataset'] == 'Argoverse2'
        clean, _, _, _, qa = verified(z, other, sparse)
        _, _, _, _, shifted = verified(z, shift_left(other, .05), sparse)
        check = av2_projection(row, (z, other)) if sparse else None
        result.append(dict(id=row['id'], dataset=row['dataset'], aligned=qa,
                           shifted_5pct=shifted, reprojected=check,
                           by_depth=coverage_by_depth(z, other, clean)))
    save_json(HERE/'supervision_audit_with_range.json', result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
