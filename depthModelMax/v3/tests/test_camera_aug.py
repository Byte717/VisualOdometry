"""Camera intrinsics under every image transform used in training, and the zoom label policy.

Pure-Python part (runs anywhere): the pinhole updates of ``depthModelMax.v2.camera`` that V3's data pipeline uses
(crop, flip, resize, camera zoom) keep a fixed 3-D point consistent with its new pixel position, so depth (a
property of the scene) never needs to change for these transforms.
Lambda part: ``TrainDataset`` on a synthetic cache of a known plane: after random crop / flip / camera zoom the
returned depth equals the plane intersection computed from the returned intrinsics.

    python -m unittest depthModelMax.v3.tests.test_camera_aug -v
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from depthModelMax.v2 import camera as cam
from depthModelMax.v3.config import zoom_mode_for
from depthModelMax.v3.tests._common import lambda_only

K = (518.86, 519.47, 325.58, 253.74)
POINTS = [(0.3, -0.2, 2.0), (-1.0, 0.5, 4.0), (2.0, 1.0, 9.5)]


class PinholeTests(unittest.TestCase):
    def test_crop(self):
        for X in POINTS:
            u, v = cam.project(K, *X)
            u2, v2 = cam.project(cam.crop(K, 40, 30), *X)
            self.assertAlmostEqual(u2, u - 40, places=9)
            self.assertAlmostEqual(v2, v - 30, places=9)

    def test_flip_mirrors_the_scene(self):
        W = 640
        for X, Y, Z in POINTS:
            u, v = cam.project(K, X, Y, Z)
            u2, v2 = cam.project(cam.flip(K, W), -X, Y, Z)
            self.assertAlmostEqual(u2, (W - 1) - u, places=9)
            self.assertAlmostEqual(v2, v, places=9)

    def test_resize_pixel_centre_convention(self):
        sx, sy = 0.6, 0.8
        for X in POINTS:
            u, v = cam.project(K, *X)
            u2, v2 = cam.project(cam.scale(K, sx, sy), *X)
            self.assertAlmostEqual(u2, sx * (u + 0.5) - 0.5, places=9)
            self.assertAlmostEqual(v2, sy * (v + 0.5) - 0.5, places=9)

    def test_zoom_changes_focal_not_depth(self):
        """A camera zoom (crop a window, resize it up) is a longer focal length; the 3-D point and its depth stay."""
        win, out = (100, 80, 320, 240), (480, 640)
        Kz = cam.zoom(K, win, out)
        self.assertAlmostEqual(Kz[0] / K[0], 2.0, places=9)
        for X, Y, Z in POINTS:
            u, v = cam.project(Kz, X, Y, Z)
            r = cam.ray(Kz, u, v)
            self.assertAlmostEqual(r[0] * Z, X, places=9)        # back-projection with the new K gives the same point
            self.assertAlmostEqual(r[1] * Z, Y, places=9)

    def test_ray_has_unit_z_so_depth_is_optical_axis(self):
        r = cam.ray(K, 10.0, 20.0)
        self.assertEqual(r[2], 1.0)
        euclid = math.sqrt(sum(c * c for c in r))
        self.assertGreater(euclid, 1.0)                          # distance along the ray = Z * |r| > Z off-axis

    def test_label_policy(self):
        self.assertEqual(zoom_mode_for('direct'), 'canonical')
        self.assertEqual(zoom_mode_for('geometry'), 'camera')


@lambda_only
class DatasetIntrinsicsTests(unittest.TestCase):
    """Synthetic plane cache -> TrainDataset items; depth must match the plane through the returned intrinsics."""

    def make_cache(self, root: Path, H=384, W=512, n=4):
        import numpy as np
        d = root / 'nyu' / 'train'
        d.mkdir(parents=True)
        Kc = cam.intrinsics_for({'dataset': 'nyu', 'height': H, 'width': W})
        v, u = np.mgrid[0:H, 0:W].astype(np.float64)
        nrm, a = np.array([0.2, -0.5, 0.84]), 2.0
        nrm = nrm / np.linalg.norm(nrm)
        den = nrm[0] * (u - Kc[2]) / Kc[0] + nrm[1] * (v - Kc[3]) / Kc[1] + nrm[2]
        depth = np.where(den > 0.05, a / np.maximum(den, 1e-6), 0).astype(np.float32)
        depth = np.where((depth > 0.001) & (depth < 10), depth, 0)
        rgb = np.lib.format.open_memmap(d / 'rgb.npy', 'w+', np.uint8, (n, H, W, 3))
        rgb[:] = (np.random.default_rng(0).random((n, H, W, 3)) * 255).astype(np.uint8)
        dep = np.lib.format.open_memmap(d / 'depth.npy', 'w+', np.float16, (n, H, W))
        dep[:] = depth.astype(np.float16)
        del rgb, dep
        (d / 'manifest.jsonl').write_text(''.join(json.dumps({'index': i, 'scene': f'block{i:03d}',
                                                              'source': f'images/train/nyu_{i:04d}.png'}) + '\n' for i in range(n)))
        (d / 'meta.json').write_text(json.dumps({'cache_version': 1, 'dataset': 'nyu', 'split': 'train', 'count': n,
                                                 'height': H, 'width': W, 'domain': 'indoor', 'min_depth': 0.001,
                                                 'max_depth': 10.0, 'official_eval': False}))
        (d / 'COMPLETE').write_text('1')
        return d, nrm, a

    def test_crop_flip_zoom_keep_plane_depth(self):
        import numpy as np
        from depthModelMax.v2.data.dataset import TrainDataset, build_splits
        with tempfile.TemporaryDirectory() as tmp:
            _, nrm, a = self.make_cache(Path(tmp))
            train, _, _ = build_splits(Path(tmp), ['nyu'], val_fraction=0.25, seed=0)
            cam_ds = TrainDataset(train, (336, 448), augment=True, scale_aug=0.35, scale_aug_prob=1.0, zoom_mode='camera')
            can_ds = TrainDataset(train, (336, 448), augment=True, scale_aug=0.35, scale_aug_prob=1.0, zoom_mode='canonical')
            for i in range(len(cam_ds)):
                item = cam_ds[i]
                fx, fy, cx, cy = item['camera'].tolist()
                d = item['depth'][0].numpy().astype(np.float64)
                H, W = d.shape
                v, u = np.mgrid[0:H, 0:W].astype(np.float64)
                best = None
                for sgn in (1.0, -1.0):            # the flip is random: one orientation must match
                    den = sgn * nrm[0] * (u - cx) / fx + nrm[1] * (v - cy) / fy + nrm[2]
                    m = (d > 0) & (den > 0.1)
                    rel = float(np.median(np.abs(a / np.maximum(den[m], 1e-6) - d[m]) / d[m]))
                    best = rel if best is None else min(best, rel)
                self.assertLess(best, 0.01, f'item {i}: camera zoom changed scene depth')
                # same item with the canonical relabel: identical pixels, depth / s, focal length kept
                other = can_ds[i]
                self.assertTrue(bool((other['rgb'] == item['rgb']).all()))
                f2 = other['camera'].tolist()
                eff = math.sqrt((fx * fy) / (f2[0] * f2[1]))
                d2 = other['depth'][0].numpy().astype(np.float64)
                mm = (d > 0) & (d2 > 0)
                self.assertLess(float(np.median(np.abs(d2[mm] * eff - d[mm]) / d[mm])), 0.01)


if __name__ == '__main__':
    unittest.main()
