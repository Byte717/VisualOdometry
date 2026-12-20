"""Intrinsics under image transforms (depthModelMax.v2.camera). Standard library only.

  python3 -m unittest depthModelMax.v2.tests.test_camera -v

Every transform is checked against projection: transforming K must move a projected 3D point exactly where
the same image transform moves its pixel, and the 3D point (hence the depth) never changes.
"""

from __future__ import annotations

import math
import unittest

from depthModelMax.v2 import camera as cam

K0 = (518.8579, 519.4696, 325.5824, 253.7362)
POINTS = [(0.3, -0.2, 2.0), (-1.1, 0.4, 3.5), (0.0, 0.0, 1.0), (2.5, 1.7, 9.0)]


class CameraTests(unittest.TestCase):
    def close(self, a, b, tol=1e-9):
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, delta=tol)

    def test_crop_moves_pixels_not_points(self):
        K = cam.crop(K0, 17, 9)
        for X, Y, Z in POINTS:
            u, v = cam.project(K0, X, Y, Z)
            self.close(cam.project(K, X, Y, Z), (u - 17, v - 9))

    def test_resize_uses_pixel_centres(self):
        sx, sy = 512 / 640, 384 / 480
        K = cam.scale(K0, sx, sy)
        for X, Y, Z in POINTS:
            u, v = cam.project(K0, X, Y, Z)
            self.close(cam.project(K, X, Y, Z), ((u + 0.5) * sx - 0.5, (v + 0.5) * sy - 0.5))
        self.close(cam.resize_to(K0, (480, 640), (384, 512)), K)

    def test_flip_mirrors_the_scene(self):
        W = 448
        K = cam.flip(K0, W)
        for X, Y, Z in POINTS:
            u, v = cam.project(K0, X, Y, Z)
            self.close(cam.project(K, -X, Y, Z), (W - 1 - u, v))     # mirrored point, same depth Z

    def test_padding(self):
        self.close(cam.pad(K0), K0)                                    # bottom/right padding: K unchanged
        self.close(cam.pad(K0, 3, 5), (K0[0], K0[1], K0[2] + 3, K0[3] + 5))

    def test_zoom_is_crop_then_resize_and_keeps_depth(self):
        window, out = (40, 30, 392, 294), (336, 448)
        K = cam.zoom(K0, window, out)
        s = (448 / 392, 336 / 294)
        for X, Y, Z in POINTS:
            u, v = cam.project(K0, X, Y, Z)
            self.close(cam.project(K, X, Y, Z), ((u - 40 + 0.5) * s[0] - 0.5, (v - 30 + 0.5) * s[1] - 0.5))
        self.assertAlmostEqual(K[0] / K0[0], s[0])                     # focal scales with magnification

    def test_rays_are_invariant_to_the_image_transform(self):
        K = cam.flip(cam.zoom(K0, (12, 8, 600, 450), (336, 448)), 448)
        X, Y, Z = POINTS[1]
        u, v = cam.project(K, X, Y, Z)
        rx, ry, _ = cam.ray(K, u, v)
        self.assertAlmostEqual(rx, X / Z)
        self.assertAlmostEqual(ry, Y / Z)

    def test_dataset_calibrations_at_cache_resolution(self):
        for name, (h, w) in {'nyu': (384, 512), 'diode': (384, 512), 'hypersim': (384, 512), 'vkitti2': (384, 1264)}.items():
            K = cam.intrinsics_for({'dataset': name, 'height': h, 'width': w})
            cal = cam.CALIBRATION[name]
            self.assertAlmostEqual(K[0], cal.fx * w / cal.width)
            self.assertAlmostEqual(K[1], cal.fy * h / cal.height)
            hfov = 2 * math.degrees(math.atan((w / 2) / K[0]))
            self.assertTrue(40 < hfov < 100, (name, hfov))
        self.assertIsNone(cam.intrinsics_for({'dataset': 'unknown', 'height': 10, 'width': 10}))
        self.assertEqual(cam.quality_for({'dataset': 'hypersim'}), 'nominal')
        self.assertEqual(cam.quality_for({'dataset': 'nope'}), 'missing')

    def test_focal_lengths_differ_across_datasets(self):
        f = {n: cam.intrinsics_for({'dataset': n, 'height': 384, 'width': 1264 if n == 'vkitti2' else 512})[0]
             for n in cam.CALIBRATION}
        self.assertAlmostEqual(f['nyu'], 415.1, places=1)
        self.assertAlmostEqual(f['diode'], 443.4, places=1)
        self.assertGreater(f['vkitti2'] / f['diode'], 1.6)            # why camera conditioning matters


if __name__ == '__main__':
    unittest.main()
