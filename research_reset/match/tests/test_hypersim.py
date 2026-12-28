"""Synthetic geometry checks; no HDF5 files or network requests."""

import unittest

import numpy as np

from research_reset.match import hypersim


class HypersimGeometryTest(unittest.TestCase):
    def setUp(self):
        # OpenGL projection of a 6x4 camera with an off-centre principal point.
        self.projection = np.array([[4 / 3, 0, 5 / 12, 0],
                                    [0, 2.5, 3 / 8, 0],
                                    [0, 0, -1.002, -2.002],
                                    [0, 0, -1, 0]])

    def test_off_axis_projection_at_pixel_centres(self):
        K = hypersim.camera_matrix(self.projection, 6, 4)
        np.testing.assert_allclose(K, [[4, 0, 1.25], [0, 5, 2.25], [0, 0, 1]])
        point_gl = np.array([0.4, -0.2, -2, 1])
        clip = self.projection @ point_gl
        u, v = clip[:2] / clip[3]
        pixel = K @ np.array([0.4, 0.2, 2])
        np.testing.assert_allclose(pixel[:2] / pixel[2], [3 * (u + 1) - 0.5, 2 * (1 - v) - 0.5])

    def test_tilt_shift_with_non_z_perspective_divisor_is_rejected(self):
        self.projection[3, 1] = 0.03
        with self.assertRaisesRegex(ValueError, 'tilt-shift'):
            hypersim.camera_matrix(self.projection, 6, 4)

    def test_skew_and_translated_projections_are_rejected(self):
        for i, j, reason in ((0, 1, 'skew'), (0, 3, 'optical centre')):
            with self.subTest(reason=reason):
                P = self.projection.copy()
                P[i, j] = 0.03
                with self.assertRaisesRegex(ValueError, reason):
                    hypersim.camera_matrix(P, 6, 4)

    def test_oblique_rays_hit_a_plane_at_constant_z(self):
        K = np.array([[1.2, 0, 3], [0, 1.5, 1], [0, 0, 1]])
        y, x = np.indices((3, 5))
        # Build 3D points on a fronto-parallel plane, then measure their ranges.
        points = 14.125 * np.stack([(x - 3) / 1.2, (y - 1) / 1.5, np.ones_like(x)], axis=-1)
        distance = np.linalg.norm(points, axis=-1)
        self.assertGreater(distance[0, 0], 20)
        scale = hypersim.z_per_metre(K, 5, 3)
        np.testing.assert_array_equal(hypersim.distance_to_mm(distance, scale),
                                      np.full((3, 5), 14125, dtype=np.uint16))

    def test_invalid_ranges_and_millimetre_quantization(self):
        distance = np.array([[np.nan, np.inf, -np.inf, -2, 0, 0.0999, 0.1, 1.2346, 20, 20.0001]])
        depth = hypersim.distance_to_mm(distance, np.ones_like(distance))
        self.assertEqual(depth.dtype, np.uint16)
        np.testing.assert_array_equal(depth, [[0, 0, 0, 0, 0, 0, 100, 1235, 20000, 0]])

    def test_vga_grid_bounds_and_half_pixel_intrinsics(self):
        K = np.array([[710, 0, 574], [0, 700, 320], [0, 0, 1]])
        crop, sample, fitted = hypersim.vga_grid(1200, 720, K)
        self.assertEqual(crop, (slice(0, 720), slice(120, 1080)))
        native = np.arange(720 * 1200).reshape(720, 1200)
        sampled = native[sample]
        self.assertEqual(sampled.shape, (480, 640))
        np.testing.assert_array_equal(sampled[:2, :4], native[np.ix_([0, 2], [120, 122, 123, 125])])
        self.assertEqual(sampled[-1, -1], native[-1, 1079])
        point = np.array([0.2, -0.3, 1])
        u, v, _ = K @ point
        np.testing.assert_allclose(fitted @ point, [(u - 120 + 0.5) / 1.5 - 0.5,
                                                     (v + 0.5) / 1.5 - 0.5, 1])

    def test_portrait_crop_applies_same_rows_to_depth_and_k(self):
        K = np.array([[320, 0, 159.5], [0, 320, 179.5], [0, 0, 1]])
        crop, sample, fitted = hypersim.vga_grid(320, 360, K)
        self.assertEqual(crop, (slice(60, 300), slice(0, 320)))
        np.testing.assert_array_equal(sample[0].ravel()[:4], [60, 60, 61, 61])
        np.testing.assert_array_equal(sample[1].ravel()[:4], [0, 0, 1, 1])
        np.testing.assert_allclose(fitted, [[640, 0, 319.5], [0, 640, 239.5], [0, 0, 1]])


if __name__ == '__main__':
    unittest.main()
