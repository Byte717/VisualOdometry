"""Camera transforms are exact pinhole updates; depth is never blended with invalid pixels; normals. Tiny CPU tensors."""

import math
import unittest

import torch

from depthModelMax.v4 import geometry as G


def pix(K, P):
    return G.project(K, *P)


class CameraTransforms(unittest.TestCase):
    K = (500.0, 510.0, 321.5, 241.0)
    P = (0.3, -0.2, 2.5)

    def test_crop(self):
        u, v = pix(self.K, self.P)
        u2, v2 = pix(G.crop(self.K, 40, 30), self.P)
        self.assertAlmostEqual(u2, u - 40)
        self.assertAlmostEqual(v2, v - 30)

    def test_flip_maps_pixel_centres(self):
        W = 640
        u, v = pix(self.K, self.P)
        u2, v2 = pix(G.flip(self.K, W), (-self.P[0], self.P[1], self.P[2]))      # mirrored scene point
        self.assertAlmostEqual(u2, (W - 1) - u)
        self.assertAlmostEqual(v2, v)

    def test_resize_keeps_pixel_centre_convention(self):
        u, v = pix(self.K, self.P)
        sx, sy = 0.5, 0.4
        u2, v2 = pix(G.scale(self.K, sx, sy), self.P)
        self.assertAlmostEqual(u2 + 0.5, sx * (u + 0.5))
        self.assertAlmostEqual(v2 + 0.5, sy * (v + 0.5))

    def test_zoom_equals_crop_then_resize(self):
        a = G.zoom(self.K, (50, 20, 200, 150), (300, 400))
        b = G.scale(G.crop(self.K, 50, 20), 400 / 200, 300 / 150)
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y)

    def test_round_trip_resize_is_identity(self):
        K2 = G.scale(G.scale(self.K, 0.5, 0.25), 2.0, 4.0)
        for x, y in zip(K2, self.K):
            self.assertAlmostEqual(x, y)

    def test_resize_to_uses_independent_axes(self):
        K = G.resize_to(self.K, (480, 640), (384, 528))        # aspect not exactly preserved (rounding to a patch multiple)
        self.assertAlmostEqual(K[0] / self.K[0], 528 / 640)
        self.assertAlmostEqual(K[1] / self.K[1], 384 / 480)

    def test_fov(self):
        self.assertAlmostEqual(G.fov_x_deg((500.0, 500.0, 320, 240), 640), math.degrees(2 * math.atan(0.64)))

    def test_camera_features_never_fabricate(self):
        f, known = G.camera_features(None, 480, 640)
        self.assertFalse(known)
        self.assertEqual(float(f.abs().sum()), 0.0)
        f, known = G.camera_features((500.0, 500.0, 320.0, 240.0), 480, 640)
        self.assertTrue(known)
        self.assertEqual(float(f[-1]), 1.0)
        self.assertAlmostEqual(float(f[0]), math.log(500 / 640), places=6)


class MaskedResize(unittest.TestCase):
    def test_invalid_pixels_never_blend(self):
        d = torch.full((1, 1, 8, 8), 4.0)
        v = torch.ones(1, 1, 8, 8, dtype=torch.bool)
        d[..., :4] = 0.0
        v[..., :4] = False
        out, ok = G.masked_depth_resize(d, v, (4, 4), 'mean')
        self.assertTrue(bool((out[ok] == 4.0).all()))                # exact: no value pulled towards 0
        self.assertEqual(float(ok[..., :2].float().sum()), 0.0)      # all-invalid cells stay invalid
        self.assertEqual(float(ok[..., 2:].float().mean()), 1.0)

    def test_min_valid_fraction(self):
        d = torch.full((1, 1, 4, 4), 3.0)
        v = torch.zeros(1, 1, 4, 4, dtype=torch.bool)
        v[..., 0, 0] = True                                           # 1 of 4 pixels in the (2x2) cell
        out, ok = G.masked_depth_resize(d, v, (2, 2), 'mean', min_valid=0.5)
        self.assertFalse(bool(ok[0, 0, 0, 0]))
        out, ok = G.masked_depth_resize(d, v, (2, 2), 'mean', min_valid=0.25)
        self.assertTrue(bool(ok[0, 0, 0, 0]))
        self.assertAlmostEqual(float(out[0, 0, 0, 0]), 3.0)

    def test_edge_safe_discards_occlusion_boundary_cells(self):
        d = torch.ones(1, 1, 4, 4)
        d[..., :2] = 1.0
        d[..., 2:] = 5.0                                              # a depth discontinuity inside the cells of a 1x2 resize
        v = torch.ones(1, 1, 4, 4, dtype=torch.bool)
        out_mean, ok_mean = G.masked_depth_resize(d, v, (1, 1), 'mean')
        out_safe, ok_safe = G.masked_depth_resize(d, v, (1, 1), 'edge_safe')
        self.assertTrue(bool(ok_mean.all()))                          # mean would invent depth 3 at the boundary
        self.assertAlmostEqual(float(out_mean), 3.0)
        self.assertFalse(bool(ok_safe.any()))                         # edge_safe refuses to

    def test_upsample_is_nearest_and_exact(self):
        d = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
        out, ok = G.masked_depth_resize(d, torch.ones_like(d, dtype=torch.bool), (4, 4))
        self.assertEqual(sorted(set(out.flatten().tolist())), [1.0, 2.0, 3.0, 4.0])
        self.assertTrue(bool(ok.all()))

    def test_nonfinite_and_zero_are_invalid(self):
        d = torch.ones(1, 1, 4, 4)
        d[..., 0, 0] = float('nan')
        d[..., 1, 1] = 0.0
        out, ok = G.masked_depth_resize(d, torch.ones_like(d, dtype=torch.bool), (4, 4))
        self.assertFalse(bool(ok[0, 0, 0, 0]) or bool(ok[0, 0, 1, 1]))
        self.assertTrue(bool(torch.isfinite(out).all()))

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            G.masked_depth_resize(torch.ones(1, 1, 2, 2), torch.ones(1, 1, 2, 2, dtype=torch.bool), (1, 1), 'bilinear')


class Normals(unittest.TestCase):
    def plane(self, nx, nz, H=16, W=20, K=(30.0, 30.0, 10.0, 8.0)):
        v, u = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing='ij')
        # plane nx*X + nz*Z = c  ->  Z = c / (nx*(u-cx)/fx + nz)
        z = 4.0 / (nx * (u - K[2]) / K[0] + nz)
        return z[None, None], torch.tensor([K])

    def test_fronto_parallel_plane_faces_camera(self):
        d, K = self.plane(0.0, 1.0)
        n, v = G.normals_from_depth(d, K)
        self.assertTrue(bool(v[..., 2:-2, 2:-2].all()))
        self.assertTrue(torch.allclose(n[0, :, 8, 10], torch.tensor([0.0, 0.0, -1.0]), atol=1e-5))

    def test_tilted_plane_normal(self):
        nx, nz = 0.6, 0.8
        d, K = self.plane(nx, nz)
        n, v = G.normals_from_depth(d, K)
        want = torch.tensor([nx, 0.0, nz])
        want = -want if float((want * torch.tensor([0.0, 0.0, 1.0])).sum()) > 0 else want
        self.assertTrue(torch.allclose(n[0, :, 8, 10], want / want.norm(), atol=2e-2))
        err = G.angular_error_deg(n, n)
        self.assertLess(float(err[v[:, 0]].max()), 0.1)

    def test_no_normals_across_a_depth_jump(self):
        d = torch.full((1, 1, 12, 12), 2.0)
        d[..., 6:] = 8.0
        n, v = G.normals_from_depth(d, torch.tensor([[20.0, 20.0, 6.0, 6.0]]))
        self.assertFalse(bool(v[0, 0, 5, 6]) or bool(v[0, 0, 6, 6]))

    def test_invalid_depth_is_invalid(self):
        d = torch.full((1, 1, 8, 8), 2.0)
        d[..., 3, 3] = 0.0
        n, v = G.normals_from_depth(d, torch.tensor([[20.0, 20.0, 4.0, 4.0]]))
        self.assertFalse(bool(v[0, 0, 3, 3]))
        self.assertTrue(bool(torch.isfinite(n).all()))


if __name__ == '__main__':
    unittest.main()
