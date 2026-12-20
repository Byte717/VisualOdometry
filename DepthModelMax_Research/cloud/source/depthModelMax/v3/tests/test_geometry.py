"""Camera-ray geometry, plane intersections, invalid-plane masking, normals, convex upsampling (torch, CPU).
Lambda only (``train_v3.sh`` runs it before any GPU work).

    V3_LAMBDA_TESTS=1 python -m unittest depthModelMax.v3.tests.test_geometry -v
"""

from __future__ import annotations

import math
import unittest

from depthModelMax.v3.tests._common import lambda_only


@lambda_only
class GeometryTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        from depthModelMax.v3 import geometry as G
        self.G = G
        self.K = torch.tensor([[60.0, 62.0, 41.5, 27.5]])

    def test_rays_formula(self):
        r = self.G.rays(self.K, (56, 84), (56, 84))
        self.assertEqual(tuple(r.shape), (1, 3, 56, 84))
        self.assertAlmostEqual(float(r[0, 0, 10, 20]), (20 - 41.5) / 60.0, places=5)
        self.assertAlmostEqual(float(r[0, 1, 10, 20]), (10 - 27.5) / 62.0, places=5)
        self.assertTrue(bool((r[:, 2] == 1).all()))

    def test_rays_on_a_coarser_grid_use_pixel_centres(self):
        r = self.G.rays(self.K, (28, 42), (56, 84))
        self.assertAlmostEqual(float(r[0, 0, 0, 0]), (0.5 - 41.5) / 60.0, places=5)   # u = 2 j + 0.5

    def test_fronto_parallel_and_floor_planes(self):
        torch = self.torch
        ray = self.G.rays(self.K, (56, 84), (56, 84))
        n = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]])
        lz, valid = self.G.plane_log_depth(n, torch.tensor([[math.log(2.0), math.log(1.5)]]), ray, 0.02,
                                           math.log(0.05), math.log(300.0))
        self.assertTrue(torch.allclose(lz[0, 0], torch.full_like(lz[0, 0], math.log(2.0))))
        self.assertTrue(bool(valid[0, 0].all()))
        y = ray[0, 1]
        self.assertTrue(bool((valid[0, 1] == ((y > 0.02) & (1.5 / y.clamp_min(1e-9) <= 300))).all()))
        m = valid[0, 1]
        self.assertTrue(torch.allclose(lz[0, 1][m].exp(), 1.5 / y[m], rtol=1e-4))

    def test_invalid_planes_are_masked_and_finite(self):
        torch = self.torch
        ray = self.G.rays(self.K, (8, 8), (56, 84))
        n = torch.tensor([[[0.0, 0.0, -1.0]]])          # facing away: behind the camera on every ray
        lz, valid = self.G.plane_log_depth(n, torch.zeros(1, 1), ray, 0.02, math.log(0.05), math.log(300.0))
        self.assertFalse(bool(valid.any()))
        self.assertTrue(bool(torch.isfinite(lz).all()))
        self.assertTrue(bool((lz <= math.log(300.0) + 1e-6).all()))

    def test_gradients_finite_near_grazing(self):
        torch = self.torch
        ray = self.G.rays(self.K, (8, 8), (56, 84))
        v = torch.tensor([[[0.0, 1.0, 0.001]]], requires_grad=True)
        n = v / v.norm(dim=-1, keepdim=True)
        off = torch.zeros(1, 1, requires_grad=True)
        lz, valid = self.G.plane_log_depth(n, off, ray, 0.02, math.log(0.05), math.log(300.0))
        lz.sum().backward()
        self.assertTrue(bool(torch.isfinite(v.grad).all() and torch.isfinite(off.grad).all()))

    def test_backproject_project_roundtrip(self):
        torch = self.torch
        z = torch.rand(1, 1, 6, 7) * 5 + 0.5
        P = self.G.backproject(z, self.K, (6, 7))
        uv = self.G.project(P, self.K)
        v, u = self.G.pixel_centres(6, 7, (6, 7))
        self.assertTrue(torch.allclose(uv[0, 0], u, atol=1e-4))
        self.assertTrue(torch.allclose(uv[0, 1], v, atol=1e-4))
        self.assertTrue(torch.allclose(P[:, 2:], z))                 # Z component is the optical-axis depth

    def test_z_from_distance(self):
        torch = self.torch
        z = torch.rand(1, 1, 6, 7) + 1
        r = self.G.rays(self.K, (6, 7), (6, 7))
        d = z * r.norm(dim=1, keepdim=True)
        self.assertTrue(torch.allclose(self.G.z_from_distance(d, self.K, (6, 7)), z, atol=1e-5))

    def test_normals_of_a_plane(self):
        torch = self.torch
        n = torch.tensor([0.3, -0.4, 0.866])
        n = n / n.norm()
        ray = self.G.rays(self.K, (56, 84), (56, 84))
        z = (2.0 / (n.view(1, 3, 1, 1) * ray).sum(1, keepdim=True))
        nn_, valid = self.G.normals_from_depth(z, self.K)
        ang = self.G.angular_error_deg(nn_, n.view(1, 3, 1, 1).expand_as(nn_))[valid[:, 0]]
        self.assertLess(float(ang.max()), 0.5)

    def test_camera_updates_match_v2(self):
        torch = self.torch
        from depthModelMax.v2 import camera as cam
        k = tuple(self.K[0].tolist())
        self.assertTrue(torch.allclose(self.G.scale_camera(self.K, 0.5, 0.75)[0], torch.tensor(cam.scale(k, 0.5, 0.75))))
        self.assertTrue(torch.allclose(self.G.flip_camera(self.K, 84)[0], torch.tensor(cam.flip(k, 84))))

    def test_convex_upsample(self):
        torch = self.torch
        from depthModelMax.v3.layers import ConvexUpsample
        up = ConvexUpsample(4)
        x = torch.full((1, 1, 5, 6), 1.7)
        y = up(x, torch.randn(1, 4, 5, 6))
        self.assertEqual(tuple(y.shape), (1, 1, 10, 12))
        self.assertTrue(torch.allclose(y, torch.full_like(y, 1.7), atol=1e-5))     # constants are preserved at borders too
        torch.nn.init.normal_(up.mask[-1].weight)
        x = torch.randn(1, 1, 5, 6)
        y = up(x, torch.randn(1, 4, 5, 6))
        self.assertLessEqual(float(y.max()), float(x.max()) + 1e-5)                 # convex: no overshoot
        self.assertGreaterEqual(float(y.min()), float(x.min()) - 1e-5)

    def test_masked_mean_and_resize(self):
        torch = self.torch
        from depthModelMax.v3.layers import masked_mean, resize_mask
        x = torch.arange(16.0).view(1, 1, 4, 4)
        m = torch.zeros(1, 1, 4, 4)
        m[..., :2, :] = 1
        self.assertAlmostEqual(float(masked_mean(x, m)), float(x[..., :2, :].mean()))
        self.assertEqual(tuple(resize_mask(m, (2, 2)).shape), (1, 1, 2, 2))


if __name__ == '__main__':
    unittest.main()
