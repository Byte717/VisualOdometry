"""The tilted-lens resampling: an ordinary view out of a camera whose image plane leans."""
import unittest

import numpy as np

from research_reset.match import hypersim
from research_reset.match.remote import tilt_data as t

WIDTH, HEIGHT = 1024, 768


def leaning(lean_x: float, lean_y: float, shift: float = 0.0, focal: float = 900.0) -> np.ndarray:
    """A pixel-from-ray matrix whose divisor is lean_x X + lean_y Y + Z instead of Z."""
    K = np.array([[focal, 0, (WIDTH - 1) / 2], [0, focal, (HEIGHT - 1) / 2 + shift], [0, 0, 1.0]])
    return K @ np.array([[1, 0, 0], [0, 1, 0], [lean_x, lean_y, 1.0]])


class Tilt(unittest.TestCase):
    def test_an_ordinary_camera_is_left_as_it_is(self):
        rotation, focal = t.virtual_camera(leaning(0, 0), WIDTH, HEIGHT)
        np.testing.assert_allclose(rotation, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(focal, 900 * 639 / 1023, delta=0.5)        # the same view, at 640 wide

    def test_the_view_has_no_blank_edge_and_is_as_wide_as_can_be(self):
        matrix = leaning(0.2, -0.3, shift=120)
        rotation, focal = t.virtual_camera(matrix, WIDTH, HEIGHT)
        self.assertAlmostEqual(np.linalg.det(rotation), 1, places=12)
        x, y = np.meshgrid(np.arange(t.W, dtype=float), np.arange(t.H, dtype=float))
        sx, sy, front = t.project(matrix, rotation, focal, x, y)
        self.assertTrue(front)
        self.assertGreaterEqual(min(sx.min(), sy.min()), -1e-6)
        self.assertLessEqual(sx.max(), WIDTH - 1 + 1e-6)
        self.assertLessEqual(sy.max(), HEIGHT - 1 + 1e-6)
        wider = t.project(matrix, rotation, focal * 0.99, x, y)
        self.assertTrue(wider[0].min() < 0 or wider[1].min() < 0 or wider[0].max() > WIDTH - 1 or wider[1].max() > HEIGHT - 1)

    def test_a_wall_keeps_its_place_and_depth(self):
        """Points on a plane, seen by the leaning camera, project onto the view's pixels at the planar depth of the view."""
        matrix = leaning(0.15, 0.25, shift=-80)
        grid = t.resample(matrix, WIDTH, HEIGHT)
        u, v = np.meshgrid(np.arange(WIDTH, dtype=float), np.arange(HEIGHT, dtype=float))
        ray = np.tensordot(np.linalg.inv(matrix), np.stack([u, v, np.ones_like(u)]), axes=1)
        normal, offset = np.array([0.3, -0.2, 1.0]), 4.0
        points = ray * offset / np.tensordot(normal, ray, axes=1)
        distance = np.linalg.norm(points, axis=0)
        depth = distance[grid['nearest']] * hypersim.z_per_metre(grid['K'], t.W, t.H)
        x, y = np.meshgrid(np.arange(t.W, dtype=float), np.arange(t.H, dtype=float))
        view = np.stack([(x - grid['K'][0, 2]) / grid['focal'], (y - grid['K'][1, 2]) / grid['focal'], np.ones_like(x)])
        true = offset / np.tensordot(grid['rotation'].T @ normal, view, axes=1)      # the same wall in the view's axes
        self.assertLess(np.abs(depth / true - 1).max(), 2e-3)                        # nearest-pixel sampling

    def test_a_sheared_pose_is_undone(self):
        """world = pose @ camera with a sheared pose: the corrected matrix, fed true camera axes, hits the same pixels."""
        flip = t.CV_FROM_GL
        turn = np.linalg.qr(np.array([[1, 2, 0.5], [0.1, 1, 2], [2, 0.3, 1.0]]))[0]
        turn *= np.sign(np.linalg.det(turn))
        pose = turn @ np.array([[1.03, 0.02, 0.0], [0.02, 0.97, 0.01], [0.0, 0.01, 1.0]])
        matrix = leaning(0.05, -0.1)
        world = np.random.default_rng(0).normal(size=(50, 3)) * 0.3 + turn @ [0, 0, -4.0]      # in front, centre at 0
        released = (np.linalg.inv(pose) @ world.T).T @ flip
        true_axes = (turn.T @ world.T).T @ flip
        a, b = released @ matrix.T, true_axes @ t.unshear(matrix, pose).T
        np.testing.assert_allclose(b[:, :2] / b[:, 2:], a[:, :2] / a[:, 2:], rtol=1e-9)
        np.testing.assert_allclose(t.unshear(matrix, turn), matrix, rtol=1e-12, atol=1e-12)

    def test_too_narrow_a_view_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'too narrow'):
            t.resample(leaning(0, 0, focal=2000), WIDTH, HEIGHT)


if __name__ == '__main__':
    unittest.main()
