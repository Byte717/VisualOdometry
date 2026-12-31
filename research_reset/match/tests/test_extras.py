import unittest

import numpy as np

from research_reset.match import extras as x

K = np.array([[500., 0, 80], [0, 500, 60], [0, 0, 1]])


def scene():
    u = np.arange(160, dtype=np.float64)
    depth = np.tile(2 + u / 160, (120, 1))
    depth[30:80, 40:100] = 1.0                                              # a box in front of a tilted wall
    return depth, np.ones_like(depth, bool)


class Measures(unittest.TestCase):
    def test_boundaries_are_perfect_for_the_truth_and_blind_to_scale(self):
        depth, valid = scene()
        self.assertAlmostEqual(x.boundary_f1(depth, depth, valid), 1.0)
        self.assertAlmostEqual(x.boundary_f1(3 * depth, depth, valid), 1.0)
        self.assertEqual(x.boundary_f1(np.full_like(depth, 2.0), depth, valid), 0.0)

    def test_normals_of_the_truth_and_of_a_wall_facing_the_camera(self):
        depth, valid = scene()
        self.assertLess(x.normal_angle(depth, depth, valid, K), 1e-4)
        wall = np.full((120, 160), 2.0)
        tilted = x.normals(wall, K)
        np.testing.assert_allclose(np.abs(tilted[..., 2]), 1.0, atol=1e-9)
        self.assertGreater(x.normal_angle(wall, depth, valid, K), 1.0)


if __name__ == '__main__':
    unittest.main()
