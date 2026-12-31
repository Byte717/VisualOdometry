"""Augmentation keeps camera geometry: a source pixel, re-projected with the new K, finds its own depth."""
import unittest

import numpy as np

from research_reset.match import data


class Geometry(unittest.TestCase):
    def test_augment(self):
        v, u = np.mgrid[0:480, 0:640].astype(np.float32)
        depth = 2 + u / 400 + v / 700 + 0.2 * np.sin(u / 37) * np.cos(v / 29)       # smooth, not symmetric
        image = np.stack([u / 640, v / 480, 0 * u], -1).astype(np.float32)
        K = np.array([[560, 0, 311.0], [0, 555, 247.0], [0, 0, 1]], np.float32)
        uu, vv = np.meshgrid(np.arange(40, 600, 31), np.arange(40, 440, 29))
        src = np.stack([uu + 0.5, vv + 0.5, np.ones_like(uu)], 0).reshape(3, -1)       # pixel centres, x right, y down
        ray = np.linalg.inv(K) @ src
        errors, shifted = [], []
        for seed in range(30):
            _, out, K2 = data.augment(image, depth, K, np.random.default_rng(seed))
            flip = abs(K2[0, 2] - 320) > 0 and out[240, 100] > out[240, 540]          # depth grows to the right unless mirrored
            p = K2 @ (ray * np.array([[-1 if flip else 1], [1], [1]]))
            x, y = np.floor(p[0]).astype(int), np.floor(p[1]).astype(int)
            ok = (x >= 0) & (x < 640) & (y >= 0) & (y < 480)
            ok[ok] &= out[y[ok], x[ok]] > 0
            truth = depth[vv.ravel()[ok], uu.ravel()[ok]]
            errors.append(np.abs(out[y[ok], x[ok]] - truth) / truth)
            shifted.append(np.abs(out[y[ok], np.clip(x[ok] + 6, 0, 639)] - truth) / truth)
        errors, shifted = np.concatenate(errors), np.concatenate(shifted)
        print(f'    median mismatch {100 * np.median(errors):.3f} %, with K wrong by 6 px {100 * np.median(shifted):.3f} %')
        self.assertLess(float(np.median(errors)), 0.002)
        self.assertGreater(float(np.median(shifted)), 3 * float(np.median(errors)))


class Still(unittest.TestCase):
    def test_photo_kept_as_it_is(self):
        rng = np.random.default_rng(5)
        image = rng.random((480, 640, 3)).astype(np.float32)
        depth = 2 + rng.random((480, 640)).astype(np.float32)
        K = np.array([[560, 0, 311.0], [0, 555, 247.0], [0, 0, 1]], np.float32)
        for seed in range(30):
            usual, kept = np.random.default_rng(seed), np.random.default_rng(seed)
            data.augment(image, depth, K, usual)
            _, out, K2 = data.augment(image, depth, K, kept, still=True)
            mirrored = not np.array_equal(out, depth)
            np.testing.assert_array_equal(out, depth[:, ::-1] if mirrored else depth)      # no zoom, crop or border
            self.assertEqual((float(K2[0, 0]), float(K2[1, 1]), float(K2[1, 2])), (560.0, 555.0, 247.0))
            self.assertEqual(float(K2[0, 2]), 640 - 311.0 if mirrored else 311.0)
            self.assertEqual(usual.random(), kept.random())                               # later draws are unchanged


if __name__ == '__main__':
    unittest.main()
