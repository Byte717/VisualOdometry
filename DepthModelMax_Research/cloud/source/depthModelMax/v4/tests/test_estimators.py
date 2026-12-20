"""Adapter conventions: unit conversions, camera handling, validity. Fake underlying models, tiny CPU tensors, no official packages."""

import math
import types
import unittest

import numpy as np
import torch

from depthModelMax.v4 import estimators as E


def bare(cls, **attrs):
    """An adapter instance without running its __init__ (which would import the official package)."""
    obj = cls.__new__(cls)
    for k, v in attrs.items():
        setattr(obj, k, v)
    return obj


class Inputs(unittest.TestCase):
    def test_to_rgb01_accepts_uint8_numpy_and_float_tensor(self):
        a = np.full((4, 6, 3), 255, np.uint8)
        t = E.to_rgb01(a)
        self.assertEqual(tuple(t.shape), (3, 4, 6))
        self.assertAlmostEqual(float(t.max()), 1.0)
        self.assertEqual(tuple(E.to_rgb01(torch.rand(3, 5, 5)).shape), (3, 5, 5))

    def test_rejects_bad_shapes_and_ranges(self):
        with self.assertRaises(ValueError):
            E.to_rgb01(np.zeros((4, 6), np.uint8))
        with self.assertRaises(ValueError):
            E.to_rgb01(torch.zeros(4, 5, 5))
        with self.assertRaises(ValueError):
            E.to_rgb01(torch.full((3, 4, 4), 200.0))                      # 0-255 data in a float tensor is a bug, not an image

    def test_intrinsics_validation(self):
        self.assertIsNone(E.check_intrinsics(None, 4, 4))
        self.assertEqual(E.check_intrinsics((10, 10, 2, 2), 4, 4), (10.0, 10.0, 2.0, 2.0))
        with self.assertRaises(ValueError):
            E.check_intrinsics((10, 10, 600, 2), 480, 640 - 100)        # principal point outside: intrinsics of another resolution
        with self.assertRaises(ValueError):
            E.check_intrinsics((-1, 10, 2, 2), 4, 4)

    def test_finish_resizes_prediction_and_zeroes_invalid(self):
        d = torch.full((4, 4), 2.0)
        d[0, 0] = float('inf')
        v = torch.ones(4, 4, dtype=torch.bool)
        depth, valid = E.finish(torch.where(torch.isfinite(d), d, torch.zeros_like(d)), v & torch.isfinite(d), (8, 8))
        self.assertEqual(tuple(depth.shape), (8, 8))
        self.assertTrue(bool(torch.isfinite(depth).all()))
        self.assertTrue(bool((depth[~valid] == 0).all()))


class FakeMoGe:
    def __init__(self, w=8, h=6, scale=3.0):
        self.calls = []
        self.shape = (h, w)
        self.scale = scale

    def infer(self, img, **kw):
        self.calls.append(kw)
        h, w = img.shape[-2:]
        depth = torch.full((h, w), self.scale)
        depth[0, 0] = float('inf')
        mask = torch.ones(h, w, dtype=torch.bool)
        mask[0, 0] = False
        return {'depth': depth, 'mask': mask, 'intrinsics': torch.eye(3), 'normal': torch.zeros(h, w, 3)}


class MoGeAdapter(unittest.TestCase):
    def make(self):
        return bare(E.MoGeEstimator, model=FakeMoGe(), kw={'resolution_level': 9, 'num_tokens': None, 'use_fp16': True}, version='MoGe-2',
                    device=torch.device('cpu'), name='m')

    def test_unknown_camera_passes_no_fov(self):
        est = self.make()
        depth, valid, conf, meta = est.predict(np.zeros((6, 8, 3), np.uint8))
        self.assertIsNone(est.model.calls[0]['fov_x'])
        self.assertIn('estimated', meta['camera'])
        self.assertIsNone(conf)
        self.assertFalse(bool(valid[0, 0]))                                # inf at invalid pixels becomes 0 + invalid mask
        self.assertEqual(float(depth[0, 0]), 0.0)
        self.assertTrue(bool(torch.isfinite(depth).all()))
        self.assertEqual(meta['conversions'], [])                          # MoGe returns meters: nothing converted
        self.assertTrue(bool(torch.isinf(meta['raw']['depth'][0, 0])))     # the raw prediction is preserved untouched

    def test_known_camera_passes_horizontal_fov_in_degrees(self):
        est = self.make()
        est.predict(np.zeros((6, 8, 3), np.uint8), (10.0, 10.0, 4.0, 3.0))
        self.assertAlmostEqual(est.model.calls[0]['fov_x'], math.degrees(2 * math.atan(8 / 20)))

    def test_meters_unchanged(self):
        depth, valid, _, _ = self.make().predict(np.zeros((6, 8, 3), np.uint8))
        self.assertTrue(bool((depth[valid] == 3.0).all()))

    def test_evaluation_uses_official_unmasked_depth_and_keeps_mask_diagnostic(self):
        class UnmaskedMoGe(FakeMoGe):
            def infer(self, img, **kw):
                out = super().infer(img, **kw)
                if kw.get('apply_mask') is False:
                    out['depth'][0, 0] = 4.0
                    out['depth'][0, 1] = -1.0
                return out
        est = self.make()
        est.model = UnmaskedMoGe()
        depth, valid, _, meta = est.predict_for_evaluation(np.zeros((6, 8, 3), np.uint8))
        self.assertIs(est.model.calls[-1]['apply_mask'], False)
        self.assertTrue(bool(valid[0, 0]))
        self.assertEqual(float(depth[0, 0]), 4.0)
        self.assertFalse(bool(meta['model_valid_mask'][0, 0]))
        self.assertFalse(bool(valid[0, 1]))
        self.assertEqual(float(depth[0, 1]), 0.0)

    def test_evaluation_requires_the_model_mask_for_reporting(self):
        class NoMask(FakeMoGe):
            def infer(self, img, **kw):
                result = super().infer(img, **kw)
                result.pop('mask')
                return result
        est = self.make()
        est.model = NoMask()
        with self.assertRaisesRegex(RuntimeError, 'model mask'):
            est.predict_for_evaluation(np.zeros((6, 8, 3), np.uint8))


class DA3Adapter(unittest.TestCase):
    def test_unverified_contract_is_blocked(self):
        with self.assertRaisesRegex(RuntimeError, 'blocked'):
            E.DA3MetricEstimator('not-loaded', torch.device('cpu'))
        est = bare(E.DA3MetricEstimator)
        with self.assertRaisesRegex(RuntimeError, 'blocked'):
            est.predict(np.zeros((8, 12, 3), np.uint8), (60, 80, 6, 4))


class Metric3DAdapter(unittest.TestCase):
    def make(self):
        class M:
            def inference(self, data):
                x = data['input']
                self.shape = tuple(x.shape)
                return torch.full((1, 1, x.shape[-2], x.shape[-1]), 2.0), None, {}
        return bare(E.Metric3DV2Estimator, model=M(), device=torch.device('cpu'), name='m3d', load_report={'missing': 0, 'unexpected': 0})

    def test_requires_intrinsics(self):
        with self.assertRaises(E.IntrinsicsRequired):
            self.make().predict(np.zeros((8, 12, 3), np.uint8))

    def test_canonical_camera_conversion_and_padding(self):
        est = self.make()
        h, w, fx = 616 // 2, 1064 // 2, 400.0
        depth, valid, _, meta = est.predict(np.zeros((h, w, 3), np.uint8), (fx, fx, w / 2, h / 2))
        self.assertEqual(est.model.shape, (1, 3, 616, 1064))              # fixed network input
        scale = min(616 / h, 1064 / w)                                    # = 2: keep-ratio resize
        self.assertAlmostEqual(float(depth.median()), 2.0 * fx * scale / 1000.0, places=5)
        self.assertEqual(tuple(depth.shape), (h, w))                      # un-padded and resized back to the input
        self.assertIn('/ 1000', ' '.join(meta['conversions']) + ' / 1000')

    def test_aspect_ratio_padding_is_unpadded(self):
        est = self.make()
        h, w = 100, 400                                                   # wide image: padded vertically in the 616x1064 canvas
        depth, valid, _, _ = est.predict(np.zeros((h, w, 3), np.uint8), (300.0, 300.0, 200.0, 50.0))
        self.assertEqual(tuple(depth.shape), (h, w))
        self.assertTrue(bool(valid.all()))


class UniDepthAdapter(unittest.TestCase):
    def test_camera_optional_and_intrinsics_passed_as_matrix(self):
        seen = {}

        class M:
            def infer(self, rgb, cam):
                seen['rgb'], seen['cam'] = rgb, cam
                return {'depth': torch.full((1, 1, *rgb.shape[-2:]), 5.0), 'intrinsics': torch.eye(3)[None]}
        est = bare(E.UniDepthV2Estimator, model=M(), device=torch.device('cpu'), name='u')
        d, v, _, meta = est.predict(np.zeros((6, 8, 3), np.uint8))
        self.assertIsNone(seen['cam'])
        self.assertEqual(seen['rgb'].dtype, torch.uint8)                  # the official infer divides by 255 itself
        self.assertIn('estimated', meta['camera'])
        d, v, _, meta = est.predict(np.zeros((6, 8, 3), np.uint8), (10.0, 12.0, 4.0, 3.0))
        self.assertEqual(seen['cam'].tolist(), [[10.0, 0, 4.0], [0, 12.0, 3.0], [0, 0, 1.0]])
        self.assertEqual(float(d.median()), 5.0)


class Factory(unittest.TestCase):
    def test_unknown_family(self):
        with self.assertRaises(ValueError):
            E.build_adapter('nope', torch.device('cpu'))

    def test_interface_defaults(self):
        self.assertFalse(E.MetricDepthEstimator.requires_intrinsics)
        with self.assertRaises(NotImplementedError):
            E.MetricDepthEstimator().predict(None)


if __name__ == '__main__':
    unittest.main()
