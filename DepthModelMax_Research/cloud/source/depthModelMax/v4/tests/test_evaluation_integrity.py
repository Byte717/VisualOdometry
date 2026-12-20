"""Tiny CPU tensor regression tests; execute only on Lambda, not during macOS repair."""
import math
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from depthModelMax.v4.estimators import Prediction
from depthModelMax.v4.evaluation import evaluate_set, evaluate_sets


class FakeSet:
    def __init__(self, name, key):
        self.name, self.score_key, self.kind = name, key, 'dev'
        self.dataset, self.meta = 'nyu', {'dataset': 'nyu', 'height': 8, 'width': 8}
        self.rows = np.array([0, 1])
        self.scenes = ['one', 'two']
        self.depth_range, self.eigen_crop = (0.1, 10), False

    def intrinsics(self):
        return None

    def identity(self):
        return {'name': self.name, 'rows': [0, 1]}

    def open(self):
        rgb = np.stack([np.zeros((8, 8, 3), np.uint8), np.ones((8, 8, 3), np.uint8)])
        return rgb, np.full((2, 8, 8), 2, dtype=np.float32)


class FakeEstimator:
    requires_intrinsics = False

    def __init__(self, bad=None):
        self.bad = bad

    def predict(self, image, intrinsics=None):
        h, w = image.shape[-2:]
        depth, valid = torch.full((h, w), 3.0), torch.ones((h, w), dtype=torch.bool)
        if float(image.max()) > 0:
            if self.bad == 'invalid':
                valid[:] = False
            elif self.bad == 'nan':
                depth[:] = math.nan
            elif self.bad == 'shape':
                depth = depth[:-1]
        return Prediction(depth, valid, None, {})


class Coverage(unittest.TestCase):
    def test_ordinary_metrics_unchanged(self):
        out = evaluate_set(FakeEstimator(), FakeSet('nyu', 'nyu'), 'native', 'unknown', torch.device('cpu'), extra=False)
        self.assertEqual(out['status'], 'ok')
        self.assertEqual(out['expected_ids'], [0, 1])
        self.assertAlmostEqual(out['abs_rel'], 0.5)

    def test_missing_invalid_nonfinite_and_bad_shape_disqualify(self):
        sets = [FakeSet(k, k) for k in ('nyu', 'diode_indoor', 'diode_outdoor')]
        for bad in ('invalid', 'nan', 'shape'):
            out = evaluate_sets(FakeEstimator(bad), sets, 'native', 'unknown', torch.device('cpu'), extra=False)
            self.assertTrue(math.isinf(out['score']))
            self.assertEqual(out['sets']['nyu']['coverage']['missing_ids'], [1])

    def test_missing_domain_is_not_a_score(self):
        out = evaluate_sets(FakeEstimator(), [FakeSet('nyu', 'nyu')], 'native', 'unknown', torch.device('cpu'), extra=False)
        self.assertTrue(math.isinf(out['score']))

    def test_unmasked_depth_scores_all_images_and_reports_model_mask(self):
        class Unmasked(FakeEstimator):
            def predict_for_evaluation(self, image, intrinsics=None):
                h, w = image.shape[-2:]
                depth = torch.full((h, w), 3.0)
                valid = torch.ones((h, w), dtype=torch.bool)
                model_mask = torch.ones_like(valid)
                model_mask[0, 0] = False
                return Prediction(depth, valid, None, {'model_valid_mask': model_mask})
        result = evaluate_set(Unmasked('invalid'), FakeSet('nyu', 'nyu'), 'native', 'unknown', torch.device('cpu'), extra=False)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['expected_ids'], [0, 1])
        self.assertEqual(result['coverage']['scored'], 2)
        self.assertAlmostEqual(result['model_mask_valid_fraction'], 63 / 64)
        self.assertAlmostEqual(result['per_image'][0]['model_mask_valid_fraction'], 63 / 64)
        self.assertAlmostEqual(result['abs_rel'], 0.5)

    def test_unmasked_nonpositive_depth_still_disqualifies_image(self):
        class InvalidRaw(FakeEstimator):
            def predict_for_evaluation(self, image, intrinsics=None):
                h, w = image.shape[-2:]
                depth = torch.full((h, w), 3.0)
                valid = torch.ones((h, w), dtype=torch.bool)
                if float(image.max()) > 0:
                    depth[0, 0], valid[0, 0] = 0.0, False
                return Prediction(depth, valid, None, {'model_valid_mask': torch.ones_like(valid)})
        result = evaluate_set(InvalidRaw(), FakeSet('nyu', 'nyu'), 'native', 'unknown', torch.device('cpu'), extra=False)
        self.assertEqual(result['status'], 'incomplete')
        self.assertEqual(result['coverage']['missing_ids'], [1])
        self.assertEqual(result['coverage']['failures'][0]['reason'], 'invalid prediction on GT-valid pixels')


if __name__ == '__main__':
    unittest.main()
