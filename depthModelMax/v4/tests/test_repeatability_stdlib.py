"""Lightweight diagnostic tests; no NumPy, Torch, model, GPU, or subprocess execution."""

import contextlib
import io
import math
import os
import unittest
from unittest.mock import patch

from depthModelMax.v4 import repeatability


class RepeatabilityDiagnostic(unittest.TestCase):
    def test_pairwise_statistics_and_thresholds(self):
        result = repeatability.summarize_relative([0.0, 0.002, 0.003, 0.01, 0.02])
        self.assertEqual(result['pixels'], 5)
        self.assertEqual(result['max'], 0.02)
        self.assertEqual(result['median'], 0.003)
        self.assertAlmostEqual(result['mean'], 0.007)
        self.assertAlmostEqual(result['p99'], 0.0196)
        self.assertEqual(result['fraction_gt_0_2_percent'], 0.6)
        self.assertEqual(result['fraction_gt_1_percent'], 0.2)

    def test_invalid_or_empty_differences_cannot_be_reported(self):
        for values in ([], [-0.1], [math.nan], [math.inf]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                repeatability.summarize_relative(values)

    def test_macos_refuses_before_any_diagnostic_or_model_import(self):
        with patch.object(repeatability.sys, 'platform', 'darwin'), \
                patch.object(repeatability, 'run_diagnostic') as diagnostic, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(repeatability.main(1, 'repeatability'), 2)
            diagnostic.assert_not_called()

    def test_linux_selects_the_physical_gpu_and_forces_offline_before_diagnostic(self):
        with patch.object(repeatability.sys, 'platform', 'linux'), \
                patch.dict(os.environ, {'MAX_GPU_UUIDS': 'stale'}), \
                patch.object(repeatability, 'run_diagnostic', return_value=0) as diagnostic:
            self.assertEqual(repeatability.main(3, 'repeatability', '--gpu', '1'), 0)
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '1')
            self.assertEqual(os.environ['MAX_GPU_IDS'], '1')
            self.assertEqual(os.environ['HF_HUB_OFFLINE'], '1')
            self.assertNotIn('MAX_GPU_UUIDS', os.environ)
            diagnostic.assert_called_once_with(1)


if __name__ == '__main__':
    unittest.main()
