"""Small CPU fixtures for the Lambda evaluation runtime."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from depthModelMax.v4.estimators import Prediction
from depthModelMax.v5 import adapters, benchmark


class BenchRuntimeTests(unittest.TestCase):
    def test_retry_retains_exact_invalid_pixel_and_does_not_repredict_complete_rows(self):
        class Estimator:
            requires_intrinsics = False

            def predict(self, rgb, camera):
                calls.append(rgb)
                return Prediction(torch.ones(8, 8), valid.clone(), None, {})

        valid = torch.ones(8, 8, dtype=torch.bool)
        rgb = np.zeros((2, 8, 8, 3), dtype=np.uint8)
        depth = np.ones((2, 8, 8), dtype=np.float32)
        dataset = SimpleNamespace(name='eth3d_final', depth_range=(.1, 100.), rows=[210, 211],
                                  scenes={210: 'courtyard', 211: 'hall'}, eigen_crop=False,
                                  identity=lambda: {'archive_sha256': 'a' * 64})
        calls = []
        previous = {'id': 210, 'scene': 'courtyard', 'abs_rel': .05, 'rmse': .05, 'd1': 1.,
                    'gt_valid_pixels': 64, 'pred_valid_fraction': .9999999403953552}
        device = torch.device('cpu')
        run = lambda: benchmark.evaluate(Estimator(), dataset, 'native', 'unknown', device,
                                         reuse={210: previous}, recovery=True)
        with patch.object(benchmark, 'sample_reader', return_value=benchmark.nullcontext(None)), \
                patch.object(benchmark, '_unpack', side_effect=lambda es, row, reader: (rgb[0], depth[0], None)):
            valid[0, 0] = False
            broken = run()
            self.assertEqual(broken['expected_ids'], [210, 211])
            self.assertEqual(broken['per_image'], [previous])
            failure, = broken['coverage']['failures']
            self.assertEqual((failure['id'], failure['type'], failure['invalid_pixels']), (211, 'ValueError', 1))
            self.assertEqual(broken['status'], 'incomplete')
            valid[0, 0] = True
            repaired = run()
        self.assertEqual(len(calls), 2)
        self.assertEqual(repaired['status'], 'ok')
        self.assertEqual([row['id'] for row in repaired['per_image']], [210, 211])

    def test_parity_snapshots_intrinsics_before_upstream_mutates_them(self):
        camera = torch.eye(3)

        class Upstream:
            def infer(self, rgb, k):
                k[0, 2] = 12
                return 'official output'

        class Estimator:
            device = torch.device('cpu')

            def predict(self, rgb, K):
                return upstream.infer(rgb, camera)

        upstream = Upstream()
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        pred, (args, _, raw) = adapters._call_and_capture(Estimator(), image, None, upstream, 'infer')
        self.assertEqual(pred, raw)
        self.assertEqual(camera[0, 2], 12)
        self.assertEqual(args[1][0, 2], 0)


if __name__ == '__main__':
    unittest.main()
