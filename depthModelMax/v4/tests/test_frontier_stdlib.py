"""Mac-safe checks: no NumPy, Torch, model imports, or inference."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from depthModelMax.v4 import frontier, predict


class PredictContracts(unittest.TestCase):
    def test_camera_requires_complete_valid_calibration(self):
        self.assertIsNone(predict.parse_camera((None, None, None, None), 640, 480))
        self.assertEqual(predict.parse_camera((500, 510, 320, 240), 640, 480), (500, 510, 320, 240))
        for values in ((500, None, 320, 240), (float('inf'), 1, 1, 1), (1, 1, 641, 1), (0, 1, 1, 1)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                predict.parse_camera(values, 640, 480)

    def test_requires_a1_and_checksum_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {'kind': 'gpsd', 'name': 'A1', 'weights': 'model.pt',
                   'gpsd_spec': {'student': 'moge2_vitb_normal', 'global_calib': True, 'local': 'none'}}
            (root / 'config.json').write_text(json.dumps(cfg))
            with patch.object(predict, 'export_is_verified', return_value=True):
                self.assertEqual(predict.validate_export(root), cfg)
                cfg['name'] = 'A0'
                (root / 'config.json').write_text(json.dumps(cfg))
                with self.assertRaises(ValueError):
                    predict.validate_export(root)
            with patch.object(predict, 'export_is_verified', return_value=False), self.assertRaises(ValueError):
                predict.validate_export(root)


class FrontierContracts(unittest.TestCase):
    def test_json_safe_missing_score(self):
        self.assertEqual(frontier.json_safe({'score': float('inf'), 'x': [1, float('nan')]}), {'score': None, 'x': [1, None]})

    def test_table_rejects_unpaired_manifest(self):
        def result(model, ident):
            data = {'status': 'ok', 'identity': ident, 'depth_range_m': [0.1, 10], 'eigen_crop': True,
                    'expected_ids': [1], 'gt_excluded_ids': [], 'abs_rel': .2}
            return {'model': model, 'evaluation': {'unknown_native': {'sets': {'nyu_test': data}}},
                    'profiles': {}, 'hardware': {'gpu': 'same'}}
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'a.json', Path(tmp) / 'b.json'
            a.write_text(json.dumps(result('a1', 'one')))
            b.write_text(json.dumps(result('other', 'one')))
            self.assertIn('0.2000', frontier.render([a, b]))
            b.write_text(json.dumps(result('other', 'different')))
            with self.assertRaises(ValueError):
                frontier.render([a, b])


if __name__ == '__main__':
    unittest.main()
