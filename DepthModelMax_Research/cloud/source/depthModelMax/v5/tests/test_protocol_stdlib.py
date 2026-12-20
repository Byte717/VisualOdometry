import unittest

from depthModelMax.v5 import protocol


def example():
    return {'duration_hours': 72, 'ablations': list('ABCDEFGH'),
            'baselines': ['moge3', 'da3_metric', 'unidepthv2', 'metric3dv2'], 'principal_seeds': [0, 1, 2],
            'selection': {'metric': 'abs_rel', 'domain_weighting': 'equal', 'domain_regression_limit_relative': .05,
                          'paired_bootstrap': True, 'efficiency_accuracy_margin_relative': .05, 'latency_speedup_min': 2},
            'splits': [{'name': role, 'role': role, 'previously_used_for_decisions': False,
                        'manifest_sha256': 'a' * 64, 'depth_convention': 'planar meters',
                        'pretraining_overlap_status': 'unknown', 'image_ids': [role], 'scene_ids': [role]}
                       for role in ('train', 'development', 'final')]}


class ProtocolTests(unittest.TestCase):
    def test_valid_declaration_and_stable_hash(self):
        m = example()
        self.assertEqual(protocol.validate(m), [])
        self.assertEqual(protocol.digest(m), protocol.digest(dict(reversed(list(m.items())))))

    def test_contamination_and_missing_requirements_are_rejected(self):
        m = example()
        m['splits'][2]['image_ids'] = ['train']
        m['splits'][2]['previously_used_for_decisions'] = True
        m['principal_seeds'] = [1, 1]
        m['ablations'].remove('F')
        errors = protocol.validate(m)
        self.assertTrue(any('overlaps' in e for e in errors))
        self.assertTrue(any('informed decisions' in e for e in errors))
        self.assertTrue(any('seeds' in e for e in errors))
        self.assertTrue(any('ablations' in e for e in errors))

    def test_invalid_duration_and_nonfinite_threshold(self):
        m = example()
        m['duration_hours'] = 4
        m['selection']['latency_speedup_min'] = float('inf')
        self.assertGreaterEqual(len(protocol.validate(m)), 2)


if __name__ == '__main__':
    unittest.main()
