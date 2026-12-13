import importlib.util
import unittest

from depthModelMax.v5.data import _archive_camera
from depthModelMax.v5.recovery_inputs import reusable, validate_cell
from depthModelMax.v5.statistics import canonical, paired


def cell(scores, domain='eth3d_final', scenes=('courtyard', 'hall'), schema='per_image'):
    rows = [{'id': i, 'scene': scenes[i], 'abs_rel': x, 'aligned_abs_rel': x / 2,
             'rmse': x, 'd1': .9, 'gt_valid_pixels': 1000, 'log_scale': 0,
             'pred_valid_fraction': .9999999403953552} for i, x in enumerate(scores)]
    result = {'status': 'ok', 'identity': {'name': domain, 'archive_sha256': 'a' * 64},
              'expected_ids': list(range(len(rows))), 'coverage': {'complete': True, 'failures': []},
              'gt_excluded_ids': [], 'missing_camera_ids': [], 'depth_range_m': [.1, 100],
              'eigen_crop': False, 'external_input': 'common', schema: rows}
    return result


class RecoveryReceiptTests(unittest.TestCase):
    def test_cuda_float_fraction_is_compatible_with_boolean_validity(self):
        saved = cell([.1, .2])
        self.assertEqual(len(canonical(saved)['records']), 2)
        saved['per_image'][1]['pred_valid_fraction'] = .9909
        with self.assertRaisesRegex(ValueError, 'incomplete prediction'):
            canonical(saved)

    def test_failed_record_is_retried_even_if_present(self):
        saved = cell([.1, .2])
        saved['coverage']['failures'] = [{'id': 1, 'reason': 'fixed GT pixels invalid'}]
        self.assertEqual(set(reusable(saved)), {0})
        with self.assertRaisesRegex(ValueError, 'incomplete coverage'):
            canonical(saved)

    def test_conflicting_schema_fails(self):
        saved = cell([.1, .2])
        saved['records'] = cell([.1, .3])['per_image']
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            canonical(saved)

    def test_ibims_lab11_skew_excludes_only_camera_calibration(self):
        exact = [[.876211524, .0004920354, .50471455], [0, 1.17258954, .50012267], [0, 0, 1]]
        self.assertIsNone(_archive_camera(exact, 480, 640))
        exact[0][1] = 0
        self.assertAlmostEqual(_archive_camera(exact, 480, 640)[0], .876211524 * 640)

    def test_camera_only_adapter_cannot_silently_exclude_part_of_archive(self):
        split = {'rows': [210, 211], 'image_ids': ['hall/image_210', 'hall/image_211']}
        unsupported = {'status': 'not_applicable', 'missing_camera_ids': [211]}
        with self.assertRaisesRegex(ValueError, 'unsubstantiated'):
            validate_cell(unsupported, split, {}, 'final', 'common/known', {'model': 'da3_metric_large'})
        validate_cell(unsupported, split, {}, 'final', 'common/unknown', {'model': 'da3_metric_large'})


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'paired bootstrap requires NumPy')
class RecoveryBootstrapTests(unittest.TestCase):
    def test_saved_per_image_weights_equal_domains_and_records_schema(self):
        ibims = 'ibims_final'
        eth3d = 'eth3d_final'
        a = {ibims: cell([.2, .2], ibims, ('single_scene',) * 2),
             eth3d: cell([.9, .9, .9, .9], eth3d, ('hall', 'hall', 'hall', 'courtyard'))}
        b = {ibims: cell([.1, .1], ibims, ('single_scene',) * 2, 'records'),
             eth3d: cell([.2, .2, .2, .2], eth3d, ('hall', 'hall', 'hall', 'courtyard'), 'records')}
        result = paired(a, b, (ibims, eth3d), n=100)
        self.assertTrue(result['ok'])
        self.assertAlmostEqual(result['point'], 2)
        self.assertAlmostEqual(result['ci95'][0], 2)
        self.assertEqual(result['matched_images'], {ibims: 2, eth3d: 4})
        self.assertIn('conditional', result['resampling_unit'][ibims])

    def test_pair_rejects_changed_gt_mask_and_scene(self):
        domain = 'eth3d_final'
        a = {domain: cell([.1, .2])}
        b = {domain: cell([.1, .2])}
        b[domain]['per_image'][0]['gt_valid_pixels'] = 999
        self.assertIn('pixel counts', paired(a, b, (domain,))['why'])
        b[domain]['per_image'][0]['scene'] = 'office'
        self.assertIn('scene assignments', paired(a, b, (domain,))['why'])

    def test_campaign_claims_accept_saved_schema(self):
        from depthModelMax.v5.paper import conclusions

        domains = ('ibims_final', 'eth3d_final')
        entries = {}
        for name, error in (('winner', .09), ('official', .10)):
            rows = {}
            for domain in domains:
                item = cell([error, error], domain)
                rows[domain] = {**item, 'abs_rel': error}
            entries[name] = {'evaluation': {'common/unknown': rows}}
        selection = {'accuracy': 'winner', 'efficiency': None,
                     'roster': {'winner': {'kind': 'student'}, 'official': {'kind': 'frontier'}}}
        result = conclusions(entries, {}, selection, {})
        self.assertEqual(result['accuracy']['outcome'], 'superior to this comparator')
        self.assertAlmostEqual(result['accuracy']['paired_interval']['point'], -.10)

    def test_eth3d_row_211_blocks_pair(self):
        d = 'eth3d_final'
        a, b = cell([.1, .2]), cell([.2, .3])
        for item in (a, b):
            item['expected_ids'] = [210, 211]
            for i, row in enumerate(item['per_image'], start=210):
                row['id'] = i
        a['per_image'].pop()
        a.update(status='incomplete', coverage={'complete': False, 'failures': [{'id': 211, 'reason': 'invalid depth'}]})
        result = paired({d: a}, {d: b}, (d,))
        self.assertFalse(result['ok'])
        self.assertIn('incomplete coverage', result['why'])

    def test_retrospective_failure_cost_retains_failed_image(self):
        d = 'eth3d_final'
        a, b = cell([.2, .2]), cell([.2, .2])
        a['per_image'].pop()
        a.update(status='incomplete', coverage={'complete': False, 'failures': [
            {'id': 1, 'scene': 'hall', 'gt_pixels': 1000, 'invalid_pixels': 10, 'valid_absrel_sum': 90}]})
        self.assertFalse(paired({d: a}, {d: b}, (d,))['ok'])
        result = paired({d: a}, {d: b}, (d,), invalid_pixel_cost=1, n=20)
        self.assertTrue(result['ok'])
        self.assertAlmostEqual(result['point'], -.25)
        self.assertEqual(result['matched_images'], {d: 2})


def paired_receipt_smoke():
    """Run the saved-result contract before Lambda preparation and GPU work."""
    test = RecoveryBootstrapTests('test_saved_per_image_weights_equal_domains_and_records_schema')
    test.test_saved_per_image_weights_equal_domains_and_records_schema()
    test.test_eth3d_row_211_blocks_pair()
    test.test_campaign_claims_accept_saved_schema()


if __name__ == '__main__':
    unittest.main()
