import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from depthModelMax.v4.common import DataIntegrityError
from depthModelMax.v5.followup_data import scene_split
from depthModelMax.v5.followup_training import qualify, spec_for
from depthModelMax.v5.tests.test_recovery_stdlib import cell


class FollowupPolicyTests(unittest.TestCase):
    def test_scene_split_is_disjoint_reproducible_and_rejects_one_scene(self):
        groups = ['s0', 's1', 's2', 's3', 's4', 's5', 's6']
        cohort = scene_split(groups)
        self.assertEqual(cohort, scene_split(list(reversed(groups))))
        self.assertEqual(set().union(*map(set, cohort.values())), set(groups))
        self.assertEqual(sum(map(len, cohort.values())), len(groups))
        with self.assertRaises(DataIntegrityError):
            scene_split(['scene', 'scene'])

    def test_guarded_models_bound_geometry_and_keep_scalar_control(self):
        scale = spec_for('vitl', 'scalar')
        local = spec_for('vitb', 'scale_local')
        self.assertEqual(scale.local, 'none')
        self.assertEqual(local.local, 'gated')
        self.assertEqual(scale.max_global_log, .25)
        self.assertEqual(local.max_local_log, .035)


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'comparison requires NumPy')
class PromotionTests(unittest.TestCase):
    @staticmethod
    def cohort(raw, aligned):
        result = {}
        for domain in ('nyu', 'diode_outdoor'):
            measure = cell([raw, raw], domain)
            measure.update(abs_rel=raw, aligned_abs_rel=aligned)
            for point in measure['per_image']:
                point['aligned_abs_rel'] = aligned
            result[domain] = measure
        return result

    def test_admit_only_significant_raw_improvement_with_preserved_geometry(self):
        base = self.cohort(.20, .10)
        gain = self.cohort(.18, .10)
        drift = self.cohort(.18, .13)
        self.assertTrue(qualify(gain, base)['passed'])
        self.assertFalse(qualify(drift, base)['passed'])
        self.assertFalse(qualify(base, base)['passed'])
        gain['diode_outdoor']['status'] = 'incomplete'
        self.assertFalse(qualify(gain, base)['passed'])

    def test_reject_raw_regression_in_one_domain_even_with_composite_gain(self):
        base = self.cohort(.20, .10)
        gain = self.cohort(.13, .10)
        gain['diode_outdoor'] = self.cohort(.25, .10)['diode_outdoor']
        self.assertFalse(qualify(gain, base)['passed'])


class ControllerTests(unittest.TestCase):
    def test_controller_waits_for_lambda_recovery(self):
        from depthModelMax.v5 import followup

        with TemporaryDirectory() as directory, patch.object(followup, 'schedule') as schedule:
            root = Path(directory)
            with self.assertRaisesRegex(RuntimeError, 'waiting for the complete V5 recovery'):
                followup.run(SimpleNamespace(runs=root), root / 'followup', (0, 1), 60)
            schedule.assert_not_called()

    def test_no_training_without_pilot_evidence_and_no_training_after_freeze(self):
        from depthModelMax.v4.common import write_json
        from depthModelMax.v5 import followup
        from depthModelMax.v5.config import digest

        with TemporaryDirectory() as directory:
            root = Path(directory)
            out, recovery = root / 'followup', root / '_v5_recovery'
            write_json(recovery / 'recovery_status.json', {'counts': {'ok': 10, 'incomplete': 1}})
            for name in ('da3_metric_large', 'unidepth_v2_vitl14', 'metric3d_v2_vit_large'):
                write_json(recovery / 'parity' / f'{name}.json', {'checks': []})
            policy = {'code': 'test-code', 'train_wall_hours': 60}
            protocol = {'plan': policy, 'digest': digest(policy)}
            write_json(out / 'protocol.json', protocol)
            selected = {'protocol': protocol['digest'], 'accuracy': 'A.vitl',
                        'eligible': {'A.vitl': .2}, 'roster': {'A.vitl': {}}}
            receipt = {'selection': selected, 'digest': digest(selected)}
            paths = SimpleNamespace(runs=root)
            with patch.object(followup, 'code_identity', return_value='test-code'), \
                    patch.object(followup, 'schedule') as schedule, \
                    patch.object(followup, 'select', return_value=receipt), \
                    patch('depthModelMax.v5.followup_final.summarize', return_value=0):
                self.assertEqual(followup.run(paths, out, (0, 1), 60), 0)
                self.assertEqual([call.args[2] for call in schedule.call_args_list], ['pilot', 'profile', 'final'])
                schedule.reset_mock()
                self.assertEqual(followup.run(paths, out, (0, 1), 60), 0)
                self.assertEqual([call.args[2] for call in schedule.call_args_list], ['final'])


if __name__ == '__main__':
    unittest.main()
