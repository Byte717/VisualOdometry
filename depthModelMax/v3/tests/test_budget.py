"""Budget, step plan, schedules and layouts. Pure Python.

    python -m unittest depthModelMax.v3.tests.test_budget -v
"""

from __future__ import annotations

import unittest

from depthModelMax.v3 import budget as B
from depthModelMax.v3.config import SHARED

TIMINGS = {'direct': {'t2': 1.2, 't3': 2.0, 'val_s': 120.0}, 'scale': {'t2': 1.25, 't3': 2.1, 'val_s': 125.0},
           'geometry': {'t2': 1.4, 't3': 2.4, 'val_s': 140.0}}
RISK = {'direct': 0, 'scale': 1, 'geometry': 2}


class ScheduleTests(unittest.TestCase):
    def test_lr_warmup_and_floor(self):
        self.assertLess(B.lr_factor(0, 1000, 100), 0.02)
        self.assertAlmostEqual(B.lr_factor(150, 1000, 100), B.lr_factor(150, 1000, 100))
        self.assertAlmostEqual(B.lr_factor(1000, 1000, 100), 0.02, places=6)
        self.assertGreater(B.lr_factor(100, 1000, 100), 0.95)

    def test_stages_and_gradual_unfreezing(self):
        plan = B.make_plan(16000, SHARED, 1000)
        self.assertEqual(plan['stage2_steps'] + plan['stage3_steps'], 16000)
        self.assertEqual(plan['stage2_steps'] % plan['val_every'], 0)
        s2, s3 = plan['stage2_steps'], plan['stage3_steps']
        self.assertEqual(B.trainable_blocks(0, plan, SHARED['unfreeze']), 0)
        self.assertEqual(B.trainable_blocks(s2 - 1, plan, SHARED['unfreeze']), 0)
        self.assertEqual(B.trainable_blocks(s2, plan, SHARED['unfreeze']), 8)
        self.assertEqual(B.trainable_blocks(s2 + int(0.25 * s3), plan, SHARED['unfreeze']), 16)
        self.assertEqual(B.trainable_blocks(16000 - 1, plan, SHARED['unfreeze']), -1)

    def test_backbone_lr_zero_while_frozen(self):
        plan = B.make_plan(8000, SHARED, 500)
        new, bb = B.lr_scales(10, plan, SHARED)
        self.assertEqual(bb, 0.0)
        self.assertGreater(new, 0.0)
        new3, bb3 = B.lr_scales(plan['stage2_steps'] + 2000, plan, SHARED)
        self.assertGreater(bb3, 0.0)
        self.assertLessEqual(new3, SHARED['stage3_lr_scale'] + 1e-9)    # decoder LR halved in stage 3

    def test_stage3_restart_is_warmed_up(self):
        plan = B.make_plan(8000, SHARED, 500)
        _, bb = B.lr_scales(plan['stage2_steps'], plan, SHARED)
        self.assertLess(bb, 0.01)

    def test_step_marks_are_validation_steps(self):
        plan = B.make_plan(16000, SHARED, 1000)
        self.assertEqual(plan['step_marks'], [4000, 8000, 12000, 16000])
        self.assertTrue(all(m % plan['val_every'] == 0 for m in plan['step_marks']))


class PlanTests(unittest.TestCase):
    def test_plan_fits_budget_on_every_gpu(self):
        p = B.plan(TIMINGS, SHARED, 20.0, 0.75, 2, None, RISK)
        self.assertTrue(all(h <= p['usable_hours'] + 1e-6 for h in p['gpu_busy_hours']))
        self.assertEqual(p['steps'] % (4 * p['val_every']), 0)
        self.assertGreater(p['steps'], 5000)

    def test_every_architecture_gets_the_same_steps_and_a_slot(self):
        p = B.plan(TIMINGS, SHARED, 20.0, 0.75, 2, None, RISK)
        placed = sorted(a for seq in p['layout'] for slot in seq for a in slot)
        self.assertEqual(placed, ['direct', 'geometry', 'scale'])
        self.assertEqual(p['step_plan']['total_steps'], p['steps'])

    def test_pairs_the_two_fastest_and_starts_the_slowest_first(self):
        """Pairing the two fastest sequentially maximises the common step count; GeometryFormer starts at hour 0."""
        p = B.plan(TIMINGS, SHARED, 20.0, 0.75, 2, None, RISK)
        singles = [seq for seq in p['layout'] if len(seq) == 1]
        self.assertEqual(singles, [[['geometry']]])
        self.assertLess(p['estimated_spans_h']['geometry'][0], 0.01)

    def test_spare_gpu_time_for_an_extension(self):
        p = B.plan(TIMINGS, SHARED, 20.0, 0.75, 2, None, RISK)
        self.assertGreater(max(p['gpu_spare_hours']), 3.0)

    def test_sharing_only_with_proven_gain(self):
        self.assertFalse(B.plan(TIMINGS, SHARED, 20.0, 0.75, 2, {'eta': 1.05}, RISK)['sharing'])
        p = B.plan(TIMINGS, SHARED, 20.0, 0.75, 2, {'eta': 1.4}, RISK)
        self.assertTrue(p['sharing'])
        self.assertTrue(all(h <= p['usable_hours'] + 1e-6 for h in p['gpu_busy_hours']))

    def test_single_gpu_runs_everything_sequentially(self):
        p = B.plan(TIMINGS, SHARED, 20.0, 0.75, 1, None, RISK)
        self.assertEqual(len(p['layout']), 1)
        self.assertEqual(len(p['layout'][0]), 3)
        self.assertLessEqual(p['gpu_busy_hours'][0], p['usable_hours'] + 1e-6)

    def test_tiny_budget_warns_or_refuses(self):
        p = B.plan(TIMINGS, SHARED, 3.0, 0.75, 2, None, RISK)
        self.assertIsNotNone(p['warning'])
        self.assertLess(p['steps'], 2000)
        with self.assertRaises(ValueError):
            B.plan(TIMINGS, SHARED, 0.8, 0.75, 2, None, RISK)

    def test_no_40_hour_runs(self):
        p = B.plan(TIMINGS, SHARED, 20.0, 0.75, 2, None, RISK)
        self.assertLessEqual(max(e for _, e in p['estimated_spans_h'].values()), 20.0)


class ExtensionTests(unittest.TestCase):
    def test_extension_steps_fit(self):
        n = B.extension_steps(5 * 3600, TIMINGS['scale'], 500)
        self.assertEqual(n % 500, 0)
        self.assertLessEqual(n * (2.1 + 125 / 500) + 300, 5 * 3600)
        self.assertEqual(B.extension_steps(100, TIMINGS['scale'], 500), 0)

    def test_improving(self):
        self.assertTrue(B.improving([0.3, 0.25, 0.2]))
        self.assertTrue(B.improving([0.3, 0.28, 0.27, 0.26, 0.25, 0.24, 0.2]))
        self.assertFalse(B.improving([0.3, 0.2, 0.2, 0.201, 0.2, 0.2005, 0.2]))

    def test_choose_prefers_still_improving(self):
        name, why = B.choose_extension({'a': {'scores': [0.3, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2], 'best': 0.2},
                                        'b': {'scores': [0.4, 0.35, 0.3, 0.28, 0.26, 0.24, 0.22], 'best': 0.22}})
        self.assertEqual(name, 'b')
        self.assertIn('improving', why)

    def test_choose_best_when_none_improving(self):
        name, _ = B.choose_extension({'a': {'scores': [0.3, 0.2, 0.2, 0.2, 0.2, 0.2], 'best': 0.2},
                                      'b': {'scores': [0.3, 0.25, 0.25, 0.25, 0.25, 0.25], 'best': 0.25}})
        self.assertEqual(name, 'a')

    def test_choose_none(self):
        self.assertIsNone(B.choose_extension({})[0])
        self.assertIsNone(B.choose_extension({'a': {'scores': [], 'best': None}})[0])


if __name__ == '__main__':
    unittest.main()
