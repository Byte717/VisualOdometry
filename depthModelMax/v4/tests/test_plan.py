"""Campaign policy: step plan, early rejection, promotion, Pareto, winners, hypothesis verdict. Pure Python."""

import math
import unittest

from depthModelMax.v4 import config as C
from depthModelMax.v4 import plan as PL

CC = C.CampaignConfig()
REF = {'nyu': 0.10, 'diode_indoor': 0.20, 'diode_outdoor': 0.40}


def ent(score, dom=None, **kw):
    return {'score': score, 'abs_rel_by_domain': dom or {k: score for k in REF}, **kw}


class StepPlan(unittest.TestCase):
    def test_multiples_and_bounds(self):
        for hours in (4, 8, 14, 18):
            p = PL.plan_steps(hours * 3600, {})
            self.assertEqual(p.validate(), [], hours)
            for v in (p.stage1, p.stage2, p.stage3, p.stage4, p.stage5):
                self.assertGreaterEqual(v, 250)

    def test_more_time_more_steps_and_slower_steps_fewer(self):
        a, b = PL.plan_steps(6 * 3600, {}), PL.plan_steps(12 * 3600, {})
        self.assertGreater(b.stage2, a.stage2)
        slow = PL.plan_steps(12 * 3600, {'moge2_vitb_normal': {'step_s': 3.2, 'val_s': 150}})
        self.assertLess(slow.stage2, b.stage2)

    def test_plan_fits_the_window(self):
        window = 14 * 3600
        tm = {'moge2_vitb_normal': {'step_s': 1.5, 'val_s': 120}, 'moge2_vits_normal': {'step_s': 0.7, 'val_s': 100}}
        p = PL.plan_steps(window, tm, 0.92)
        used = sum(
            n * (tm[s]['step_s'] + tm[s]['val_s'] / p.val_every) * PL.STAGE_ROUNDS[st]
            for st, n, s in (('stage1', p.stage1, 'moge2_vitb_normal'), ('stage2', p.stage2, 'moge2_vitb_normal'), ('stage3', p.stage3, 'moge2_vitb_normal'),
                             ('stage4', p.stage4, 'moge2_vitb_normal'), ('stage5', p.stage5, 'moge2_vits_normal')))
        self.assertLessEqual(used, window)


class Reject(unittest.TestCase):
    def rows(self, scores, every=250):
        return [{'step': i * every, 'score': s} for i, s in enumerate(scores)]

    def test_not_before_enough_validations(self):
        self.assertFalse(PL.should_reject(self.rows([0.2, 0.3, 0.3]), 4000, CC)[0])

    def test_not_before_fraction_of_plan(self):
        self.assertFalse(PL.should_reject(self.rows([0.2, 0.3, 0.3, 0.3, 0.3]), 40000, CC)[0])        # step 1000 < 40% of 40000

    def test_noisy_early_validation_is_not_evidence(self):
        self.assertFalse(PL.should_reject(self.rows([0.2, 0.26, 0.21, 0.19, 0.18]), 2000, CC)[0])

    def test_persistent_regression_rejected(self):
        ok, why = PL.should_reject(self.rows([0.2] + [0.25] * 8), 2000, CC)
        self.assertTrue(ok)
        self.assertIn('worse than the initial weights', why)

    def test_still_improving_is_kept_even_if_behind(self):
        scores = [0.2, 0.40, 0.36, 0.33, 0.30, 0.28, 0.26, 0.245, 0.23]
        self.assertFalse(PL.should_reject(self.rows(scores), 2000, CC)[0])

    def test_catastrophe_rejected(self):
        self.assertTrue(PL.should_reject(self.rows([0.2, 0.5, 0.6, 0.7, 0.8]), 1000, CC)[0])

    def test_improving_helper(self):
        self.assertTrue(PL.improving([0.3, 0.29]))
        self.assertFalse(PL.improving([0.3, 0.2, 0.2, 0.2, 0.2, 0.2]))
        self.assertTrue(PL.improving([0.3, 0.3, 0.3, 0.3, 0.25]))

    def test_nan_scores_ignored(self):
        self.assertFalse(PL.should_reject(self.rows([0.2, math.nan, math.nan]), 1000, CC)[0])


class Promote(unittest.TestCase):
    def test_requires_minimum_margin(self):
        ok, why, _ = PL.promote(ent(0.1995), ent(0.2), ent(0.2), CC)
        self.assertFalse(ok)
        self.assertIn('improvement', why[0])

    def test_clear_win(self):
        ok, why, info = PL.promote(ent(0.17), ent(0.2), ent(0.2), CC, lambda: {'ok': True, 'ci95': [-0.2, -0.1]})
        self.assertTrue(ok, why)
        self.assertAlmostEqual(info['relative_improvement'], 0.15)

    def test_domain_regression_blocks_promotion(self):
        cand = ent(0.17, {'nyu': 0.05, 'diode_indoor': 0.15, 'diode_outdoor': 0.60})
        ok, why, _ = PL.promote(cand, ent(0.2, REF), ent(0.2, REF), CC)
        self.assertFalse(ok)
        self.assertIn('regression', why[0])

    def test_missing_scores(self):
        self.assertFalse(PL.promote({}, ent(0.2), ent(0.2), CC)[0])
        self.assertFalse(PL.promote(ent(0.1), {}, ent(0.2), CC)[0])
        self.assertFalse(PL.promote(ent(math.inf), ent(0.2), ent(0.2), CC)[0])

    def test_near_tie_needs_bootstrap_support(self):
        sep = lambda: {'ok': True, 'ci95': [-0.03, -0.005]}
        tie = lambda: {'ok': True, 'ci95': [-0.02, 0.01]}
        self.assertTrue(PL.promote(ent(0.1975), ent(0.2), ent(0.2), CC, sep)[0])
        ok, why, _ = PL.promote(ent(0.1975), ent(0.2), ent(0.2), CC, tie)
        self.assertFalse(ok)
        self.assertIn('near-tie', why[0])

    def test_large_improvement_still_requires_matching_coverage(self):
        called = []
        PL.promote(ent(0.15), ent(0.2), ent(0.2), CC, lambda: called.append(1) or {'ok': False})
        self.assertEqual(called, [1])


class Selection(unittest.TestCase):
    def test_pareto(self):
        pts = {'a': {'score': 0.1, 'latency_ms': 100}, 'b': {'score': 0.12, 'latency_ms': 30}, 'c': {'score': 0.13, 'latency_ms': 120}, 'd': {'score': 0.1, 'latency_ms': 100}}
        front = PL.pareto_front(pts, ('score', 'latency_ms'))
        self.assertEqual(set(front), {'a', 'b', 'd'})                     # c is dominated; a and d tie
        self.assertNotIn('c', front)

    def test_missing_metric_counts_as_worst(self):
        self.assertEqual(PL.pareto_front({'a': {'score': 0.1, 'latency_ms': None}, 'b': {'score': 0.1, 'latency_ms': 5}}, ('score', 'latency_ms')), ['b'])

    def test_accuracy_and_efficiency_winners_differ(self):
        e = {'big': {'score': 0.10, 'latency_ms': 100, 'eligible': True}, 'small': {'score': 0.105, 'latency_ms': 20, 'eligible': True},
             'bad': {'score': 0.3, 'latency_ms': 5, 'eligible': True}, 'out': {'score': 0.05, 'latency_ms': 1, 'eligible': False, 'why_ineligible': 'regression'}}
        r = PL.select_winners(e, CC, compare=lambda a, b: {'ok': True, 'ci95': [-0.1, -0.05]})
        self.assertEqual(r['accuracy'], 'big')
        self.assertEqual(r['efficiency'], 'small')                         # within 10% of the best score, lowest latency; 'bad' is outside the tolerance
        self.assertEqual(r['ineligible'], {'out': 'regression'})

    def test_near_tie_chooses_cheaper_when_not_separated(self):
        e = {'a': {'score': 0.1000, 'latency_ms': 90, 'eligible': True}, 'b': {'score': 0.1004, 'latency_ms': 40, 'eligible': True}}
        r = PL.select_winners(e, CC, compare=lambda x, y: {'ok': True, 'ci95': [-0.01, 0.01]})
        self.assertEqual(r['accuracy'], 'b')
        self.assertTrue(r['notes'])

    def test_near_tie_keeps_best_when_separated(self):
        e = {'a': {'score': 0.1000, 'latency_ms': 90, 'eligible': True}, 'b': {'score': 0.1004, 'latency_ms': 40, 'eligible': True}}
        r = PL.select_winners(e, CC, compare=lambda x, y: {'ok': True, 'ci95': [-0.01, -0.001]})
        self.assertEqual(r['accuracy'], 'a')

    def test_no_eligible(self):
        r = PL.select_winners({'a': {'eligible': False}}, CC)
        self.assertIsNone(r['accuracy'])


class Verdict(unittest.TestCase):
    def dev(self, a5):
        return {'A5': {'score': a5, 'gate_diagnostics': {'available': True, 'collapsed': False}},
                'A3c': {'score': 0.2}, 'A4': {'score': 0.2}, 'A6': {'score': 0.2}}

    def test_collapsed_gate_cannot_support_claim(self):
        data = self.dev(0.18)
        data['A5']['gate_diagnostics']['collapsed'] = True
        self.assertEqual(PL.hypothesis_verdict(data, lambda a, b: {'ok': True, 'ci95': [-0.1, -0.02]})['verdict'], 'inconclusive')

    def test_supported_only_with_three_separated_wins(self):
        v = PL.hypothesis_verdict(self.dev(0.18), lambda a, b: {'ok': True, 'ci95': [-0.1, -0.02]})
        self.assertEqual(v['verdict'], 'supported')

    def test_unsupported_when_a5_loses(self):
        v = PL.hypothesis_verdict(self.dev(0.21), lambda a, b: {'ok': True, 'ci95': [0.01, 0.1]})
        self.assertEqual(v['verdict'], 'unsupported')

    def test_inconclusive_when_not_separated(self):
        v = PL.hypothesis_verdict(self.dev(0.19), lambda a, b: {'ok': True, 'ci95': [-0.1, 0.02]})
        self.assertEqual(v['verdict'], 'inconclusive')

    def test_inconclusive_when_missing(self):
        d = self.dev(0.18)
        del d['A6']
        self.assertEqual(PL.hypothesis_verdict(d, lambda a, b: {})['verdict'], 'inconclusive')


if __name__ == '__main__':
    unittest.main()
