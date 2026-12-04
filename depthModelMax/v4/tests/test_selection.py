"""Selection maths: composite score, regression limits, paired bootstrap, calibration curves. numpy only."""

import math
import unittest

import numpy as np

from depthModelMax.v4 import selection as S


def records(base, n=60, per_scene=4, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return {d: {'expected_ids': list(range(n)), 'identity': {'domain': d}, 'failures': [],
                'records': [{'id': i, 'scene': f'{d}-s{i // per_scene}',
                             'abs_rel': float(base[d] * (1 + noise * rng.standard_normal())), 'rmse': 1.0, 'd1': 0.9}
                            for i in range(n)]} for d in S.SELECTION_DOMAINS}


class Score(unittest.TestCase):
    def test_geometric_mean(self):
        self.assertAlmostEqual(S.selection_score({'nyu': 0.1, 'diode_indoor': 0.2, 'diode_outdoor': 0.4}), (0.1 * 0.2 * 0.4) ** (1 / 3))

    def test_missing_domain_is_infinite_not_imputed(self):
        self.assertEqual(S.selection_score({'nyu': 0.1, 'diode_indoor': 0.2}), math.inf)
        self.assertEqual(S.selection_score({'nyu': 0.1, 'diode_indoor': None, 'diode_outdoor': 0.3}), math.inf)
        self.assertEqual(S.selection_score({'nyu': 0.1, 'diode_indoor': float('nan'), 'diode_outdoor': 0.3}), math.inf)

    def test_one_domain_cannot_hide_a_catastrophe(self):
        ref = {'nyu': 0.10, 'diode_indoor': 0.20, 'diode_outdoor': 0.40}
        cand = {'nyu': 0.05, 'diode_indoor': 0.15, 'diode_outdoor': 0.60}      # better score overall? geometric mean 0.1651 vs 0.2000
        self.assertLess(S.selection_score(cand), S.selection_score(ref))
        r = S.regression_check(cand, ref, 0.05)
        self.assertFalse(r['ok'])
        self.assertIn('diode_outdoor', r['violations'][0])

    def test_regression_ok_within_limit(self):
        ref = {'nyu': 0.10, 'diode_indoor': 0.20, 'diode_outdoor': 0.40}
        r = S.regression_check({'nyu': 0.102, 'diode_indoor': 0.19, 'diode_outdoor': 0.39}, ref, 0.05)
        self.assertTrue(r['ok'])
        self.assertAlmostEqual(r['relative_change']['nyu'], 0.02)

    def test_regression_missing_domain_fails(self):
        self.assertFalse(S.regression_check({'nyu': 0.1}, {'nyu': 0.1, 'diode_indoor': 0.2, 'diode_outdoor': 0.4}, 0.05)['ok'])


class Bootstrap(unittest.TestCase):
    base = {'nyu': 0.10, 'diode_indoor': 0.20, 'diode_outdoor': 0.40}

    def test_clear_improvement_separated(self):
        a = records(self.base, noise=0.05)
        b = {d: {**v, 'records': [dict(r, abs_rel=r['abs_rel'] * 1.10) for r in v['records']]} for d, v in a.items()}
        res = S.scene_bootstrap(a, b, 300, seed=1)
        self.assertTrue(res['ok'])
        self.assertLess(res['ci95'][1], 0)
        self.assertAlmostEqual(res['point'], 1 / 1.10 - 1, places=6)
        self.assertEqual(res['p_a_better'], 1.0)

    def test_identical_models_not_separated(self):
        a = records(self.base, noise=0.05)
        res = S.scene_bootstrap(a, a, 200, seed=1)
        self.assertAlmostEqual(res['point'], 0.0)
        self.assertLessEqual(res['ci95'][0], 0.0)
        self.assertGreaterEqual(res['ci95'][1], 0.0)

    def test_noise_only_difference_has_interval_containing_zero(self):
        a, b = records(self.base, noise=0.2, seed=3), records(self.base, noise=0.2, seed=4)
        res = S.scene_bootstrap(a, b, 400, seed=2)
        self.assertLess(res['ci95'][0], 0.0)
        self.assertGreater(res['ci95'][1], 0.0)

    def test_deterministic(self):
        a, b = records(self.base, noise=0.1, seed=3), records(self.base, noise=0.1, seed=4)
        self.assertEqual(S.scene_bootstrap(a, b, 50, seed=7), S.scene_bootstrap(a, b, 50, seed=7))

    def test_resamples_scenes_not_images(self):
        a = records(self.base, n=40, per_scene=40, noise=0.1)                  # a single scene per domain: no scene-level variance
        res = S.scene_bootstrap(a, a, 50)
        self.assertEqual(res['scenes'], {d: 1 for d in S.SELECTION_DOMAINS})

    def test_missing_images(self):
        self.assertFalse(S.scene_bootstrap({'nyu': []}, {'nyu': []}, 10)['ok'])


class Calibration(unittest.TestCase):
    def test_perfect_forecast_has_zero_ece(self):
        p = np.array([0.0] * 50 + [1.0] * 50)
        self.assertAlmostEqual(S.reliability(p, p)['ece'], 0.0)

    def test_overconfident_forecast_has_ece(self):
        p = np.full(100, 0.9)
        y = np.array([1] * 50 + [0] * 50)
        self.assertAlmostEqual(S.reliability(p, y)['ece'], 0.4)

    def test_error_vs_coverage_oracle(self):
        err = np.arange(100, dtype=float)
        good = S.error_vs_coverage(-err, err)                                   # confidence perfectly anti-correlated with error
        bad = S.error_vs_coverage(err, err)
        self.assertAlmostEqual(good['ause'], 0.0)
        self.assertGreater(bad['ause'], 10.0)
        self.assertEqual(good['coverage'][-1], 1.0)


if __name__ == '__main__':
    unittest.main()
