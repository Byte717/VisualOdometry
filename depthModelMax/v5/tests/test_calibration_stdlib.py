import unittest
from depthModelMax.v5.calibration import fit


class CalibrationTests(unittest.TestCase):
    def test_scalar_fit_and_validation_prohibition(self):
        model = fit([(1., 2., 1.), (3., 6., 1.)], 'scalar_depth', role='train')
        self.assertAlmostEqual(model.predict(5), 10)
        with self.assertRaises(ValueError):
            fit([(1., 2., 1.)], 'scalar_depth', role='final')

    def test_inverse_affine_and_extrapolation(self):
        # 1/GT = 2/pred + 0.1, fit on training samples only.
        pairs = [(p, 1 / (2 / p + .1), 1.) for p in (1., 2., 4.)]
        model = fit(pairs, 'affine_inverse_depth', role='train')
        self.assertAlmostEqual(model.a, 2.)
        self.assertAlmostEqual(model.b, .1)
        self.assertAlmostEqual(model.predict(3), 1 / (2 / 3 + .1))
        with self.assertRaises(ValueError):
            fit([(1., 1., 1.), (1., 2., 1.)], 'affine_inverse_depth', role='train')

    def test_extrapolated_nonpositive_inverse_is_rejected(self):
        model = fit([(1., 1 / 1.8, 1.), (2., 1 / .8, 1.)], 'affine_inverse_depth', role='train')
        with self.assertRaises(ValueError):
            model.predict(100.)

    def test_benchmark_affine_fit_can_enforce_positive_extrapolation(self):
        pairs = [(1., 1 / 1.8, 1.), (2., 1 / .8, 1.)]
        model = fit(pairs, 'affine_inverse_depth', role='train', positive_everywhere=True)
        self.assertGreater(model.a, 0)
        self.assertGreaterEqual(model.b, 0)
        self.assertGreater(model.predict(1000.), 0)


if __name__ == '__main__':
    unittest.main()
