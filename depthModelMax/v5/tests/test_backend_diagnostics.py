import sys
import unittest
from pathlib import Path

import numpy as np
import torch

from depthModelMax.v5 import backend, diagnostics

CAMPAIGN = Path(__file__).resolve().parents[3] / 'DepthModelMax_Research' / 'campaigns' / 'v5_macos_20261216'
HAVE_MOGE = (CAMPAIGN / 'third_party' / 'moge_pinned').is_dir()


class BackendTests(unittest.TestCase):
    def test_device_selection_is_explicit(self):
        self.assertEqual(backend.select_device('cpu').type, 'cpu')
        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError):
                backend.select_device('cuda:0')
        self.assertIn(backend.select_device('auto').type, ('cuda', 'mps', 'cpu'))

    def test_precision_policy(self):
        cpu = torch.device('cpu')
        self.assertIsNone(backend.autocast_dtype(cpu, 'fp32'))
        with self.assertRaises(ValueError):
            backend.autocast_dtype(cpu, 'fp16')

    def test_synchronize_memory_and_timing_work_on_every_backend(self):
        devices = [torch.device('cpu')] + ([torch.device('mps')] if torch.backends.mps.is_available() else [])
        for device in devices:
            sink = {}
            with backend.timed(device, sink):
                (torch.ones(8, 8, device=device) @ torch.ones(8, 8, device=device)).sum().item()
            self.assertGreaterEqual(sink['seconds'], 0)
            self.assertGreater(backend.memory_report(device)['process_max_rss_bytes'], 0)
            backend.empty_cache(device)

    @unittest.skipUnless(torch.backends.mps.is_available(), 'MPS unavailable')
    def test_cpu_mps_agree_on_a_conv_block_fp32(self):
        torch.manual_seed(0)
        net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.GELU(), torch.nn.Conv2d(8, 1, 1))
        x = torch.randn(1, 3, 32, 32)
        a = net(x)
        b = net.to('mps')(x.to('mps')).cpu()
        self.assertLess(float((a - b).abs().max()), 1e-4)


class ScalarOptimaTests(unittest.TestCase):
    def test_closed_forms_match_numerical_minimisation(self):
        from scipy.optimize import minimize_scalar
        rng = np.random.default_rng(1)
        g = rng.uniform(1, 40, 3000)
        p = g * np.exp(rng.normal(-0.1, 0.25, g.shape))
        opt = diagnostics.scalar_optima(p, g)
        objectives = {'absrel': lambda s: np.mean(np.abs(s * p - g) / g), 'sqrel': lambda s: np.mean((s * p - g) ** 2 / g),
                      'rmse': lambda s: np.mean((s * p - g) ** 2), 'log_l2': lambda s: np.mean((np.log(s * p) - np.log(g)) ** 2),
                      'log_l1': lambda s: np.mean(np.abs(np.log(s * p) - np.log(g)))}
        for key, fun in objectives.items():
            num = minimize_scalar(fun, bounds=(0.2, 5), method='bounded', options={'xatol': 1e-10}).x
            self.assertAlmostEqual(opt[key], num, places=3, msg=key)
            self.assertLessEqual(fun(opt[key]), fun(num) + 1e-9, key)

    def test_absrel_optimum_is_below_the_median_scale_for_noisy_multiplicative_errors(self):
        rng = np.random.default_rng(2)
        g = rng.uniform(1, 10, 20000)
        p = g * np.exp(rng.normal(0, 0.3, g.shape))
        opt = diagnostics.scalar_optima(p, g)
        self.assertLess(np.log(opt['absrel']), np.log(opt['log_l1']) - 0.03)       # about -sigma^2 = -0.09 in the delta direction... sign: s* < median scale


@unittest.skipUnless(HAVE_MOGE, 'pinned MoGe source not present')
class SolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend.add_pinned_moge(CAMPAIGN)

    def _points(self, scene, f0, t0):
        sys.path.insert(0, str(CAMPAIGN / 'src'))
        import d003_synthetic as syn
        z = syn.scenes(48, 64)[scene]
        return z, syn.make_points(z, f0, t0)

    def test_robust_solver_recovers_large_positive_shift_where_lm_fails(self):
        from moge.utils.geometry_torch import recover_focal_shift
        from depthModelMax.v5.geometry import recover_focal_shift_robust
        z, pts = self._points('smooth_random', 1.2, 1.5)
        mask = torch.ones(1, 48, 64, dtype=torch.bool)
        f, t = recover_focal_shift_robust(pts, mask)
        self.assertAlmostEqual(float(f[0]), 1.2, places=3)
        self.assertAlmostEqual(float(t[0]), 1.5, places=3)
        flm, tlm = recover_focal_shift(pts, mask)
        self.assertGreater(abs(float(tlm[0]) - 1.5), 0.5)            # documents the baseline failure (regression guard)
        f2, t2 = recover_focal_shift_robust(pts, mask, focal=torch.tensor([1.2]))
        self.assertAlmostEqual(float(t2[0]), 1.5, places=3)

    def test_robust_solver_matches_lm_on_well_posed_input(self):
        from moge.utils.geometry_torch import recover_focal_shift
        from depthModelMax.v5.geometry import recover_focal_shift_robust
        z, pts = self._points('room_box', 1.0, -0.2)
        mask = torch.ones(1, 48, 64, dtype=torch.bool)
        a, b = recover_focal_shift(pts, mask), recover_focal_shift_robust(pts, mask)
        self.assertAlmostEqual(float(a[0][0]), float(b[0][0]), places=3)
        self.assertAlmostEqual(float(a[1][0]), float(b[1][0]), places=3)

    def test_focal_error_becomes_depth_scale_error_with_known_camera(self):
        from depthModelMax.v5.geometry import recover_focal_shift_robust
        z, pts = self._points('smooth_random', 1.2, 0.1)
        mask = torch.ones(1, 48, 64, dtype=torch.bool)
        _, t = recover_focal_shift_robust(pts, mask, focal=torch.tensor([1.2 * 1.1]))
        ratio = float(np.median((pts[0, ..., 2].numpy() + float(t[0])) / z))
        self.assertGreater(ratio, 1.05)


if __name__ == '__main__':
    unittest.main()
