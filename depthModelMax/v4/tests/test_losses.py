"""Each loss term: normalisation, masking, finiteness, gradients. Tiny CPU tensors."""

import unittest

import torch

from depthModelMax.v4 import config as C
from depthModelMax.v4 import losses as L


def batch(B=2, H=16, W=20, depth=3.0, teacher=None, K=(30.0, 30.0, 10.0, 8.0)):
    gt = torch.full((B, H, W), depth)
    gt = gt + torch.linspace(0, 1, W)[None, None, :] * 0.5
    return {'gt': gt, 'gt_mask': torch.ones(B, H, W, dtype=torch.bool), 'teacher': gt.clone() if teacher is None else teacher, 'teacher_normal': None,
            'K': torch.tensor([K] * B), 'k_ok': torch.ones(B, dtype=torch.bool)}


def out_like(b, shift=0.0, **extra):
    ld = torch.log(b['gt']) + shift
    return {'log_depth': ld.clone().requires_grad_(True), 'log_depth_base': ld.detach(), 'delta_global': torch.zeros(b['gt'].shape[0], requires_grad=True), **extra}


class Terms(unittest.TestCase):
    def test_perfect_prediction_is_zero(self):
        b = batch()
        o = out_like(b)
        for name in ('gt', 'teacher', 'structure', 'edge', 'calib'):
            self.assertAlmostEqual(float(L.TERMS[name](o, b)), 0.0, places=5, msg=name)

    def test_gt_is_mean_abs_log_error(self):
        b = batch()
        self.assertAlmostEqual(float(L.loss_gt(out_like(b, 0.2), b)), 0.2, places=5)

    def test_masked_pixels_do_not_matter(self):
        b = batch()
        b['gt_mask'][:, :8] = False
        o = out_like(b)
        with torch.no_grad():
            o['log_depth'][:, :8] += 5.0                          # garbage where GT is invalid
        self.assertAlmostEqual(float(L.loss_gt(o, b)), 0.0, places=5)
        self.assertAlmostEqual(float(L.loss_calib(o, b)), 0.0, places=5)

    def test_no_valid_pixels_gives_exactly_zero(self):
        b = batch()
        b['gt_mask'][:] = False
        b['teacher'][:] = 0
        o = out_like(b, 1.0)
        for name in ('gt', 'teacher', 'structure', 'edge', 'calib'):
            self.assertEqual(float(L.TERMS[name](o, b)), 0.0, name)

    def test_images_with_few_pixels_are_ignored(self):
        b = batch()
        b['gt_mask'][1] = False
        b['gt_mask'][1, 0, :5] = True                              # < MIN_PIXELS valid pixels
        o = out_like(b)
        with torch.no_grad():
            o['log_depth'][1] += 3.0
        self.assertAlmostEqual(float(L.loss_gt(o, b)), 0.0, places=5)

    def test_structure_is_scale_invariant_gt_is_not(self):
        b = batch()
        o = out_like(b, 0.7)                                       # pure global scale error
        self.assertAlmostEqual(float(L.loss_structure(o, b)), 0.0, places=5)
        self.assertAlmostEqual(float(L.loss_gt(o, b)), 0.7, places=5)

    def test_calibration_is_the_median_scale_error(self):
        b = batch()
        self.assertAlmostEqual(float(L.loss_calib(out_like(b, -0.3), b)), 0.3, places=5)

    def test_structure_target_falls_back_to_teacher(self):
        b = batch()
        b['gt_mask'][:, :, 10:] = False
        o = out_like(b)
        self.assertAlmostEqual(float(L.loss_structure(o, b)), 0.0, places=5)           # teacher == gt there, so still perfect
        b['teacher'][:, :, 10:] *= 2.0
        self.assertGreater(float(L.loss_structure(o, b)), 0.01)

    def test_teacher_ignores_invalid_teacher_pixels(self):
        b = batch()
        b['teacher'][:, :, 5:] = 0.0
        o = out_like(b)
        with torch.no_grad():
            o['log_depth'][:, :, 5:] += 4.0
        self.assertAlmostEqual(float(L.loss_teacher(o, b)), 0.0, places=5)

    def test_edge_term_penalises_blurred_discontinuity_more_at_edges(self):
        b = batch(W=24)
        b['gt'][:, :, 12:] *= 3.0
        b['teacher'] = b['gt'].clone()
        sharp = out_like(b)
        blurred = out_like(b)
        with torch.no_grad():
            lt = torch.log(b['gt'])
            k = torch.ones(1, 1, 1, 5) / 5
            blurred['log_depth'].copy_(torch.nn.functional.conv2d(lt[:, None], k, padding=(0, 2))[:, 0])
        self.assertGreater(float(L.loss_edge(blurred, b)), float(L.loss_edge(sharp, b)) + 1e-3)

    def test_normal_zero_on_matching_plane_and_skipped_without_calibration(self):
        b = batch(B=1, depth=2.0)
        b['gt'] = torch.full((1, 16, 20), 2.0)
        b['teacher'] = b['gt'].clone()
        o = out_like(b)
        self.assertAlmostEqual(float(L.loss_normal(o, b)), 0.0, places=4)
        b['k_ok'][:] = False
        self.assertEqual(float(L.loss_normal(o, b)), 0.0)

    def test_normal_penalises_wrong_tilt(self):
        b = batch(B=1)
        b['gt'] = torch.full((1, 16, 20), 2.0)
        u = torch.arange(20).float()[None, None, :] * 0.1
        o = out_like(b)
        with torch.no_grad():
            o['log_depth'].copy_(torch.log(torch.full((1, 16, 20), 2.0) + u))
        self.assertGreater(float(L.loss_normal(o, b)), 0.01)

    def test_residual_regularisation(self):
        b = batch()
        o = out_like(b, delta_local=torch.full((2, 1, 16, 20), 0.1), gate=torch.ones(2, 1, 16, 20))
        o['delta_global'] = torch.tensor([0.2, 0.2])
        self.assertAlmostEqual(float(L.loss_reg(o, b)), 0.5 * 0.04 + 0.1, places=5)

    def test_gradients_exist_and_are_finite(self):
        b = batch()
        o = out_like(b, 0.3)
        total, parts, bad = L.compute(o, b, C.LossWeights(gt=1, teacher=.5, structure=.25, edge=.25, normal=.1, calib=.5))
        self.assertEqual(bad, [])
        total.backward()
        self.assertTrue(bool(torch.isfinite(o['log_depth'].grad).all()))
        self.assertGreater(float(o['log_depth'].grad.abs().sum()), 0)


class Risk(unittest.TestCase):
    def test_target_marks_where_the_residual_helps(self):
        gt = torch.full((1, 16, 16), 4.0)
        base = torch.log(gt).clone()
        base[:, :, :8] += 0.2                                      # left half is over-estimated; right half is exact
        delta = torch.full((1, 1, 16, 16), -0.2)                   # proposal: lower everything
        m = torch.ones(1, 16, 16, dtype=torch.bool)
        t, w = L.risk_target(base, delta, gt, m)
        self.assertEqual(float(t[0, 0, 8, 2]), 1.0)                # helps on the left
        self.assertEqual(float(t[0, 0, 8, 13]), 0.0)               # hurts on the right
        self.assertTrue(bool((w > 0).all()))

    def test_zero_proposal_carries_no_weight(self):
        gt = torch.full((1, 16, 16), 4.0)
        t, w = L.risk_target(torch.log(gt), torch.zeros(1, 1, 16, 16), gt, torch.ones(1, 16, 16, dtype=torch.bool))
        self.assertEqual(float(w.sum()), 0.0)                      # no information -> no gradient -> no trivial all-zero gate

    def test_risk_loss_trains_gate_towards_target(self):
        gt = torch.full((1, 16, 16), 4.0)
        base = torch.log(gt).clone()
        base[:, :, :8] += 0.2
        delta = torch.full((1, 1, 16, 16), -0.2)
        logit = torch.zeros(1, 1, 16, 16, requires_grad=True)
        o = {'log_depth': base.clone(), 'log_depth_base': base, 'delta_global': torch.zeros(1), 'delta_local': delta, 'gate_logit': logit}
        b = {'gt': gt, 'gt_mask': torch.ones(1, 16, 16, dtype=torch.bool)}
        loss = L.loss_risk(o, b)
        loss.backward()
        self.assertLess(float(logit.grad[0, 0, 8, 2]), 0)          # raise the gate where the residual helps (descent increases logit)
        self.assertGreater(float(logit.grad[0, 0, 8, 13]), 0)      # lower it where it hurts

    def test_risk_loss_without_gate_is_zero(self):
        o = {'log_depth': torch.zeros(1, 4, 4, requires_grad=True)}
        self.assertEqual(float(L.loss_risk(o, {})), 0.0)


class Bundle(unittest.TestCase):
    def test_zero_weight_terms_not_computed(self):
        b = batch()
        _, parts, _ = L.compute(out_like(b), b, C.LossWeights(gt=1.0))
        self.assertEqual(list(parts), ['gt'])

    def test_nonfinite_term_is_reported_and_excluded(self):
        b = batch()
        o = out_like(b)
        with torch.no_grad():
            o['log_depth'][0, 0, 0] = float('nan')
        total, parts, bad = L.compute(o, b, C.LossWeights(gt=1.0, calib=0.5))
        self.assertIn('gt', bad)

    def test_gradient_diagnostics_report_norms(self):
        p = torch.nn.Parameter(torch.tensor([0.1, 0.0, 0.0]))
        b = batch()
        o = {'log_depth': (torch.log(b['gt']) + p[0] * 2).clone(), 'log_depth_base': torch.log(b['gt']), 'delta_global': torch.zeros(2)}
        total, parts, _ = L.compute(o, b, C.LossWeights(gt=1.0, calib=0.5))
        d = L.gradient_diagnostics(parts, C.LossWeights(gt=1.0, calib=0.5), [p])
        self.assertGreater(d['gt']['grad_norm'], 0)
        self.assertAlmostEqual(d['gt']['weighted'], d['gt']['value'])

    def test_scale_bias_stats_and_gate_stats(self):
        gt = torch.full((4, 16, 16), 2.0)
        lb = torch.log(gt) - 0.3
        s = L.scale_bias_stats(torch.full((4,), 0.3), lb, gt, torch.ones(4, 16, 16, dtype=torch.bool))
        self.assertAlmostEqual(s['needed_mean'], 0.3, places=5)
        self.assertAlmostEqual(s['residual_abs'], 0.0, places=5)
        g = L.gate_stats(torch.full((1, 1, 8, 8), 0.001))
        self.assertTrue(g['collapsed'])
        g = L.gate_stats(torch.rand(1, 1, 8, 8))
        self.assertFalse(g['collapsed'])
        self.assertEqual(L.gate_stats(None), {})


if __name__ == '__main__':
    unittest.main()
