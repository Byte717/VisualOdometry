"""The two optional, default-OFF changes: the DirectDepth refiner edge gate (``ModelConfig.refine_edge_gate``) and the
camera-ray-aware surface-normal loss (``LossConfig.normal``). torch, CPU, tiny models. Lambda only: ``train_v3.sh`` runs
it in the CPU unit-test stage before any GPU work (the bf16 / CUDA variants are in ``test_gpu.py``).

    V3_LAMBDA_TESTS=1 python -m unittest depthModelMax.v3.tests.test_refine_normal -v
"""

from __future__ import annotations

import math
import unittest

from depthModelMax.v3.tests._common import lambda_only, tiny_model_overrides


def build(arch='direct', **extra):
    import torch
    from depthModelMax.v3.config import preset
    from depthModelMax.v3.model import SGTT
    torch.manual_seed(0)
    return SGTT(preset(arch, **tiny_model_overrides(**extra)))


def inputs(B=2, H=56, W=84):
    import torch
    g = torch.Generator().manual_seed(3)
    return torch.randn(B, 3, H, W, generator=g), torch.tensor([[60.0, 60.0, (W - 1) / 2, (H - 1) / 2]] * B)


def randomise(model, std=0.3, seed=5):
    """Make every zero-initialised output layer non-zero so the refiner residual is not trivially 0."""
    import torch
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if 'refiner.gate' not in n and 'pyramid.vit' not in n:
                p.add_(torch.randn(p.shape, generator=g) * std * (p.abs().mean().clamp_min(0.02)))


@lambda_only
class EdgeGateTests(unittest.TestCase):
    def test_off_by_default_and_state_dict_unchanged(self):
        from depthModelMax.v3.config import EXPERIMENTS, LossConfig, ModelConfig, model_for
        self.assertFalse(ModelConfig().refine_edge_gate)
        self.assertEqual(LossConfig().normal, 0.0)
        for e in EXPERIMENTS:
            self.assertFalse(model_for(e.name).refine_edge_gate)
        off, on = build(), build(refine_edge_gate=True)
        self.assertFalse(any('refiner.gate' in k for k in off.state_dict()))
        extra = set(on.state_dict()) - set(off.state_dict())
        self.assertEqual(extra, {'refiner.gate.weight', 'refiner.gate.bias'})
        self.assertEqual(set(off.state_dict()) - set(on.state_dict()), set())
        n_extra = sum(p.numel() for n, p in on.named_parameters() if 'refiner.gate' in n)
        self.assertEqual(n_extra, on.config.refine_hidden + 1 + 1)                 # 1x1 conv on [hidden, edge cue] + bias

    def test_enabling_reproduces_the_baseline_exactly_even_when_trained(self):
        import torch
        for arch in ('direct', 'scale'):
            off, on = build(arch), build(arch, refine_edge_gate=True)
            randomise(off)                                          # a "trained" baseline: non-zero residual
            missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)
            self.assertEqual(sorted(missing), ['refiner.gate.bias', 'refiner.gate.weight'])
            self.assertEqual(list(unexpected), [])
            off.eval()
            on.eval()
            x, K = inputs()
            with torch.no_grad():
                a, b = off(x, K if arch != 'direct' else None), on(x, K if arch != 'direct' else None)
            self.assertGreater(float(a['refine_residual'].abs().max()), 1e-4, arch)       # the test is not vacuous
            self.assertTrue(torch.equal(a['log_depth'], b['log_depth']), arch)             # bit-identical
            self.assertTrue(torch.equal(a['depth'], b['depth']), arch)
            self.assertTrue(bool((b['refine_gate'] == 1.0).all()), arch)

    def _loss(self, model, x, depth):
        import torch
        from depthModelMax.v3.config import LossConfig
        from depthModelMax.v3.losses import compute_losses, targets
        lc = LossConfig()
        return compute_losses(model(x), targets(depth, torch.ones_like(depth, dtype=torch.bool), lc), lc)['total']

    def test_fresh_direct_depth_gate_gradient_is_zero_then_learns(self):
        """rho = R tanh(g raw): d rho / d g = R sech^2(g raw) raw. A FRESH model has raw == 0 (zero-initialised correction),
        so the gate gradient is exactly zero at step 0; the correction layer's is not (g = 1). After one real optimiser
        step raw != 0 and the gate receives a gradient and moves."""
        import torch
        m = build(refine_edge_gate=True)
        x, _ = inputs()
        depth = torch.rand(2, 1, 56, 84) * 4 + 1
        self._loss(m, x, depth).backward()
        self.assertIsNotNone(m.refiner.gate.weight.grad)
        self.assertEqual(float(m.refiner.gate.weight.grad.abs().max()), 0.0)
        self.assertEqual(float(m.refiner.gate.bias.grad.abs().max()), 0.0)
        self.assertGreater(float(m.refiner.correction.weight.grad.abs().max()), 0.0)
        new = [p for n, p in m.named_parameters() if 'pyramid.vit' not in n]
        opt = torch.optim.AdamW(new, lr=1e-2)
        opt.step()                                                   # step 1: only the correction layer moves
        self.assertEqual(float(m.refiner.gate.weight.abs().max()), 0.0)
        self.assertGreater(float(m.refiner.correction.weight.abs().max()), 0.0)
        opt.zero_grad()
        self._loss(m, x, depth).backward()                           # step 2: raw != 0, so the gate has a gradient
        gw = m.refiner.gate.weight.grad
        self.assertTrue(bool(torch.isfinite(gw).all()))
        self.assertGreater(float(gw.abs().max()), 0.0)
        self.assertGreater(float(m.refiner.gate.bias.grad.abs().max()), 0.0)
        opt.step()
        self.assertGreater(float(m.refiner.gate.weight.abs().max()), 0.0)     # and it moves: the gate learns

    def test_warm_started_gate_is_equivalent_but_learns_from_the_first_step(self):
        """DirectDepth warm-started from a trained (non-zero residual) checkpoint: prediction-identical to the baseline,
        yet the gate already has a non-zero gradient at step 0 because raw != 0."""
        import torch
        from depthModelMax.v3.train import load_warm
        base = build()
        randomise(base)                                              # stands in for the trained DirectDepth checkpoint
        on = build(refine_edge_gate=True)
        self.assertEqual(load_warm(on, base.state_dict()), ['refiner.gate.weight', 'refiner.gate.bias'])
        x, _ = inputs()
        depth = torch.rand(2, 1, 56, 84) * 4 + 1
        base.eval()
        on.eval()
        with torch.no_grad():
            a, b = base(x), on(x)
        self.assertGreater(float(a['refine_residual'].abs().max()), 1e-4)            # not vacuous
        self.assertTrue(torch.equal(a['log_depth'], b['log_depth']))                  # initially prediction-equivalent
        on.train()
        loss0 = self._loss(on, x, depth)
        loss0.backward()
        gw, gb = on.refiner.gate.weight.grad, on.refiner.gate.bias.grad
        self.assertTrue(bool(torch.isfinite(gw).all()) and bool(torch.isfinite(gb).all()))
        self.assertGreater(float(gw.abs().max()), 0.0)                                # gradient at step 0 (raw != 0)
        gnorm = float(torch.sqrt((gw ** 2).sum() + (gb ** 2).sum()))
        with torch.no_grad():                                        # one normalised gradient step on the gate only
            for p in (on.refiner.gate.weight, on.refiner.gate.bias):
                p -= (3e-2 / gnorm) * p.grad
        on.zero_grad()
        on.eval()
        with torch.no_grad():
            c = on(x)
        self.assertFalse(torch.equal(a['log_depth'], c['log_depth']))                 # the gate has learned something
        self.assertLess(float(self._loss(on, x, depth)), float(loss0.detach()))       # in the loss-decreasing direction

    def test_flag_off_leaves_inference_and_checkpoint_loading_unchanged(self):
        """A legacy config (written before the field existed) and legacy-format checkpoints still load strictly, build no
        gate, and predict exactly what the original model predicts."""
        import tempfile
        import torch
        from depthModelMax.v3.model import FULL_FORMAT, INFER_FORMAT, load_inference
        orig = build()
        randomise(orig)
        orig.eval()
        legacy_cfg = {k: v for k, v in orig.config.to_dict().items() if k != 'refine_edge_gate'}
        legacy_cfg['pretrained'] = False
        rgb = torch.rand(1, 3, 50, 75)
        with tempfile.TemporaryDirectory() as t:
            torch.save({'format': INFER_FORMAT, 'state_dict': orig.state_dict(), 'model_config': legacy_cfg}, f'{t}/infer.pt')
            torch.save({'format': FULL_FORMAT, 'model': orig.state_dict(), 'ema': orig.state_dict(), 'model_config': legacy_cfg}, f'{t}/full.pt')
            for name in ('infer', 'full'):
                loaded = load_inference(f'{t}/{name}.pt')                    # strict: any extra / missing key would raise
                self.assertIsNone(loaded.refiner.gate)
                self.assertEqual(set(loaded.state_dict()), set(orig.state_dict()))
                self.assertFalse(loaded.config.refine_edge_gate)
                self.assertTrue(torch.equal(orig.predict(rgb), loaded.predict(rgb)))

    def test_the_gate_cannot_widen_the_residual_bound_and_can_switch_it_off(self):
        import torch
        m = build(refine_edge_gate=True).eval()
        randomise(m, std=1.0)
        x, _ = inputs()
        with torch.no_grad():
            m.refiner.gate.weight.normal_(0, 3.0)
            o = m(x)
            self.assertLessEqual(float(o['refine_residual'].abs().max()), m.config.refine_max + 1e-6)   # bound unchanged
            self.assertTrue(bool(((o['refine_gate'] >= 0) & (o['refine_gate'] <= 2)).all()))     # the (0, 2) range
            m.refiner.gate.weight.zero_()
            m.refiner.gate.bias.fill_(-30.0)                        # g -> 0: the residual is switched off
            off = m(x)
        self.assertLess(float(off['refine_residual'].abs().max()), 1e-6)
        self.assertTrue(torch.allclose(off['log_depth'], off['coarse_log_depth'], atol=1e-6))

    def test_edge_cue_marks_depth_steps_and_not_flat_regions(self):
        import torch
        from depthModelMax.v3.refine import edge_cue
        z = torch.zeros(1, 1, 16, 32)
        z[..., 16:] = math.log(2.0)                                  # a 2x depth step at column 16
        e = edge_cue(z)
        self.assertGreater(float(e[0, 0, 8, 15]), 0.99)
        self.assertGreater(float(e[0, 0, 8, 16]), 0.99)              # widened by one pixel
        self.assertEqual(float(e[0, 0, 8, 4]), 0.0)
        self.assertEqual(float(e[0, 0, 8, 28]), 0.0)

    def test_old_checkpoints_load_and_inference_roundtrip_with_the_flag(self):
        import tempfile
        import torch
        from depthModelMax.v3.model import INFER_FORMAT, load_inference
        from depthModelMax.v3.train import load_warm
        base = build()
        on = build(refine_edge_gate=True)
        self.assertEqual(load_warm(on, base.state_dict()), ['refiner.gate.weight', 'refiner.gate.bias'])
        broken = {k: v for k, v in base.state_dict().items() if not k.startswith('depth_head')}
        with self.assertRaises(RuntimeError):                         # only the gate may be missing
            load_warm(build(refine_edge_gate=True), broken)
        cfg = {**on.config.to_dict(), 'pretrained': False}
        with tempfile.TemporaryDirectory() as t:
            torch.save({'format': INFER_FORMAT, 'state_dict': on.state_dict(), 'model_config': cfg}, f'{t}/c.pt')
            loaded = load_inference(f'{t}/c.pt')
        self.assertTrue(loaded.config.refine_edge_gate)
        # a baseline (flag-less) config dict still builds the baseline model
        from depthModelMax.v3.config import ModelConfig
        legacy = {k: v for k, v in base.config.to_dict().items() if k != 'refine_edge_gate'}
        self.assertFalse(ModelConfig.from_dict(legacy).refine_edge_gate)


def plane_depth(K, hw, n):
    """Optical-axis depth of the plane n . X = 3 (n unit) on the pixel grid of intrinsics K (torch)."""
    import torch
    from depthModelMax.v3.geometry import rays
    r = rays(K, hw, hw)
    nn = torch.tensor(n, dtype=torch.float32).view(1, 3, 1, 1)
    return 3.0 / (nn * r).sum(1, keepdim=True)


@lambda_only
class NormalLossTests(unittest.TestCase):
    def setUp(self):
        import torch
        from depthModelMax.v3.config import LossConfig
        self.torch = torch
        self.lc = LossConfig(normal=1.0)
        self.hw = (56, 84)
        self.K = torch.tensor([[60.0, 60.0, 41.5, 27.5]])

    def run_loss(self, pred_depth, gt_depth, mask=None, cfg=None, K=None, requires_grad=True):
        torch = self.torch
        from depthModelMax.v3.losses import surface_normal_loss, targets
        cfg = cfg or self.lc
        mask = torch.ones_like(gt_depth, dtype=torch.bool) if mask is None else mask
        tg = targets(gt_depth, mask, cfg)
        pred_log = pred_depth.log().clone().requires_grad_(requires_grad)
        loss, deg = surface_normal_loss(pred_log, tg['gt_log'], tg['mask'], tg['band'], self.K if K is None else K, cfg)
        return loss, deg, pred_log

    def test_zero_for_the_right_surface_and_positive_for_a_wrong_one(self):
        torch = self.torch
        for n in ((0.0, 0.0, 1.0), (0.0, 0.6, 0.8), (0.3, 0.0, 0.954)):
            nn = torch.tensor(n)
            gt = plane_depth(self.K, self.hw, (n[0] / float(nn.norm()), n[1] / float(nn.norm()), n[2] / float(nn.norm())))
            loss, deg, _ = self.run_loss(gt.clone(), gt)
            self.assertLess(float(loss), 1e-5, n)
            self.assertLess(float(deg), 0.5, n)
        gt = plane_depth(self.K, self.hw, (0.0, 0.6, 0.8))
        wrong = torch.full_like(gt, 3.0)                                # fronto-parallel prediction of a tilted floor
        loss, deg, _ = self.run_loss(wrong, gt)
        self.assertGreater(float(loss), 0.01)
        self.assertGreater(float(deg), 20.0)                           # ~ the 36.9 deg between the two normals

    def test_camera_intrinsics_matter(self):
        """The same prediction error costs a different normal error under a different focal length."""
        torch = self.torch
        gt = plane_depth(self.K, self.hw, (0.0, 0.6, 0.8))
        ramp = gt * torch.exp(torch.linspace(-0.2, 0.2, self.hw[0]).view(1, 1, -1, 1))        # log-depth gradient error
        a, _, _ = self.run_loss(ramp, gt)
        K2 = self.K.clone()
        K2[:, :2] *= 2.0
        b, _, _ = self.run_loss(ramp, gt, K=K2)
        self.assertNotAlmostEqual(float(a), float(b), places=4)

    def test_no_gradient_reaches_the_ground_truth(self):
        torch = self.torch
        from depthModelMax.v3.losses import surface_normal_loss, targets
        gt = plane_depth(self.K, self.hw, (0.0, 0.6, 0.8))
        tg = targets(gt, torch.ones_like(gt, dtype=torch.bool), self.lc)
        gt_log = tg['gt_log'].clone().requires_grad_(True)
        pred_log = torch.full_like(gt, 3.0).log().requires_grad_(True)
        loss, _ = surface_normal_loss(pred_log, gt_log, tg['mask'], tg['band'], self.K, self.lc)
        loss.backward()
        self.assertIsNone(gt_log.grad)
        self.assertTrue(bool(torch.isfinite(pred_log.grad).all()))      # incl. border pixels (zero normals)
        self.assertGreater(float(pred_log.grad.abs().max()), 0.0)

    def test_no_supervision_across_a_depth_discontinuity(self):
        torch = self.torch
        H, W = self.hw
        gt = torch.full((1, 1, H, W), 2.0)
        gt[..., 42:] = 6.0                                              # a 3x depth step between columns 41 and 42
        pred = gt.clone()
        base, _, _ = self.run_loss(pred.clone(), gt)
        pred[..., 41:43] *= 1.7                                         # corrupt the prediction only AT the boundary
        pert, _, _ = self.run_loss(pred, gt)
        self.assertAlmostEqual(float(base), float(pert), places=6)      # the boundary is never trained by this term
        pred = gt.clone()
        pred[..., :, 10:14] *= 1.7                                      # but a corruption inside a smooth surface IS penalised
        inner, _, _ = self.run_loss(pred, gt)
        self.assertGreater(float(inner), float(base) + 1e-4)

    def test_invalid_missing_far_and_unknown_camera_cases(self):
        torch = self.torch
        gt = plane_depth(self.K, self.hw, (0.0, 0.6, 0.8))
        wrong = torch.full_like(gt, 3.0)
        none = torch.zeros_like(gt, dtype=torch.bool)
        loss, deg, p = self.run_loss(wrong, gt, mask=none)               # no valid GT at all
        self.assertEqual(float(loss), 0.0)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(p.grad).all()))
        holes = torch.ones_like(gt, dtype=torch.bool)
        holes[..., ::2, ::3] = False                                     # Kinect-like holes: finite, no NaN
        loss, _, p = self.run_loss(wrong, gt, mask=holes)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)) and bool(torch.isfinite(p.grad).all()))
        far = plane_depth(self.K, self.hw, (0.0, 0.6, 0.8)) * 40.0       # beyond normal_max_depth: LiDAR-range, ignored
        loss, _, _ = self.run_loss(torch.full_like(far, 100.0), far)
        self.assertEqual(float(loss), 0.0)
        loss, _, _ = self.run_loss(wrong, gt, K=torch.zeros(1, 4))       # uncalibrated sample: skipped
        self.assertEqual(float(loss), 0.0)
        from depthModelMax.v3.config import LossConfig
        strict = LossConfig(normal=1.0, normal_min_cos=0.99)             # the tilted floor is "grazing" for this threshold
        loss, _, _ = self.run_loss(wrong, gt, cfg=strict)
        self.assertEqual(float(loss), 0.0)

    def test_off_by_default_changes_nothing_and_on_adds_one_weighted_term(self):
        torch = self.torch
        from depthModelMax.v3.config import LossConfig
        from depthModelMax.v3.losses import compute_losses, targets
        m = build('direct')
        x, K = inputs()
        out = m(x)
        depth = (out['log_depth'].detach() + 0.1).exp()
        tg = targets(depth, torch.ones_like(depth, dtype=torch.bool), LossConfig())
        off = compute_losses(out, tg, LossConfig())
        off_cam = compute_losses(out, tg, LossConfig(), None, K)             # camera given, weight 0: not computed
        self.assertNotIn('normal', off)
        self.assertEqual(set(off), set(off_cam))
        self.assertTrue(torch.equal(off['total'], off_cam['total']))
        on = compute_losses(out, tg, LossConfig(normal=0.2), None, K)
        self.assertIn('normal', on)
        self.assertIn('diag_normal_deg', on)
        self.assertAlmostEqual(float(on['total']), float(off['total']) + 0.2 * float(on['normal']), places=5)
        on['total'].backward()
        self.assertTrue(all(bool(torch.isfinite(p.grad).all()) for p in m.parameters() if p.grad is not None))

    def test_normals_from_depth_step_parameter(self):
        torch = self.torch
        from depthModelMax.v3.geometry import normals_from_depth
        z = torch.full((1, 1, 20, 30), 2.5)
        K = torch.tensor([[40.0, 40.0, 14.5, 9.5]])
        n1, v1 = normals_from_depth(z, K)
        n2, v2 = normals_from_depth(z, K, step=2)
        self.assertTrue(torch.allclose(n1[0, :, 5, 5], torch.tensor([0.0, 0.0, 1.0]), atol=1e-5))
        self.assertTrue(torch.allclose(n2[0, :, 5, 5], torch.tensor([0.0, 0.0, 1.0]), atol=1e-5))
        self.assertTrue(bool(v1[0, 0, 1:-1, 1:-1].all()) and not bool(v1[0, 0, 0].any()))
        self.assertTrue(bool(v2[0, 0, 2:-2, 2:-2].all()) and not bool(v2[0, 0, 1].any()))


if __name__ == '__main__':
    unittest.main()
