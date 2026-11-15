"""The three SGTT configurations with a tiny random backbone (torch, CPU). Lambda only.

Covers: shapes, finite positive depth, direct log-depth reconstruction, global/local scale identifiability,
scene-scale gradients, the focal prior, the unknown-camera path, plane validity and masking, surface-token
diversity, freeform/structured fusion, geometry gradients, losses on empty masks, predict() resizing and
intrinsics, checkpoint initialisation / inference loading, DINOv2-L backbone compatibility, uncertainty head.

    V3_LAMBDA_TESTS=1 python -m unittest depthModelMax.v3.tests.test_model -v
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from depthModelMax.v3.tests._common import lambda_only, tiny_model_overrides


def num(t) -> float:
    """Python float of a (possibly grad-tracking) scalar tensor, detached first."""
    return float(t.detach()) if hasattr(t, 'detach') else float(t)


def build(arch, **extra):
    from depthModelMax.v3.config import preset
    from depthModelMax.v3.model import SGTT
    import torch
    torch.manual_seed(0)
    return SGTT(preset(arch, **tiny_model_overrides(**extra)))


def batch(B=2, H=56, W=84):
    import torch
    g = torch.Generator().manual_seed(1)
    x = torch.randn(B, 3, H, W, generator=g)
    K = torch.tensor([[60.0, 60.0, (W - 1) / 2, (H - 1) / 2]] * B)
    depth = (torch.rand(B, 1, H, W, generator=g) * 4 + 1)
    return x, K, depth


@lambda_only
class ModelTests(unittest.TestCase):
    def test_three_configurations_shapes_and_finite(self):
        import torch
        x, K, _ = batch()
        for arch in ('direct', 'scale', 'geometry'):
            m = build(arch).eval()
            with torch.no_grad():
                out = m(x, K)
            self.assertEqual(tuple(out['log_depth'].shape), (2, 1, 56, 84), arch)
            self.assertEqual(tuple(out['half_log_depth'].shape), (2, 1, 28, 42), arch)
            self.assertTrue(bool(torch.isfinite(out['depth']).all() and (out['depth'] > 0).all()), arch)
            self.assertEqual('global_log_scale' in out, arch != 'direct')
            self.assertEqual('assign' in out, arch == 'geometry')

    def test_direct_log_depth_reconstruction(self):
        import torch
        from depthModelMax.v3.model import OUT_LOG_MAX, OUT_LOG_MIN
        x, K, _ = batch()
        m = build('direct').eval()
        with torch.no_grad():
            out = m(x)
        self.assertTrue(torch.allclose(out['log_depth'], out['coarse_log_depth'] + out['refine_residual']))
        self.assertTrue(torch.allclose(out['depth'], out['log_depth'].clamp(OUT_LOG_MIN, OUT_LOG_MAX).exp()))
        self.assertTrue(torch.allclose(out['direct_log_depth'], torch.full_like(out['direct_log_depth'], math.log(4.0))))

    def test_scale_identifiability(self):
        import torch
        x, K, _ = batch()
        m = build('scale').eval()
        with torch.no_grad():
            s0 = m(x, K)['local_log_scale']
        self.assertEqual(num(s0.abs().max()), 0.0)                       # intended: s = 0 at initialisation
        torch.nn.init.normal_(m.scale.local_out.weight, std=1.0)          # a non-zero output layer must give a
        torch.nn.init.normal_(m.depth_head[-1].weight, std=0.5)           # spatially varying s(x); ~1e-7 here
        torch.nn.init.normal_(m.refiner.correction.weight, std=0.5)       # means the branch is inactive
        with torch.no_grad():
            out = m(x, K)
        r, s, g = out['rel_log_depth'], out['local_log_scale'], out['global_log_scale']
        self.assertLess(num(r.mean((2, 3)).abs().max()), 1e-4)
        self.assertLess(num(s.mean((2, 3)).abs().max()), 1e-4)
        self.assertGreater(num(s.abs().max()), 1e-3)
        self.assertGreater(num(s.flatten(1).std(1).min()), 1e-4)        # varies over the image in every sample
        self.assertLessEqual(num(s.abs().max()), 2 * m.config.local_scale_max + 1e-5)
        self.assertTrue(torch.allclose(out['direct_log_depth'].mean((1, 2, 3)), g, atol=1e-4))
        self.assertLess(num(out['refine_residual'].mean((2, 3)).abs().max()), 1e-4)

    def test_local_scale_receives_gradient_at_initialisation(self):
        """Regression for the inactive-branch bug: with s = 0 at init, the metric loss must still give the local
        output layer (and the local attention) a clearly non-zero gradient when the error varies over the image."""
        import torch
        from depthModelMax.v3.config import LossConfig
        from depthModelMax.v3.losses import compute_losses, targets
        x, K, _ = batch()
        m = build('scale')
        out = m(x, K)
        H, W = x.shape[-2:]
        ramp = torch.linspace(-0.4, 0.4, W).view(1, 1, 1, W).expand(2, 1, H, W)
        depth = (out['log_depth'].detach() + ramp).exp()                  # error = a left-right scale gradient
        T = compute_losses(out, targets(depth, torch.ones_like(depth, dtype=torch.bool), LossConfig()), LossConfig())
        T['metric'].backward()
        self.assertGreater(num(m.scale.local_out.weight.grad.abs().max()), 1e-4)
        for name in ('local_norm', 'local_mlp'):
            gs = [p.grad for p in getattr(m.scale, name).parameters() if p.grad is not None]
            self.assertTrue(gs, name)

    def test_local_scale_learns_a_spatial_correction(self):
        """Only the local-branch parameters train; they must fit a smooth left-right log-scale ramp that r, g and the
        refiner are frozen out of. The fitted s(x) must correlate with the ramp and the loss must drop."""
        import torch
        m = build('scale')
        x, K, _ = batch()
        for p in m.parameters():
            p.requires_grad_(False)
        local = [p for n, p in m.scale.named_parameters() if n.startswith('local_')]
        for p in local:
            p.requires_grad_(True)
        with torch.no_grad():
            base = m(x, K)['log_depth']
        H, W = x.shape[-2:]
        ramp = torch.linspace(-0.3, 0.3, W).view(1, 1, 1, W).expand_as(base)
        target = base + ramp
        opt = torch.optim.Adam(local, lr=1e-2)
        first = None
        for _ in range(100):
            loss = (m(x, K)['log_depth'] - target).abs().mean()
            first = num(loss) if first is None else first
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            out = m(x, K)
            last = num((out['log_depth'] - target).abs().mean())
            s = out['local_log_scale'].mean(2)                             # (B, 1, W/2): column profile
            col = torch.linspace(-1, 1, s.shape[-1]).expand_as(s)
            corr = ((s - s.mean(-1, keepdim=True)) * col).sum(-1) / (s.std(-1) * col.std(-1) * (s.shape[-1] - 1) + 1e-9)
        self.assertLess(last, 0.7 * first)
        self.assertGreater(num(corr.min()), 0.8)
        self.assertGreater(num(out['local_log_scale'].abs().max()), 0.05)

    def test_local_scale_cannot_absorb_a_global_offset(self):
        """g is computed without the local branch, and any constant the local branch produces is removed by the
        centring: pushing the local output by a large constant changes neither g nor the image-mean log-depth."""
        import torch
        x, K, _ = batch()
        m = build('scale').eval()
        torch.nn.init.normal_(m.scale.local_out.weight, std=0.5)
        with torch.no_grad():
            a = m(x, K)
            m.scale.local_out.bias.fill_(50.0)                            # tanh saturates: s would be +0.5 everywhere
            b = m(x, K)
        self.assertTrue(torch.equal(a['global_log_scale'], b['global_log_scale']))
        for o in (a, b):
            self.assertLess(num(o['local_log_scale'].mean((2, 3)).abs().max()), 1e-5)
            self.assertTrue(torch.allclose(o['direct_log_depth'].mean((1, 2, 3)), o['global_log_scale'], atol=1e-4))
        self.assertLess(num(b['local_log_scale'].abs().max()), num(a['local_log_scale'].abs().max()) + 1e-6)

    def test_centring_uses_only_the_unpadded_region(self):
        """Deterministic: a known non-uniform field and a known padding mask. The masked mean is the mean of the
        valid cells only, padding values never change the centred valid values, and the result is zero-mean on the
        valid region but NOT over the full (padded) grid."""
        import torch
        from depthModelMax.v3.layers import masked_mean, resize_mask
        from depthModelMax.v3.scale import upsample_local
        s14 = torch.arange(24.0).view(1, 1, 4, 6) / 10                    # rows 0-2 valid, row 3 + col 5 padding
        mask = torch.zeros(1, 1, 56, 84)
        mask[..., :42, :70] = 1.0                                         # unpadded image: 42 x 70 of 56 x 84
        m14 = resize_mask(mask, (4, 6))
        self.assertEqual(m14[0, 0].tolist(), [[1, 1, 1, 1, 1, 0]] * 3 + [[0] * 6])
        self.assertAlmostEqual(num(masked_mean(s14, m14)), num(s14[..., :3, :5].mean()), places=6)
        c = s14 - masked_mean(s14, m14)
        self.assertAlmostEqual(num(masked_mean(c, m14)), 0.0, places=6)
        self.assertGreater(abs(num(c.mean())), 0.1)                       # padding is excluded, not averaged in
        s_pad = s14.clone()
        s_pad[..., 3, :] = 100.0
        s_pad[..., :, 5] = -100.0
        c2 = s_pad - masked_mean(s_pad, m14)
        self.assertTrue(torch.allclose(c2[..., :3, :5], c[..., :3, :5]))   # padded values never move valid values
        u = upsample_local(s14, (28, 42), mask)                          # stride-2 grid, re-centred with its mask
        m2 = resize_mask(mask, (28, 42))
        self.assertAlmostEqual(num(masked_mean(u, m2)), 0.0, places=5)
        self.assertGreater(abs(num(u.mean())), 1e-3)

    def test_zero_mean_constraints_on_unpadded_region(self):
        """Model level with real padding (predict on 50x75 -> 70x105 padded to 70x112): the image mask comes from the
        padding geometry alone, and r, s and the refinement residual are zero-mean over the unpadded region."""
        import torch
        from depthModelMax.v3.layers import masked_mean, resize_mask
        m = build('scale').eval()
        torch.nn.init.normal_(m.scale.local_out.weight, std=1.0)
        torch.nn.init.normal_(m.depth_head[-1].weight, std=0.5)
        torch.nn.init.normal_(m.refiner.correction.weight, std=0.5)
        rgb = torch.rand(2, 3, 50, 75)
        x, K, mask, hw = m.prepare(rgb, (65.0, 65.0, 37.0, 24.5))
        self.assertEqual(hw, (70, 105))
        expected = torch.zeros(2, 1, 70, 112)
        expected[..., :70, :105] = 1.0
        self.assertTrue(torch.equal(mask, expected))                      # padding geometry only, no labels
        with torch.no_grad():
            out = m(x, K, None, mask, hw)
            m2 = resize_mask(mask, tuple(out['rel_log_depth'].shape[-2:]))
            self.assertLess(num(m2.mean()), 1.0)                          # padding really present at stride 2
            for key in ('rel_log_depth', 'local_log_scale'):
                self.assertLess(num(masked_mean(out[key], m2).abs().max()), 1e-4, key)
            self.assertGreater(num(out['local_log_scale'].flatten(1).std(1).min()), 1e-4)
            self.assertTrue(torch.allclose(masked_mean(out['direct_log_depth'], m2).flatten(), out['global_log_scale'],
                                           atol=1e-4))
            self.assertLess(num(masked_mean(out['refine_residual'], mask).abs().max()), 1e-4)
            x2 = x.clone()
            x2[..., hw[1]:] = 3.0                                         # different padded content
            o2 = m(x2, K, None, mask, hw)
            for key in ('rel_log_depth', 'local_log_scale'):
                self.assertLess(num(masked_mean(o2[key], m2).abs().max()), 1e-4, key)

    def test_scene_scale_gradients_only_reach_g(self):
        import torch
        from depthModelMax.v3.config import LossConfig
        from depthModelMax.v3.losses import compute_losses, targets
        x, K, depth = batch()
        m = build('scale')
        out = m(x, K)
        T = compute_losses(out, targets(depth, torch.ones_like(depth, dtype=torch.bool), LossConfig()), LossConfig())
        T['scale'].backward(retain_graph=True)
        self.assertGreater(num(m.scale.g_bias.grad.abs()), 0.0)
        dh = [p.grad for p in m.depth_head.parameters()]
        self.assertTrue(all(g is None or num(g.abs().max()) == 0.0 for g in dh), 'scale loss leaked into r(x)')
        m.zero_grad()
        T['metric'].backward()
        self.assertGreater(num(m.scale.g_bias.grad.abs()), 0.0)

    def test_focal_prior_and_unknown_camera(self):
        import torch
        x, K, _ = batch()
        m = build('scale').eval()
        K2 = K.clone()
        K2[:, :2] *= 2
        with torch.no_grad():
            g1 = m(x, K)['global_log_scale']
            g2 = m(x, K2)['global_log_scale']
            o3 = m(x, None)
        # g_head starts at zero, so only the prior and the camera token move g; beta = 1 at init
        self.assertTrue(torch.allclose(g2 - g1, torch.full_like(g1, math.log(2.0)), atol=0.05))
        self.assertTrue(bool(torch.isfinite(o3['depth']).all()))
        self.assertFalse(bool(o3['camera_known'].any()))
        self.assertTrue(torch.allclose(o3['camera_used'][:, 0], o3['focal_est']))

    def test_geometry_assignment_gate_fusion(self):
        import torch
        x, K, _ = batch()
        m = build('geometry').eval()
        with torch.no_grad():
            out = m(x, K)
        A, valid, w = out['assign'], out['plane_valid'], out['gate']
        anyv = out['surface_any_valid']
        self.assertTrue(bool((A[~valid] == 0).all()))
        s = A.sum(1, keepdim=True)
        self.assertTrue(torch.allclose(s[anyv], torch.ones_like(s[anyv]), atol=1e-4))
        self.assertTrue(bool(((w >= 0) & (w <= 1)).all()))
        self.assertTrue(bool((w[~anyv] == 0).all()))
        fused = (1 - w) * out['direct_log_depth'] + w * out['surface_log_depth']
        self.assertTrue(torch.allclose(out['half_log_depth'], fused, atol=1e-5))
        self.assertGreater(num(w.mean()), 0.1)                             # geometry is used from the start

    def test_surface_tokens_start_diverse(self):
        import torch
        x, K, _ = batch()
        m = build('geometry').eval()
        with torch.no_grad():
            n = m(x, K)['plane_normals'][0]
        cos = (n @ n.T).clamp(-1, 1)
        iu = torch.triu_indices(n.shape[0], n.shape[0], 1)
        ang = torch.rad2deg(torch.acos(cos[iu[0], iu[1]]))
        self.assertGreater(num(ang.mean()), 1.0)
        self.assertTrue(torch.allclose(n.norm(dim=-1), torch.ones(n.shape[0]), atol=1e-5))

    def test_all_planes_invalid_falls_back_to_freeform(self):
        import torch
        x, K, _ = batch()
        m = build('geometry').eval()
        with torch.no_grad():
            m.surface.normal_head.weight.zero_()
            m.surface.normal_head.bias.copy_(torch.tensor([0.0, 0.0, -1.0]))
            out = m(x, K)
        self.assertFalse(bool(out['plane_valid'].any()))
        self.assertTrue(bool((out['gate'] == 0).all()))
        self.assertTrue(torch.allclose(out['half_log_depth'], out['direct_log_depth']))
        self.assertTrue(bool(torch.isfinite(out['depth']).all()))

    def test_geometry_gradients(self):
        import torch
        from depthModelMax.v3.config import LossConfig
        from depthModelMax.v3.losses import compute_losses, targets
        x, K, depth = batch()
        m = build('geometry')
        out = m(x, K)
        T = compute_losses(out, targets(depth, torch.ones_like(depth, dtype=torch.bool), LossConfig()), LossConfig(),
                           K[:, 0])
        self.assertTrue(all(bool(torch.isfinite(v.detach())) for v in T.values()))
        T['total'].backward()
        for name in ('normal_head', 'offset_head', 'token_embed', 'gate', 'queries'):
            mod = getattr(m.surface, name)
            ps = [mod] if isinstance(mod, torch.nn.Parameter) else list(mod.parameters())
            gs = [p.grad for p in ps if p.grad is not None]
            self.assertTrue(gs, name)
            self.assertTrue(all(bool(torch.isfinite(g).all()) for g in gs), name)
            self.assertGreater(max(num(g.abs().max()) for g in gs), 0.0, name)

    def test_geometry_fusion_keeps_scale_gradients(self):
        """The gated fusion must not cut the scale branch off: g (through the freeform path and the plane offsets)
        and the local correction s (through (1 - w) * log z_direct) both receive gradient in GeometryFormer."""
        import torch
        from depthModelMax.v3.config import LossConfig
        from depthModelMax.v3.losses import compute_losses, targets
        x, K, depth = batch()
        m = build('geometry')
        out = m(x, K)
        self.assertGreater(num((1 - out['gate']).min()), 0.0)            # the freeform path is never fully gated off
        T = compute_losses(out, targets(depth, torch.ones_like(depth, dtype=torch.bool), LossConfig()), LossConfig(),
                           K[:, 0])
        T['metric'].backward(retain_graph=True)
        self.assertGreater(num(m.scale.g_bias.grad.abs()), 0.0)
        self.assertGreater(num(m.scale.local_out.weight.grad.abs().max()), 0.0)
        m.zero_grad()
        g = out['global_log_scale']
        dg = torch.autograd.grad(out['plane_log_offset'].sum(), g, retain_graph=True)[0]
        self.assertTrue(torch.allclose(dg, torch.full_like(dg, out['plane_log_offset'].shape[1])))   # planes ride on g

    def test_losses_finite_with_no_valid_pixels(self):
        import torch
        from depthModelMax.v3.config import LossConfig
        from depthModelMax.v3.losses import compute_losses, targets
        x, K, depth = batch()
        m = build('geometry')
        out = m(x, K)
        T = compute_losses(out, targets(depth, torch.zeros_like(depth, dtype=torch.bool), LossConfig()), LossConfig(), K[:, 0])
        self.assertTrue(all(bool(torch.isfinite(v.detach())) for v in T.values()))
        T['total'].backward()

    def test_predict_any_size_and_intrinsics(self):
        import torch
        from depthModelMax.v3.geometry import scale_camera
        m = build('scale').eval()
        rgb = torch.rand(1, 3, 50, 75)
        K = (65.0, 65.0, 37.0, 24.5)
        d, out = m.predict(rgb, K, return_all=True)
        self.assertEqual(tuple(d.shape), (1, 50, 75))
        self.assertTrue(bool(torch.isfinite(d).all() and (d > 0).all()))
        x, Kin, mask, hw = m.prepare(rgb, K)
        self.assertEqual(hw, (70, 105))
        self.assertEqual(tuple(x.shape[-2:]), (70, 112))
        self.assertTrue(torch.allclose(Kin, scale_camera(torch.tensor([K]), 105 / 75, 70 / 50)))
        self.assertEqual(num(mask[..., :70, :105].min()), 1.0)
        self.assertEqual(num(mask[..., 105:].max()), 0.0)

    def test_checkpoint_init_and_inference_loading(self):
        import torch
        from depthModelMax.v3.model import INFER_FORMAT, init_from_checkpoint, load_inference
        src = build('direct')
        geo = build('geometry')
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'direct.pt'
            torch.save({'format': INFER_FORMAT, 'state_dict': src.state_dict(), 'model_config': src.config.to_dict()}, p)
            rep = init_from_checkpoint(geo, p, log=lambda *_: None)
            self.assertGreater(rep['reused_by_component'].get('backbone', 0), 0)
            self.assertGreater(rep['reused_by_component'].get('pyramid', 0), 0)
            self.assertGreater(rep['fresh_by_component'].get('surface', 0), 0)
            self.assertTrue(torch.equal(geo.pyramid.fuse14.proj.weight, src.pyramid.fuse14.proj.weight))
            loaded = load_inference(p)
            x, _, _ = batch(1)
            with torch.no_grad():
                self.assertTrue(torch.allclose(loaded(x)['log_depth'], src.eval()(x)['log_depth'], atol=1e-5))

    def test_own_checkpointed_vit_path_matches_timm(self):
        import torch
        m = build('geometry', grad_checkpointing=True)
        x, _, _ = batch()
        pyr = m.pyramid
        pyr.set_trainable_blocks(-1)
        with torch.no_grad():
            a, pa = pyr.vit_intermediates(x, checkpointed=False)
            b, pb = pyr.vit_intermediates(x, checkpointed=True)
        for u, v in zip(a + pa, b + pb):
            self.assertEqual(tuple(u.shape), tuple(v.shape))
            self.assertTrue(torch.allclose(u, v, atol=1e-5))

    def test_partly_unfrozen_vit_gets_gradients_with_checkpointing(self):
        import torch
        m = build('direct', grad_checkpointing=True).train()
        torch.nn.init.normal_(m.depth_head[-1].weight, std=0.1)
        torch.nn.init.normal_(m.refiner.correction.weight, std=0.1)
        m.pyramid.set_trainable_blocks(1)                     # only the top block (and the final norm)
        x, K, _ = batch()
        m(x, K)['log_depth'].mean().backward()
        top = list(m.pyramid.vit.blocks)[-1]
        self.assertTrue(any(p.grad is not None and num(p.grad.abs().max()) > 0 for p in top.parameters()))
        self.assertTrue(all(p.grad is None for p in list(m.pyramid.vit.blocks)[0].parameters()))

    def test_dinov2_large_backbone_compatibility(self):
        import inspect

        import timm
        from depthModelMax.v3.backbone import BACKBONES
        timm_id, idx, _ = BACKBONES['large']
        vit = timm.create_model(timm_id, pretrained=False, dynamic_img_size=True, num_classes=0)   # CPU, random weights
        self.assertEqual((len(vit.blocks), vit.embed_dim, vit.patch_embed.patch_size[0]), (24, 1024, 14))
        self.assertEqual(idx, (4, 11, 17, 23))
        params = inspect.signature(vit.forward_intermediates).parameters
        for p in ('indices', 'norm', 'output_fmt', 'intermediates_only', 'return_prefix_tokens'):
            self.assertIn(p, params)

    def test_uncertainty_head_is_detached_from_depth(self):
        import torch
        from depthModelMax.v3.config import LossConfig
        from depthModelMax.v3.losses import compute_losses, targets
        x, K, depth = batch()
        m = build('direct', uncertainty=True)
        out = m(x)
        self.assertIn('log_b', out)
        T = compute_losses(out, targets(depth, torch.ones_like(depth, dtype=torch.bool), LossConfig()), LossConfig())
        T['uncertainty'].backward()
        self.assertTrue(all(p.grad is None or num(p.grad.abs().max()) == 0 for p in m.depth_head.parameters()))
        self.assertTrue(any(p.grad is not None for p in m.uncertainty.parameters()))

    def test_parameter_components(self):
        from depthModelMax.v3.model import count_parameters
        c = count_parameters(build('geometry'))
        for k in ('backbone', 'pyramid', 'depth_head', 'scale', 'surface', 'refiner'):
            self.assertGreater(c.get(k, 0), 0, k)
        self.assertEqual(c['total'], c['backbone'] + c['new'])


if __name__ == '__main__':
    unittest.main()
