"""GPSD architecture maths on tiny CPU tensors with a fake base model (no MoGe, no checkpoints)."""

import unittest

import torch
import torch.nn as nn

from depthModelMax.v4 import config as C
from depthModelMax.v4 import gpsd


class FakeNeck(nn.Module):
    def __init__(self, ch=8):
        super().__init__()
        self.c = nn.ModuleList([nn.Conv2d(3, ch, 1) for _ in range(5)])

    def forward(self, x):
        return [conv(torch.nn.functional.interpolate(x, scale_factor=2 ** i)) for i, conv in enumerate(self.c)]


class FakeBase(nn.Module):
    """Same hook points as MoGe-2: scale_head(cls) and neck(...); forward returns points / mask / metric_scale."""

    def __init__(self):
        super().__init__()
        self.neck, self.scale_head, self.pts = FakeNeck(), nn.Linear(6, 1), nn.Conv2d(3, 3, 1)
        self.encoder = nn.Module()
        self.encoder.backbone = nn.Module()

    def forward(self, image, num_tokens):
        B, _, H, W = image.shape
        self.neck(image[:, :, ::8, ::8])
        cls = image.mean((1, 2, 3))[:, None].expand(B, 6)
        scale = self.scale_head(cls).squeeze(1).exp()
        p = self.pts(image).permute(0, 2, 3, 1)
        return {'points': torch.cat([p[..., :2], 2 + p[..., 2:].abs()], -1), 'mask': torch.ones(B, H, W), 'metric_scale': scale, 'normal': None}


def solver(points, mask, focal=None):
    B = points.shape[0]
    return torch.full((B,), 0.9), torch.zeros(B)


def make(spec, seed=0):
    torch.manual_seed(seed)
    return gpsd.GPSDStudent(FakeBase(), spec, solver=solver)


class ZeroInit(unittest.TestCase):
    def test_exact_identity_with_all_modules(self):
        st = make(C.ModelSpec(global_calib=True, local='gated', hidden=16))
        x = torch.rand(2, 3, 32, 32)
        o = st(x, 16)
        self.assertTrue(torch.equal(o['log_depth'], o['log_depth_base']))
        self.assertEqual(float(o['delta_global'].abs().max()), 0.0)
        self.assertEqual(float(o['delta_local'].abs().max()), 0.0)

    def test_identity_for_always_on(self):
        st = make(C.ModelSpec(global_calib=True, local='always', hidden=16))
        o = st(torch.rand(1, 3, 32, 32), 16)
        self.assertTrue(torch.equal(o['log_depth'], o['log_depth_base']))
        self.assertTrue(torch.equal(o['gate'], torch.ones_like(o['gate'])))

    def test_no_modules_is_the_base(self):
        st = make(C.ModelSpec())
        self.assertIsNone(st.heads)
        o = st(torch.rand(1, 3, 32, 32), 16)
        self.assertTrue(torch.equal(o['log_depth'], o['log_depth_base']))

    def test_base_depth_equals_manual_moge_formula(self):
        st = make(C.ModelSpec())
        x = torch.rand(2, 3, 32, 32)
        with torch.no_grad():
            raw = st.base(x, 16)
            o = st(x, 16)
        want = (raw['points'][..., 2] + 0.0) * raw['metric_scale'][:, None, None]
        self.assertTrue(torch.allclose(o['log_depth_base'].exp(), want.clamp_min(1e-3), rtol=1e-5))

    def test_identity_survives_known_camera_input(self):
        st = make(C.ModelSpec(global_calib=True, local='gated', hidden=16))
        x = torch.rand(2, 3, 32, 32)
        cam, fovs = gpsd.cam_features_batch([(30.0, 30.0, 16.0, 16.0)] * 2, 32, 32, torch.device('cpu'))
        self.assertEqual(len(fovs), 2)
        o = st(x, 16, fov_x=fovs, cam=cam)
        self.assertTrue(torch.equal(o['log_depth'], o['log_depth_base']))

    def test_unknown_camera_never_fabricates_focal(self):
        cam, fovs = gpsd.cam_features_batch([(30.0, 30.0, 16.0, 16.0), None], 32, 32, torch.device('cpu'))
        self.assertIsNone(fovs)
        self.assertEqual(float(cam.abs().sum()), 0.0)


class Bounds(unittest.TestCase):
    def test_global_correction_is_bounded(self):
        st = make(C.ModelSpec(global_calib=True, max_global_log=0.3, hidden=16))
        with torch.no_grad():
            st.heads.global_calib.out.weight.fill_(50.0)
            st.heads.global_calib.out.bias.fill_(50.0)
        o = st(torch.rand(2, 3, 32, 32), 16)
        self.assertLessEqual(float(o['delta_global'].abs().max()), 0.3 + 1e-6)
        self.assertGreater(float(o['delta_global'].abs().max()), 0.29)

    def test_local_residual_is_bounded_and_gate_in_unit_interval(self):
        st = make(C.ModelSpec(local='gated', max_local_log=0.2, hidden=16))
        with torch.no_grad():
            st.heads.local.delta.weight.fill_(30.0)
            st.heads.local.gate.bias.fill_(7.0)
        o = st(torch.rand(1, 3, 32, 32), 16)
        self.assertLessEqual(float(o['delta_local'].abs().max()), 0.2 + 1e-6)
        self.assertTrue(bool(((o['gate'] > 0) & (o['gate'] <= 1)).all()))

    def test_equation(self):
        st = make(C.ModelSpec(global_calib=True, local='gated', hidden=16))
        with torch.no_grad():
            for p in st.heads.parameters():
                p.add_(0.05 * torch.randn_like(p))
        o = st(torch.rand(2, 3, 32, 32), 16)
        want = o['log_depth_base'] + o['delta_global'][:, None, None] + (o['gate'] * o['delta_local'])[:, 0]
        self.assertTrue(torch.allclose(o['log_depth'], want, atol=1e-6))

    def test_positive_depth(self):
        st = make(C.ModelSpec(global_calib=True, local='always', hidden=16))
        with torch.no_grad():
            for p in st.heads.parameters():
                p.add_(torch.randn_like(p))
        o = st(torch.rand(2, 3, 32, 32), 16)
        self.assertTrue(bool((o['log_depth'].exp() > 0).all()))


class Trainability(unittest.TestCase):
    def test_groups_and_freezing(self):
        st = make(C.ModelSpec(global_calib=True, local='gated', hidden=16))
        rep = st.configure_trainable(C.TrainSpec(steps=10, val_every=5, train_groups=('calib',)))
        trainable = {n for n, p in st.named_parameters() if p.requires_grad}
        self.assertTrue(trainable and all(n.startswith('heads.global_calib') for n in trainable))
        self.assertEqual(rep['trainable_parameters'], sum(p.numel() for n, p in st.named_parameters() if n.startswith('heads.global_calib')))
        self.assertEqual([g['name'] for g in rep['param_groups']], ['calib'])

    def test_heads_group_is_base_without_encoder(self):
        st = make(C.ModelSpec(global_calib=True, hidden=16))
        rep = st.configure_trainable(C.TrainSpec(steps=10, val_every=5, train_groups=('heads', 'calib'), lr_heads=1e-5, lr_new=1e-3))
        lrs = {g['name']: g['lr'] for g in rep['param_groups']}
        self.assertEqual(lrs, {'heads': 1e-5, 'calib': 1e-3})
        self.assertTrue(all(n.startswith(('base.neck', 'base.scale_head', 'base.pts', 'heads.')) for n, p in st.named_parameters() if p.requires_grad))

    def test_gradients_flow_to_new_heads_only_when_selected(self):
        st = make(C.ModelSpec(global_calib=True, local='gated', hidden=16))
        st.configure_trainable(C.TrainSpec(steps=10, val_every=5, train_groups=('calib', 'local')))
        o = st(torch.rand(2, 3, 32, 32), 16)
        loss = (o['log_depth'] - 1.0).abs().mean()
        loss.backward()
        g = {n: p.grad for n, p in st.named_parameters()}
        self.assertIsNotNone(g['heads.global_calib.out.weight'])
        self.assertGreater(float(g['heads.global_calib.out.weight'].abs().sum()), 0)
        self.assertGreater(float(g['heads.local.delta.weight'].abs().sum()), 0)     # zero-init output still receives gradient
        self.assertIsNone(g['base.pts.weight'])

    def test_heads_see_detached_features(self):
        st = make(C.ModelSpec(global_calib=True, hidden=16))
        for p in st.parameters():
            p.requires_grad_(True)
        with torch.no_grad():
            st.heads.global_calib.out.weight.fill_(0.1)
        o = st(torch.rand(1, 3, 32, 32), 16)
        o['delta_global'].sum().backward()
        self.assertIsNone(st.base.scale_head.weight.grad)         # calibration reads pooled features but never trains the base


class DepthFromOutput(unittest.TestCase):
    def test_unmasked_evaluation_rejects_nonpositive_depth_before_log_clamp(self):
        st = make(C.ModelSpec())
        st.solver = lambda p, m, focal=None: (torch.ones(p.shape[0]), torch.full((p.shape[0],), -100.0))
        result = st(torch.rand(1, 3, 32, 32), 16)
        self.assertTrue(bool(torch.isfinite(result['log_depth']).all()))
        self.assertFalse(bool(result['raw_depth_valid'].any()))

    def test_known_fov_uses_given_focal_and_shift(self):
        seen = {}

        def sv(points, mask, focal=None):
            seen['focal'] = focal
            return focal, torch.full((points.shape[0],), 0.5)

        out = {'points': torch.ones(2, 4, 8, 3) * 2, 'mask': torch.ones(2, 4, 8), 'metric_scale': torch.tensor([1.0, 2.0])}
        r = gpsd.depth_from_output(out, fov_x=60.0, solver=sv)
        self.assertTrue(torch.allclose(r['depth'][0], torch.full((4, 8), 2.5)))
        self.assertTrue(torch.allclose(r['depth'][1], torch.full((4, 8), 5.0)))
        want = gpsd.focal_from_fov(60.0, 2.0, out['points'])
        self.assertTrue(torch.allclose(seen['focal'], want.expand(2)))

    def test_mask_and_nonpositive_z_invalid(self):
        out = {'points': torch.ones(1, 2, 2, 3), 'mask': torch.tensor([[[1.0, 0.0], [1.0, 1.0]]]), 'metric_scale': torch.tensor([1.0])}
        out['points'][0, 1, 1, 2] = -5.0
        r = gpsd.depth_from_output(out, None, lambda p, m, focal=None: (torch.ones(1), torch.zeros(1)))
        self.assertEqual(r['valid'][0].tolist(), [[True, False], [True, False]])

    def test_shift_is_not_differentiated(self):
        pts = torch.ones(1, 2, 2, 3, requires_grad=True)
        out = {'points': pts, 'mask': torch.ones(1, 2, 2), 'metric_scale': torch.tensor([1.0], requires_grad=True)}
        r = gpsd.depth_from_output(out, None, lambda p, m, focal=None: (torch.ones(1), p[..., 2].mean((1, 2)) * 0))
        r['depth'].sum().backward()
        self.assertIsNotNone(pts.grad)
        self.assertIsNotNone(out['metric_scale'].grad)


class Estimator(unittest.TestCase):
    def test_evaluation_scores_raw_positive_depth_and_reports_model_mask(self):
        class MaskedBase(FakeBase):
            def forward(self, image, num_tokens):
                result = super().forward(image, num_tokens)
                result['mask'][:, 0, 0] = 0
                return result
        st = gpsd.GPSDStudent(MaskedBase(), C.ModelSpec(), solver=solver)
        est = gpsd.GPSDEstimator(st, torch.device('cpu'), num_tokens=16)
        image = torch.zeros(3, 32, 32)
        _, regular_valid, _, _ = est.predict(image)
        depth, eval_valid, _, meta = est.predict_for_evaluation(image)
        self.assertFalse(bool(regular_valid[0, 0]))
        self.assertFalse(bool(meta['model_valid_mask'][0, 0]))
        self.assertTrue(bool(eval_valid[0, 0]))
        self.assertGreater(float(depth[0, 0]), 0.0)

    def test_predict_unknown_and_known_camera_without_a_teacher(self):
        import numpy as np
        st = make(C.ModelSpec(global_calib=True, local='gated', hidden=16))
        est = gpsd.GPSDEstimator(st, torch.device('cpu'), num_tokens=16)
        img = np.random.default_rng(0).integers(0, 255, (32, 48, 3), dtype=np.uint8)
        depth, valid, conf, meta = est.predict(img)
        self.assertEqual(tuple(depth.shape), (32, 48))
        self.assertTrue(bool(torch.isfinite(depth).all()))
        self.assertIsNone(conf)
        self.assertIn('estimated', meta['camera'])
        self.assertEqual(meta['delta_global'], 0.0)                         # zero-init: the prediction IS the base prediction
        self.assertTrue(torch.allclose(depth[valid], meta['raw']['depth'][valid], rtol=1e-6))
        d2, v2, _, m2 = est.predict(img, (40.0, 40.0, 24.0, 16.0))
        self.assertIn('known', m2['camera'])
        self.assertFalse(hasattr(est, 'teacher'))

    def test_exported_modules_import_each_other_without_the_package(self):
        import importlib
        self.assertTrue(hasattr(importlib.import_module('depthModelMax.v4.gpsd'), 'GPSDEstimator'))


if __name__ == '__main__':
    unittest.main()
