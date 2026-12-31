"""The variants must differ from detail_depth only where they say they do.  CPU, one photo; needs the DINOv2-S weights."""
import math
import unittest

import torch

from research_reset.match import candidates as c
from research_reset.match import variants as v
from research_reset.match.check import DINO, build


def batch():
    torch.manual_seed(1)
    depth = (2 + 2 * torch.linspace(0, 1, 640)).expand(2, 480, 640).clone()
    K = torch.tensor([[600., 0, 319.5], [0, 600, 239.5], [0, 0, 1]]).repeat(2, 1, 1)
    return {'image': torch.rand(2, 3, 480, 640), 'depth': depth, 'valid': depth > 0, 'K': K, 'sharp': torch.tensor([True, False])}


@unittest.skipUnless(DINO.exists(), 'DINOv2-S weights not in the scratch folder')
class Variants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = torch.load(DINO, map_location='cpu', weights_only=True)
        torch.manual_seed(0)
        cls.base = c.DetailDepth()
        cls.base.load_encoder(cls.weights)
        cls.base.eval()
        cls.x = batch()['image'][:1]
        cls.K = batch()['K'][:1]
        with torch.no_grad():
            cls.ref = cls.base.predict(cls.x, cls.K)['depth']

    def twin(self, name):
        """The variant carrying the reference's weights wherever the two share a module."""
        model = build(name)
        model.load_encoder(self.weights)
        source = self.base.state_dict()
        if hasattr(model.encoder, 'backbone'):
            source = {k.replace('encoder.', 'encoder.backbone.', 1) if k.startswith('encoder.') else k: x for k, x in source.items()}
        own = model.state_dict()
        model.load_state_dict({**own, **{k: x for k, x in source.items() if k in own and own[k].shape == x.shape}})
        return model.eval()

    def test_loop_starts_as_the_reference_and_its_gate_learns_at_the_new_rate(self):
        model = self.twin('detail_loop')
        self.assertTrue(torch.allclose(model.predict(self.x, self.K)['depth'], self.ref, rtol=1e-5))
        old, new = model.param_groups()
        self.assertTrue(any(p is model.encoder.gate for p in new))
        self.assertFalse(any(p is model.encoder.gate for p in old))
        model.train()
        model.loss(batch(), 0)[0].backward()
        self.assertGreater(abs(float(model.encoder.gate.grad)), 0)
        with torch.no_grad():
            model.encoder.gate.fill_(.5)
        self.assertFalse(torch.allclose(model.eval().predict(self.x, self.K)['depth'], self.ref, rtol=1e-3))

    def test_twelve_blocks_are_the_pretrained_ones(self):
        model = self.twin('detail12')
        self.assertEqual(len(model.encoder.backbone.blocks), 12)
        key = 'blocks.11.mlp.fc1.weight'
        self.assertTrue(torch.equal(model.encoder.backbone.state_dict()[key], self.weights[key]))
        extra = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in self.base.parameters())
        self.assertAlmostEqual(extra / 1e6, 7.1, delta=0.2)

    def test_metric_variant_ignores_the_camera(self):
        model = self.twin('detail_metric')
        other = self.K.clone()
        other[:, 0, 0] *= 1.5
        self.assertTrue(torch.equal(model.predict(self.x, self.K)['depth'], model.predict(self.x, other)['depth']))

    def test_ray_variant_starts_as_the_reference_then_sees_the_camera(self):
        model = self.twin('detail_ray')
        self.assertTrue(torch.allclose(model.predict(self.x, self.K)['depth'], self.ref, rtol=1e-5))
        other = self.K.clone()
        other[:, 0, 0] *= 1.5
        other[:, 1, 1] *= 1.5
        with torch.no_grad():
            model.ray_fine.weight.normal_(0, .5)
        ratio = model.predict(self.x, other)['depth'] / model.predict(self.x, self.K)['depth']
        self.assertGreater(float((ratio - 1.5).abs().max()), 1e-3)          # more than the canonical rescaling
        model.train()
        total, _ = model.loss(batch(), 0)
        self.assertTrue(math.isfinite(float(total)))
        self.assertIsNone(model._known)

    def test_focal_branch_is_small_and_is_not_moved_by_depth_errors(self):
        model = self.twin('detail_focal')
        extra = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in self.base.parameters())
        self.assertLess(extra, 8e6)
        model.train()
        far = batch()
        far['depth'] = far['depth'] * 3                                     # a large depth error, the same camera label
        grads = []
        for data in (batch(), far):
            model.zero_grad(set_to_none=True)
            torch.manual_seed(2)
            model.loss(data, 0)[0].backward()
            grads.append(model.focal_head[-1].weight.grad.clone())
        self.assertTrue(torch.allclose(grads[0], grads[1]))
        self.assertGreater(float(grads[0].abs().sum()), 0)

    def test_cores_start_as_the_reference_and_differ_from_each_other_only_in_sharing(self):
        count = lambda m: sum(p.numel() for p in m.parameters())
        once, shared, untied = (self.twin(n) for n in ('detail_once', 'detail_shared', 'detail_untied'))
        for model in (once, shared, untied):
            self.assertTrue(torch.allclose(model.predict(self.x, self.K)['depth'], self.ref, rtol=1e-5))
        step = count(shared.steps[0])
        self.assertEqual(count(once), count(shared))
        self.assertEqual(count(untied) - count(shared), 3 * step)
        self.assertLess(step, 2.0e6)
        with torch.no_grad():
            for p in (shared.steps[0].norm.weight, shared.steps[0].dq.weight):
                p.normal_(0, .5)
        four = shared.predict(self.x, self.K)['depth']
        shared.rollout = 2
        self.assertFalse(torch.allclose(shared.predict(self.x, self.K)['depth'], four, rtol=1e-4))
        shared.rollout = None
        shared.train()
        total, _ = shared.loss(batch(), 0)
        total.backward()
        self.assertTrue(all(p.grad is not None for p in shared.steps.parameters()))

    def test_local_loss_forgives_only_a_scale_per_tile(self):
        torch.manual_seed(2)
        target = torch.rand(1, 480, 640) + 1
        valid = torch.ones_like(target, dtype=torch.bool)
        for size, shift in ((None, (0, 0)), (120, (37, 53)), (40, (7, 11))):
            self.assertLess(float(v.tiled_shape(torch.full_like(target, 0.7), valid, size, shift)), 1e-6)
        halves = torch.zeros_like(target)
        halves[:, :, 320:] = 0.5                                   # two scales side by side
        self.assertGreater(float(v.tiled_shape(halves, valid, None)), 0.1)
        self.assertLess(float(v.tiled_shape(halves, valid, 40)), 1e-6)

    def test_local_loss_ignores_invalid_pixels_and_keeps_the_reference_terms(self):
        error = torch.zeros(1, 480, 640, requires_grad=True)
        valid = torch.zeros(1, 480, 640, dtype=torch.bool)
        value = v.tiled_shape(error * float('nan'), valid, 40)
        self.assertEqual(float(value), 0.0)
        model = self.twin('detail_local')
        x = batch()
        with torch.no_grad():
            want, parts = self.base.loss(x, 3)
            got, logs = model.loss(x, 3)
        self.assertAlmostEqual(float(got - want), logs['shape'], places=5)
        self.assertGreater(logs['shape'], 0)
        self.assertAlmostEqual(logs['metric'], parts['metric'], places=5)


if __name__ == '__main__':
    unittest.main()
