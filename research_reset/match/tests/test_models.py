"""Fidelity and plumbing of every level-field model, on CPU.  Needs the campaign's scratch weights and pydeps on PYTHONPATH."""
import math
import unittest

import torch

from research_reset.match import check
from research_reset.match.bench import SCRATCH

PARAMS = {'moge_s': 35_103_656, 'depthpro_s': 67_662_906, 'depthpro_s_nofov': 46_038_714, 'depthpro_s_one': 24_414_522,
          'detail_depth': 15_837_046, 'ray_range': 16_010_125, 'tile_depth': 16_048_117}
RELEASED = SCRATCH / 'weights/moge-2-vits-normal.pt'


class Models(unittest.TestCase):
    def test_counts_step_and_predict(self):
        dino = torch.load(check.DINO, map_location='cpu', weights_only=True)
        for name, count in PARAMS.items():
            with self.subTest(name):
                torch.manual_seed(0)
                model = check.build(name)
                model.load_encoder(dino)
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                encoder, rest = model.param_groups()
                self.assertEqual(sum(p.numel() for p in encoder) + sum(p.numel() for p in rest), count)
                data = check.synthetic(2, 'cpu')
                loss, logs = model.loss(data, 0)
                loss.backward()
                self.assertTrue(math.isfinite(float(loss.detach())), logs)
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                self.assertGreater(sum(g.numel() for g in grads), 0.9 * count)
                model.eval()
                for K in (None, data['K'][:1]):
                    out = model.predict(data['image'][:1], K)
                    self.assertEqual(tuple(out['depth'].shape), (1, 480, 640))
                    self.assertEqual(tuple(out['K'].shape), (1, 3, 3))
                    self.assertTrue(bool((torch.isfinite(out['depth']) & (out['depth'] > 0)).all()))

    @unittest.skipUnless(RELEASED.exists(), 'released MoGe-2 ViT-S not downloaded')
    def test_copy_is_the_released_architecture(self):
        model = check.build('moge_s')
        model.model.load_state_dict(torch.load(RELEASED, map_location='cpu', weights_only=True)['model'], strict=True)
        model.eval()
        image = torch.rand(1, 3, 480, 640, generator=torch.Generator().manual_seed(1))
        for K in (None, torch.tensor([[[520.0, 0, 320], [0, 520, 240], [0, 0, 1]]])):
            fov = None if K is None else math.degrees(2 * math.atan(320 / 520))
            official = model.model.infer(image, num_tokens=1200, apply_mask=False, use_fp16=False, fov_x=fov)['depth']
            ours = model.predict(image, K)['depth']
            self.assertLess(float(((ours - official).abs() / official).max()), 1e-3)


if __name__ == '__main__':
    unittest.main()
