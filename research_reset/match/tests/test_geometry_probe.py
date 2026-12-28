import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from research_reset.match import geometry_probe as probe


class MixingPrefix:
    """Cheap CPU stand-in: every contextual token depends on every input patch."""
    mean, std = .5, .25
    blocks = (lambda x: x + x.mean(1, keepdim=True),)
    norm = staticmethod(lambda x: x)

    def prepare_tokens_with_masks(self, x):
        patches = F.avg_pool2d(x, 14).flatten(2).transpose(1, 2).repeat(1, 1, 128)
        return torch.cat((torch.zeros_like(patches[:, :1]), patches), 1)

    def __call__(self, rgb, size, taps):
        x = self.prepare_tokens_with_masks((rgb - self.mean) / self.std)
        return self.blocks[0](x)[:, 1:].transpose(1, 2).reshape(len(rgb), 384, *size), None


class GeometryProbeTest(unittest.TestCase):
    @torch.no_grad()
    def test_hidden_pixels_cannot_change_inputs(self):
        visible, hidden = next(probe.masks())
        h, w = probe.data.H, probe.data.W
        y, x = np.indices((h, w))
        withheld = np.isin(((y + .5) * probe.H // h) * probe.W + (x + .5) * probe.W // w, hidden)
        rgb = np.zeros((h, w, 3), 'f')
        depth = np.full((h, w), 2., 'f')
        K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]], 'f')
        models = [probe.Predictor(), probe.Predictor()]
        inputs = []
        for model in models:
            model.register_forward_pre_hook(lambda module, args: inputs.append(args))

        def capture():
            inputs.clear()
            with patch.object(probe.data, 'load', return_value=(rgb, depth, K)), \
                    patch.object(probe, 'masks', return_value=[(visible, hidden)]):
                batch, _, _ = probe.cache(MixingPrefix(), [{}], 'cpu', np.random.default_rng(1))
            probe.errors(models, *batch)
            self.assertEqual(len(inputs), 2)
            self.assertTrue(torch.equal(inputs[0][-1], torch.zeros_like(inputs[0][-1])))
            self.assertTrue(torch.equal(inputs[1][-1], 2 * inputs[1][-2]))
            return list(inputs), batch[-1]

        before, target = capture()
        rgb[withheld] = 1
        depth[withheld] = 0
        after, changed = capture()
        self.assertFalse(torch.equal(target, changed))
        for old, new in zip(before, after):
            for a, b in zip(old, new):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
