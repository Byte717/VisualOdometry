import tempfile
import unittest
from pathlib import Path

import torch

from research_reset.match import candidates, jepa_pretrain as jepa


class PretrainTest(unittest.TestCase):
    @torch.no_grad()
    def test_hidden_pixels_cannot_change_context(self):
        encoder = candidates._Prefix().cpu().eval()
        visible, hidden = jepa.mask_indices(2, 123, 4, 'cpu')
        pixels = torch.zeros(2, jepa.H * jepa.W, dtype=torch.bool)
        pixels.scatter_(1, hidden, True)
        pixels = pixels.view(2, 1, jepa.H, jepa.W).repeat_interleave(14, 2).repeat_interleave(14, 3)
        rgb = torch.rand(2, 3, 14 * jepa.H, 14 * jepa.W)
        changed = torch.where(pixels, 1 - rgb, rgb)
        before = jepa.encode(encoder, rgb, visible)[8]
        after = jepa.encode(encoder, changed, visible)[8]
        self.assertEqual(before.shape, (2, visible.size(1), 384))
        torch.testing.assert_close(after, before, atol=0, rtol=0)
        self.assertFalse(torch.equal(before, jepa.encode(encoder, 1 - rgb, visible)[8]))

    def test_export_strict_prefix_and_untouched_tail(self):
        online = candidates._Prefix().cpu()
        original = dict(online.state_dict())
        original['cls_token'] = original['cls_token'] + 1
        tail = {f'blocks.{i}.{k}': v for i in range(8, 12) for k, v in online.blocks[0].state_dict().items()}
        original.update(tail)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'encoder.pt'
            jepa.export_encoder(path, online, original)
            saved = torch.load(path, map_location='cpu', weights_only=True)
        self.assertEqual(saved.keys(), original.keys())
        for k, v in tail.items():
            torch.testing.assert_close(saved.pop(k), v, atol=0, rtol=0)
        restored = candidates._Prefix().cpu()
        restored.load_state_dict(saved, strict=True)
        restored_state = restored.state_dict()
        for k, v in online.state_dict().items():
            torch.testing.assert_close(restored_state[k], v, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
