"""Small tensor contract checks for the Lambda preflight environment."""
import unittest

import torch
from torch import nn

from depthModelMax.v5.decomposition import LoRALinear, centered_correction, supervised_terms, teacher_loss


class DecompositionTests(unittest.TestCase):
    def test_centered_residual_does_not_move_protected_pixels(self):
        proposal = torch.arange(24, dtype=torch.float32).reshape(1, 4, 6)
        gate = torch.linspace(0., 1., 24).reshape_as(proposal)
        gate[..., 0] = 0
        correction = centered_correction(proposal, gate)
        self.assertTrue(torch.allclose(correction.mean((-2, -1)), torch.zeros(1), atol=1e-6))
        self.assertTrue(torch.equal(correction[gate == 0], torch.zeros_like(correction[gate == 0])))
        self.assertTrue(torch.equal(centered_correction(proposal, torch.zeros_like(gate)), torch.zeros_like(proposal)))

    def test_observed_support_supervision_and_detached_targets(self):
        base = torch.zeros(1, 16, 8, requires_grad=True)
        scalar = torch.zeros(1, requires_grad=True)
        local = torch.zeros_like(base)
        local[:, :4] = 2
        local[:, 4:8] = 3
        local[:, 8:] = -2.5
        local.requires_grad_()
        log_gt = torch.zeros_like(base)
        log_gt[:, :4] = 1
        log_gt[:, 4:8] = 2
        mask = torch.zeros_like(base, dtype=torch.bool)
        mask[:, :8] = True
        out = {'log_depth_base': base, 'log_depth': base + scalar[:, None, None] + local,
               'delta_global': scalar, 'local_centered': local}
        losses = supervised_terms(out, log_gt.exp(), mask)
        grads = torch.autograd.grad(losses['global'] + losses['local'], [base, scalar, local], allow_unused=True)
        self.assertIsNone(grads[0])
        self.assertIsNotNone(grads[1])
        self.assertIsNotNone(grads[2])
        self.assertAlmostEqual(losses['global'].item(), 1.5, places=5)
        self.assertAlmostEqual(losses['local'].item(), 0., places=5)

    def test_scale_and_shape_evidence_can_disagree(self):
        required = torch.linspace(-.6, .6, 256).reshape(1, 16, 16)
        gt = required.exp()
        mask = torch.ones_like(gt, dtype=torch.bool)
        pred = torch.zeros_like(gt, requires_grad=True)
        scale = torch.zeros(1, requires_grad=True)
        out = {'log_depth': pred, 'log_depth_base': torch.zeros_like(gt), 'delta_global': scale}
        teacher = (required + 1.).exp()
        loss = teacher_loss(out, gt, mask, teacher, 'separate')
        shared = teacher_loss(out, gt, mask, teacher, 'shared')
        self.assertGreater(loss.item(), .05)
        self.assertAlmostEqual(shared.item(), 0.)
        self.assertTrue(torch.equal(torch.autograd.grad(loss, scale)[0], torch.zeros_like(scale)))

    def test_low_rank_merge_matches_the_adapted_linear_layer(self):
        layer = LoRALinear(nn.Linear(12, 24), rank=4)
        with torch.no_grad():
            layer.up.weight.normal_(std=.1)
        x = torch.randn(2, 7, 12)
        before = layer(x)
        after = layer.merge()(x)
        self.assertTrue(torch.allclose(before, after, atol=1e-6, rtol=1e-5))


def main(argc: int, *argv: str) -> int:
    return 0 if unittest.main(argv=list(argv[:argc]), exit=False).result.wasSuccessful() else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
