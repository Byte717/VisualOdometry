"""Regression for accumulated parameter gradients at frozen MPS DINO taps."""

import pytest
import torch

from .train import MPSDinoLayerNorm


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='MPS regression')
def test_mps_layer_norm_frozen_taps_match_cpu_gradients():
    generator = torch.Generator().manual_seed(11117)
    tokens = [(torch.randn((1, 1201, 1024), generator=generator),
               torch.randn((1, 1201, 1024), generator=generator) / 1201) for _ in range(4)]
    reference = torch.nn.LayerNorm(1024, eps=1e-6)
    adapted = MPSDinoLayerNorm(1024, eps=1e-6, device='mps')
    adapted.load_state_dict(reference.state_dict())

    for module, device in ((reference, 'cpu'), (adapted, 'mps')):
        objective = sum((module(x.to(device).requires_grad_(i == 3)) * g.to(device)).sum()
                        for i, (x, g) in enumerate(tokens))
        objective.backward()
    for gradient, expected in ((adapted.weight.grad, reference.weight.grad),
                               (adapted.bias.grad, reference.bias.grad)):
        torch.testing.assert_close(gradient.cpu(), expected, rtol=1e-4, atol=2e-6)
