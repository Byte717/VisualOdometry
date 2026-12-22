import itertools

import numpy as np
import torch

from .depth_distributions import (
    NOISE, STUDIES, DepthDecoder, batch_tensors, evaluate, mixture_nll, objective, render, tree_log_probs,
)


def test_scene_mixture_marginals_agree_and_joint_likelihood_can_disagree():
    centres = torch.tensor([[[-1., 1.], [1., -1.]]], dtype=torch.float64)
    logits = torch.zeros((1, 2), dtype=torch.float64)
    first = torch.tensor([[-1.]], dtype=torch.float64)
    torch.testing.assert_close(mixture_nll(centres[..., :1], logits, first, True),
                               mixture_nll(centres[..., :1], logits, first, False))
    valid = torch.tensor([[-1., 1.]], dtype=torch.float64)
    invalid = torch.tensor([[-1., -1.]], dtype=torch.float64)
    assert mixture_nll(centres, logits, valid, True).item() < mixture_nll(centres, logits, valid, False).item()
    assert mixture_nll(centres, logits, invalid, True).item() > mixture_nll(centres, logits, invalid, False).item() + 5.


def test_shared_mode_contrast_variance_and_covariance():
    weights = np.array([.25, .75])
    for centres, direction in ((np.array([[0., 0.], [2., 2.]]), 1), (np.array([[0., 2.], [2., 0.]]), -1)):
        first, second = centres.T
        contrast = first - second
        expected_var = 4 * NOISE**2 + np.average((contrast - weights @ contrast)**2, weights=weights)
        assert np.isclose(expected_var, 4*NOISE**2 + (.0 if direction == 1 else 3.))
        covariance = np.sum(weights * (first - weights@first) * (second - weights@second))
        assert np.isclose(covariance, direction * .75)


def test_tree_agrees_with_enumerated_paths_and_keeps_mass_at_extreme_logits():
    nodes = torch.tensor(np.linspace(-40., 40., 15)[None, :, None, None], dtype=torch.float64, requires_grad=True)
    actual = tree_log_probs(nodes)
    expected = []
    for direction in itertools.product((0, 1), repeat=4):
        node = 0
        path_probability = 1.
        for branch in direction:
            path_probability = path_probability * torch.sigmoid((1 - 2*branch) * nodes[0, node, 0, 0])
            node = 2*node + 1 + branch
        expected.append(path_probability)
    torch.testing.assert_close(actual.exp().flatten(), torch.stack(expected))
    torch.testing.assert_close(actual.exp().sum(dim=1), torch.ones_like(actual[:, 0]))
    (-actual[0, 3, 0, 0]).backward()
    assert torch.isfinite(nodes.grad).all()


def test_all_decoders_have_finite_losses_and_rgb_only_scores_on_cpu():
    torch.set_num_threads(1)
    for study, (arms, _, _, families) in STUDIES.items():
        views = render(study, 89119, families[0], 2)
        rgb, labels, _, rays = batch_tensors(views)
        model = DepthDecoder(3 if study == 'E020' else 15)
        for arm in arms:
            model.zero_grad(set_to_none=True)
            loss = objective(model(rgb), labels[:, 0], rays, study, arm)
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            rows = evaluate(study, arm, model.eval(), views[:1], 11117, families[0], torch.device('cpu'))
            assert sum(r['probability'] for r in rows) == 1.
            assert all(np.isfinite(r['abs_rel']) and np.isfinite(r['normal_mae_deg']) for r in rows)
