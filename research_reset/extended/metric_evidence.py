"""Gaussian evidence about a scalar metric gauge with a shared ambiguity term."""

import torch


def posterior(cue_means, independent_precision, presence, common_variance, prior_mean, prior_precision):
    """Return posterior mean and variance along the last (cue) axis."""
    precisions = independent_precision * presence
    total = precisions.sum(dim=-1)
    correction = 1 + common_variance * total
    precision = prior_precision + total / correction
    natural_parameter = prior_precision*prior_mean + (precisions*cue_means).sum(dim=-1) / correction
    return natural_parameter / precision, precision.reciprocal()


def verify_reference():
    random = torch.Generator().manual_seed(76217)
    means = torch.randn(48, 5, generator=random, dtype=torch.float64)
    precision = .2 + means.sigmoid()*4
    available = torch.rand((48, 5), generator=random, dtype=means.dtype) > .35
    available[0] = False
    shared = .3 * torch.rand(48, generator=random, dtype=means.dtype)
    p_mean, p_precision = -.2, .7
    actual = posterior(means, precision, available, shared, p_mean, p_precision)
    reference = []
    for obs, strength, support, common in zip(means, precision, available, shared):
        if not support.any():
            reference.append(torch.tensor([p_mean, 1/p_precision], dtype=means.dtype))
            continue
        admitted = strength[support]
        covariance = torch.diag(admitted.reciprocal()) + common
        information = torch.linalg.solve(covariance, torch.ones_like(admitted))
        total = p_precision + information.sum()
        reference.append(torch.stack(((p_precision*p_mean + (information*obs[support]).sum())/total,
                                      total.reciprocal())))
    error = (torch.stack(actual, dim=-1) - torch.stack(reference)).abs().max()
    assert error < 1e-12
    permute = torch.randperm(means.shape[-1], generator=random)
    reordered = posterior(means[:, permute], precision[:, permute], available[:, permute],
                          shared, p_mean, p_precision)
    torch.testing.assert_close(torch.stack(actual), torch.stack(reordered), rtol=0., atol=1e-12)
    grad = tuple(value[:2].clone().requires_grad_() for value in (means, precision, shared))

    def differentiable(mu, p, common, bias, strength):
        return posterior(mu, p, available[:2], common, bias, strength)

    assert torch.autograd.gradcheck(differentiable, (*grad, means.new_tensor(-.2, requires_grad=True),
                                                   means.new_tensor(.7, requires_grad=True)))
    duplicates = torch.ones(512, dtype=means.dtype)
    _, independent_var = posterior(duplicates, duplicates, duplicates, 0., 0., .001)
    _, shared_var = posterior(duplicates, duplicates, duplicates, .10, 0., .001)
    assert independent_var < .002 and (.0999 < shared_var < .102)
    return dict(seed=76217, tested_systems=48, max_absolute_error=float(error), permutations=True, gradcheck=True,
                posterior_variance_512_common=float(shared_var),
                posterior_variance_512_independent=float(independent_var))
