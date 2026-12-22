"""Independent exact-reference checks for the differentiable regional solver."""

import argparse
import math
from pathlib import Path

import torch

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file
from .relative_depth_graph import MIN_CONFIDENCE, ROUNDS, edge_weights, reconcile


HERE = Path(__file__).resolve().parent
SEED = 89231


def check_solver():
    random = torch.Generator().manual_seed(SEED)
    n, batches = 16, 64
    a = torch.randn(batches, n, generator=random, dtype=torch.float64)
    c = MIN_CONFIDENCE + a.sigmoid()
    raw = torch.randn(batches, n, n, generator=random, dtype=torch.float64)
    w = edge_weights(raw, symmetric=True)
    another = torch.randn(batches, n, n, generator=random, dtype=torch.float64)
    d = (another - another.transpose(-1, -2)) / 2
    z = reconcile(a, c, w, d)
    matrix = torch.diag_embed(c + w.sum(-1)) - w
    rhs = c*a + (w*d).sum(-1)
    exact = torch.linalg.solve(matrix, rhs.unsqueeze(-1)).squeeze(-1)
    error = (z - exact).abs().amax(-1)
    bound = (w.sum(-1) / (c + w.sum(-1))).amax(-1).pow(ROUNDS) * (a - exact).abs().amax(-1)
    assert (error <= bound + 1e-12).all()
    residual = ((matrix @ z.unsqueeze(-1)).squeeze(-1) - rhs).abs().max()
    assert residual < 1e-4
    exact_weighted_gauge_error = ((c * (exact-a)).sum(-1)).abs().max()
    assert exact_weighted_gauge_error < 1e-12
    permute = torch.randperm(n, generator=random)
    reordered = reconcile(a[:, permute], c[:, permute], w[:, permute][:, :, permute],
                          d[:, permute][:, :, permute])
    torch.testing.assert_close(reordered, z[:, permute], atol=1e-12, rtol=0.)
    shifted = reconcile(a + math.log(3), c, w, d)
    torch.testing.assert_close(shifted.exp(), 3*z.exp(), atol=1e-11, rtol=0.)

    def differentiable(anchors, strength, weight_logits, pair_logits):
        delta = (pair_logits - pair_logits.transpose(-1, -2)) / 2
        return reconcile(anchors, MIN_CONFIDENCE + strength.sigmoid(),
                         edge_weights(weight_logits, symmetric=True), delta)

    inputs = (a[:1, :4], a[1:2, :4], raw[:1, :4, :4], another[:1, :4, :4])
    assert torch.autograd.gradcheck(differentiable, tuple(x.clone().requires_grad_() for x in inputs))
    return dict(seed=SEED, graphs=batches, nodes=n, rounds=ROUNDS,
                max_log_depth_error=float(error.max()), max_checked_bound=float(bound.max()),
                max_linear_residual=float(residual), max_exact_weighted_gauge_error=float(exact_weighted_gauge_error),
                permutation_equivariant=True, global_scale_equivariant=True, gradcheck=True)


def check_contradictions():
    a = torch.tensor([[0., 1., 2.]], dtype=torch.float64)
    c = torch.tensor([[.25, 1., .5]], dtype=torch.float64)
    w = .30 * (1 - torch.eye(3, dtype=a.dtype))[None]
    true_d = a.unsqueeze(-1) - a.unsqueeze(-2)
    cycle = torch.tensor([[[0., 1., -1.], [-1., 0., 1.], [1., -1., 0.]]], dtype=a.dtype)
    torch.testing.assert_close(reconcile(a, c, w, true_d + cycle), a, atol=1e-12, rtol=0.)
    single_edge = cycle.clone()
    single_edge[:, 2, :] = 0
    single_edge[:, :, 2] = 0
    bias = (reconcile(a, c, w, true_d + single_edge) - a).squeeze()
    assert bias[0] > .2 and bias[1] < -.1
    return dict(cycle_sum_log_depth=3., undetectable_by_depth=cycle.norm(dim=(-2, -1)).item(),
                single_bad_edge_log_depth_bias=bias.tolist())


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    args = parser.parse_args(argv[1:])
    torch.set_num_threads(1)
    out = HERE / 'experiments' / 'E029' / 'done.json'
    if out.exists():
        raise FileExistsError('The regional geometry receipt already exists')
    save(out, dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                   solver=check_solver(), contradictions=check_contradictions(), model_outputs=0))
    print('Regional graph solve, derivatives, gauge and contradiction checks passed', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
