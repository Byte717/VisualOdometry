"""The approximate solver against MoGe's exact one, on CPU, on problems shaped like the training losses'."""
import unittest

import torch

from research_reset.match import fast_align
from research_reset.training import compat

compat.install()
from moge.utils import alignment as exact  # noqa: E402


def objective(pred, target, weight, scale, shift, trunc=1.0):
    residual = (scale[..., None, None] * pred + shift[..., None, :] - target).abs()
    return (weight[..., None] * residual).clamp_max(trunc).sum((-2, -1))


def problem(batch, n, noise, outliers, seed, rotate=False):
    g = torch.Generator().manual_seed(seed)
    target = torch.rand(batch, n, 3, generator=g) * torch.tensor([2.0, 1.5, 3.0]) + torch.tensor([-1.0, -0.75, 1.0])
    pred = (target - torch.tensor([0.0, 0.0, 0.4])) / 1.7 + noise * torch.randn(batch, n, 3, generator=g)
    bad = torch.rand(batch, n, generator=g) < outliers
    pred = torch.where(bad[..., None], pred * 3, pred)
    if rotate:                                     # an untrained network: unrelated to the truth
        pred = torch.randn(batch, n, 3, generator=g)
    return pred, target, 1 / target[..., 2]


class Close(unittest.TestCase):
    def check(self, solve_fast, solve_exact, kwargs, limit):
        pred, target, weight = problem(**kwargs)
        fs, ft = solve_fast(pred, target, weight, trunc=1.0)
        es, et = solve_exact(pred, target, weight, trunc=1.0)
        ratio = (objective(pred, target, weight, fs, ft) / objective(pred, target, weight, es, et.reshape(ft.shape))).max()
        scale_error = ((fs - es).abs() / es.abs().clamp_min(1e-3)).max()
        print(f'    {solve_exact.__name__} {kwargs}: objective ratio {ratio:.3f}, largest scale difference {100 * scale_error:.1f} %')
        self.assertLess(float(ratio), limit)

    def test_global_and_local(self):
        for seed, (noise, outliers) in enumerate([(0.01, 0.0), (0.05, 0.05), (0.15, 0.2)]):
            self.check(fast_align.align_points_scale_z_shift, exact.align_points_scale_z_shift,
                       dict(batch=2, n=1024, noise=noise, outliers=outliers, seed=seed), 1.10)
            self.check(fast_align.align_points_scale_xyz_shift, exact.align_points_scale_xyz_shift,
                       dict(batch=8, n=144, noise=noise, outliers=outliers, seed=seed), 1.10)


SOLVERS = (fast_align.align_points_scale_z_shift, fast_align.align_points_scale_xyz_shift)


class SizeFree(unittest.TestCase):
    """The losses must not care how large the predicted map is: the first MoGe copy shrank its own to 1e-23 and collapsed
    (2026-12-28), because the fit was detached and each step then pushed the size a little."""

    def test_no_push_on_the_size_of_the_map(self):
        for solve in SOLVERS:
            for rotate in (False, True):
                pred, target, weight = problem(batch=2, n=1024, noise=0.05, outliers=0.05, seed=1, rotate=rotate)
                pred.requires_grad_()
                scale, shift = solve(pred, target, weight, trunc=1.0)
                loss = (weight[..., None] * (scale[..., None, None] * pred + shift[..., None, :] - target).abs()).mean()
                grad, = torch.autograd.grad(loss, pred)
                along = (grad * pred.detach()).sum((-2, -1))           # d loss / d ln(size of the map)
                total = (grad * pred.detach()).abs().sum((-2, -1))
                self.assertLess(float((along.abs() / total).max()), 1e-4, (solve.__name__, rotate))

    def test_same_fit_for_a_tiny_or_huge_map(self):
        for solve in SOLVERS:
            pred, target, weight = problem(batch=2, n=1024, noise=0.05, outliers=0.05, seed=2)
            scale, shift = solve(pred, target, weight, trunc=1.0)
            fit = objective(pred, target, weight, scale, shift)
            for size in (1e-23, 1e20):
                s, t = solve(pred * size, target, weight, trunc=1.0)
                # the best scale is loosely pinned on noisy data (rounding moves it 2 %): compare how good the fit is
                self.assertLess(float((objective(pred * size, target, weight, s, t) / fit - 1).abs().max()), 0.01, (solve.__name__, size))
                self.assertLess(float((s * size / scale - 1).abs().max()), 0.05, (solve.__name__, size))


if __name__ == '__main__':
    unittest.main()
