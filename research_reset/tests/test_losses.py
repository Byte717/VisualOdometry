import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.models.losses import make_zoomed, paired_step, sample_zoom, window_grid, zoom_consistency_loss  # noqa: E402


def smooth_depth(b=2, h=48, w=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing='ij')
    base = 2.0 + 3.0 * yy + 1.5 * xx
    return torch.stack([base * (1 + 0.3 * i) for i in range(b)]) + 0.01 * torch.rand(b, h, w, generator=g)


def test_window_grid_identity_at_k1_and_covers_window():
    k = torch.tensor([1.0, 2.0]); off = torch.tensor([[0.5, 0.5], [0.0, 1.0]])
    g = window_grid(k, off, 8, 10)
    full = window_grid(torch.tensor([1.0]), torch.tensor([[0.3, 0.7]]), 8, 10)[0]
    assert torch.all(full[..., 0].diff(dim=1) > 0)
    assert abs(float(full[0, 0, 0]) - (-0.9)) < 1e-5 and abs(float(full[-1, -1, 1]) - 0.875) < 1e-5   # k = 1: identity
    # k = 2 with offset (0, 1): left half horizontally, bottom half vertically
    assert float(g[1, ..., 0].max()) < 0 and float(g[1, ..., 1].min()) > 0


def test_consistent_model_has_zero_loss_and_inconsistent_model_positive():
    d = smooth_depth()
    v = torch.ones_like(d, dtype=torch.bool)
    k, off = sample_zoom(2, generator=torch.Generator().manual_seed(1))
    # a perfectly zoom-consistent "model": its zoomed prediction is the crop of its full prediction
    dz = make_zoomed(d[:, None], k, off)[:, 0]
    out = zoom_consistency_loss(d, v, dz, v, k, off)
    assert float(out['loss']) < 1e-8
    # a model that predicts 20 % nearer after zooming (the measured MoGe-2 failure direction)
    out2 = zoom_consistency_loss(d, v, 0.8 * dz, v, k, off)
    assert abs(float(out2['gap'][0]) - float(torch.log(torch.tensor(0.8)))) < 1e-4
    assert float(out2['loss']) > 0.04


def test_asym_mode_blocks_gradient_into_the_original_view():
    d = smooth_depth().requires_grad_(True)
    dz = (make_zoomed(d.detach()[:, None], torch.tensor([1.5, 1.5]), torch.tensor([[.5, .5], [.5, .5]]))[:, 0] * 0.9).requires_grad_(True)
    v = torch.ones_like(dz, dtype=torch.bool)
    out = zoom_consistency_loss(d, v, dz, v, torch.tensor([1.5, 1.5]), torch.tensor([[.5, .5], [.5, .5]]), mode='asym')
    out['loss'].backward()
    assert d.grad is None and dz.grad.abs().sum() > 0
    d.grad = None; dz.grad = None
    out = zoom_consistency_loss(d, v, dz, v, torch.tensor([1.5, 1.5]), torch.tensor([[.5, .5], [.5, .5]]), mode='sym', w_dense=0.5)
    out['loss'].backward()
    assert d.grad.abs().sum() > 0 and dz.grad.abs().sum() > 0


def test_invalid_pixels_are_ignored_and_paired_step_runs():
    d = smooth_depth()
    v = torch.ones_like(d, dtype=torch.bool)
    k, off = torch.tensor([1.5, 1.5]), torch.tensor([[.5, .5], [.5, .5]])
    dz = make_zoomed(d[:, None], k, off)[:, 0]
    vz = v.clone(); vz[:, :10] = False
    dz_bad = dz.clone(); dz_bad[:, :10] = 1e3                   # garbage only where marked invalid
    assert float(zoom_consistency_loss(d, v, dz_bad, vz, k, off)['loss']) < 1e-6
    img = torch.rand(2, 3, 48, 64)
    out = paired_step(lambda x: (x.mean(1) + 1.0, torch.ones_like(x[:, 0], dtype=torch.bool)), img,
                      generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(out['loss'])
