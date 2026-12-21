"""Synthetic tests for the S7 dense metric consensus math, scoring and splits (no weights, no data)."""
import math

import numpy as np
import pytest
import torch

from research_reset.architecture_v1.s7 import dmc


def test_worked_example_uniform_and_weighted():
    mu = torch.tensor([[[math.log(2), math.log(4)]]])
    rho = torch.tensor([[[0., math.log(2.2)]]])
    var = torch.tensor([[[.01, .04]]])
    valid = torch.ones(1, 1, 2, dtype=torch.bool)
    gu, _ = dmc.consensus(mu, var, rho, valid, 'uniform')
    gw, info = dmc.consensus(mu, var, rho, valid, 'weighted')
    l = np.array([math.log(2), math.log(4)-math.log(2.2)])
    assert gu.item() == pytest.approx(l.mean(), abs=1e-6)
    assert gw.item() == pytest.approx((100*l[0]+25*l[1])/125, abs=1e-6)
    assert info['n_eff'].item() == pytest.approx(125**2/(100**2+25**2), rel=1e-6)


def test_exact_scale_recovery_and_invalid_cells_ignored():
    torch.manual_seed(0)
    rho = torch.randn(2, 6, 8)
    mu = rho+0.7
    mu[:, 0, 0] = 99.          # invalid cell with absurd value must not matter
    valid = torch.ones(2, 6, 8, dtype=torch.bool)
    valid[:, 0, 0] = False
    var = torch.rand(2, 6, 8)+.01
    for mode in ('uniform', 'weighted'):
        g, _ = dmc.consensus(mu, var, rho, valid, mode)
        assert torch.allclose(g, torch.full((2,), .7), atol=1e-5)


def test_weight_clip_bounds_single_cell_dominance():
    mu = torch.zeros(1, 1, 11)
    mu[0, 0, 0] = 5.
    var = torch.ones(1, 1, 11)
    var[0, 0, 0] = 1e-9        # one overconfident outlier cell
    valid = torch.ones(1, 1, 11, dtype=torch.bool)
    g, info = dmc.consensus(mu, var, torch.zeros_like(mu), valid, 'weighted', clip=10.)
    assert g.item() == pytest.approx(5*10/(10+10), abs=1e-6)    # capped at 10x the median weight
    assert torch.isfinite(g).all()


def test_no_valid_cell_raises():
    z = torch.zeros(1, 2, 2)
    with pytest.raises(ValueError):
        dmc.consensus(z, z+1, z, torch.zeros(1, 2, 2, dtype=torch.bool), 'uniform')


def test_cell_targets_two_hot_mass_and_mean():
    gt = torch.full((4, 4), 2.0)
    gt[0, 0] = float('inf')
    target, count = dmc.cell_targets(gt, 2, 2)
    assert count.sum().item() == 15
    assert torch.allclose(target.sum(0), count)
    c = dmc.centres()
    mean = (target*c[:, None, None]).sum(0)/count
    assert torch.allclose(mean, torch.full((2, 2), math.log(2.)), atol=1e-5)


def test_cell_targets_clamps_out_of_range():
    gt = torch.tensor([[0.01, 1000.]])
    target, count = dmc.cell_targets(gt, 1, 1)
    assert target[0].item() == pytest.approx(1.) and target[-1].item() == pytest.approx(1.)
    assert dmc.coverage(gt) == dict(n=2, below=1, above=1)


def test_moments_of_one_hot_and_uniform():
    k = dmc.BINS
    logits = torch.full((1, k, 1, 1), -1e4)
    logits[0, 10] = 0.
    mu, var = dmc.moments(logits)
    c = dmc.centres()
    d = (c[1]-c[0]).item()
    assert mu.item() == pytest.approx(c[10].item(), abs=1e-5)
    assert var.item() == pytest.approx(d**2/12, rel=1e-4)
    mu, var = dmc.moments(torch.zeros(1, k, 1, 1))
    assert mu.item() == pytest.approx(c.mean().item(), abs=1e-5)


def test_cross_entropy_minimised_by_target():
    target, count = dmc.cell_targets(torch.full((8, 8), 3.0), 2, 2)
    good = (target.clamp_min(1e-6)/count).log()[None]
    bad = torch.zeros_like(good)
    assert dmc.cross_entropy(good, target[None], count[None]) < dmc.cross_entropy(bad, target[None], count[None])


def test_cell_mean_matches_manual():
    x = torch.arange(16.).view(4, 4)
    valid = torch.ones(4, 4, dtype=torch.bool)
    valid[0, 0] = False
    m, frac, _ = dmc.cell_mean(x, valid, 2, 2)
    assert m[0, 0].item() == pytest.approx((1+4+5)/3)
    assert frac[0, 0].item() == pytest.approx(.75)


def test_composite_geometric_and_missing_family():
    from research_reset.architecture_v1.s7 import score
    fam = {'A': np.array([.1, .1]), 'B': np.array([.4, np.nan])}
    assert score.composite(fam, 'raw') == pytest.approx(.2)
    assert score.composite({'A': np.array([.5]), 'B': np.array([np.nan])}, 'edge_f1') == pytest.approx(.5)
    assert score.composite({'A': np.array([np.nan])}, 'edge_f1') is None


def test_metrics_scale_decomposition():
    from research_reset.architecture_v1.s7 import score
    gt = torch.rand(20, 20)+1
    pred = gt*1.25
    m = score.metrics(pred, gt, torch.ones(20, 20, dtype=torch.bool), torch.ones(20, 20, dtype=torch.bool), False)
    assert m['raw'] == pytest.approx(.25, abs=1e-6)
    assert m['signed_log'] == pytest.approx(math.log(1.25), abs=1e-6)
    assert m['aligned'] == pytest.approx(0, abs=1e-6)


def test_bootstrap_shares_seed_draw_within_model_group():
    from research_reset.architecture_v1.s7 import score
    order = {'dev': {'A': ['s1', 's2', 's3']}}
    base = {'raw': {'A': np.array([.1, .2, .3])}}
    other = {'raw': {'A': np.array([.05, .1, .15])}}
    tab = {'dev': {'DMC_ce.uniform': {0: base, 1: other}, 'DMC_ce.weighted': {0: base, 1: other}}}
    for arm in tab['dev']:
        for s in (0, 1):
            tab['dev'][arm][s] = {f: tab['dev'][arm][s]['raw'] for f in score.FIELDS}
    _, comp = score.summarize(tab, order, draws=200)
    ci = comp['dev']['DMC_ce.weighted vs DMC_ce.uniform']['ci']
    assert ci[0] == pytest.approx(0) and ci[1] == pytest.approx(0)   # same seed drawn for both readouts


def test_head_shapes_and_gradients():
    head = dmc.Head(dim=32, width=32)
    out = head(torch.randn(2, 32, 5, 7), torch.randn(2, 32))
    assert out.shape == (2, dmc.BINS, 5, 7)
    mu, var = dmc.moments(out)
    g, _ = dmc.consensus(mu, var, torch.zeros_like(mu), torch.ones_like(mu, dtype=torch.bool), 'weighted')
    g.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
