import numpy as np
import torch

from .plane_charts import ARMS, CELL, ChartNet, scenes, weights_hash


def test_inverse_depth_chart_keeps_planar_rays_at_unknown_focal():
    model = ChartNet('plane')
    y, x = torch.meshgrid(torch.linspace(-.5, .5, CELL), torch.linspace(-.5, .5, CELL), indexing='ij')
    for focal in (.7, 1.5):
        rho = (.6 + .17*x/focal - .1*y/focal).flatten()
        torch.testing.assert_close(model.chart @ rho, rho)


def test_initial_experiment_parameters_match():
    shape, seeds = [], []
    for arm in ARMS:
        torch.manual_seed(11117)
        model = ChartNet(arm)
        shape.append(sum(p.numel() for p in model.parameters()))
        seeds.append(weights_hash(model))
        rgb, gt, labels, _, _ = scenes(34111, 'curved', 3)
        assert torch.isfinite(model(rgb)).all() and bool((gt > 0).all())
        np.testing.assert_equal(labels[:, 0].sum((1, 2)).numpy()[[0, 2]], [3072, 768])
    assert len(set(shape)) == len(set(seeds)) == 1
