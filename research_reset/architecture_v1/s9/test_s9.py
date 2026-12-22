"""Regression checks for the leakage guard, label convention, and readout gauge."""

import io

import numpy as np
import torch

from . import adapt, data, experiment, external, fresh, screen


def test_locked_samples_are_excluded_before_splits():
    eligible, excluded = data.cohort()
    assert len(eligible) == 191
    assert excluded == [f'eth3d_{i:03d}' for i in (1,5,6,14,18,19,27,31,32)]
    assert not set(excluded).intersection(data.folds(eligible))
    fold = data.folds(eligible)
    for domain, scene in {(r['domain'],r['scene']) for r in eligible.values()}:
        assert len({fold[s] for s,r in eligible.items() if r['domain']==domain and r['scene']==scene}) == 1


def test_middlebury_pixels_are_not_multiplied_by_pfm_display_scale():
    raw = np.array([[3.,4.],[1.,2.]],dtype='<f4')
    datafile = io.BytesIO()
    datafile.write(b'Pf\n2 2\n-0.003922\n')
    datafile.write(raw.tobytes())
    decoded,scale = fresh.pfm(datafile.getvalue())
    np.testing.assert_array_equal(decoded,[[1.,2.],[3.,4.]])
    assert scale == -.003922


def test_zero_gauge_through_both_decoders_and_detail_transplant():
    for relational in (False,True):
        model = screen.ShapeDecoder(3,relational)
        x = torch.linspace(-1,1,experiment.N*3).reshape(1,experiment.N,3)
        assert torch.count_nonzero(model(x)) == 0
        model.head[-1].weight.detach().fill_(.1)
        assert abs(float(model(x).detach().mean())) < 1e-6
    ones = np.ones((13,17),dtype=np.float32)
    np.testing.assert_allclose(screen.detail_delta(ones,ones*2,3),0,atol=2e-7)


def test_adaptation_sampler_matches_border_grid_and_backpropagates():
    p = torch.arange(24,dtype=torch.float32).reshape(1,4,6).requires_grad_()
    coordinates = torch.tensor([[[-1.,-1.],[-.25,.4],[1.,1.]]])[None]
    expected = torch.nn.functional.grid_sample(p[:,None],coordinates,align_corners=False,padding_mode='border')
    sampled = adapt.gather(p,coordinates)
    torch.testing.assert_close(sampled,expected.flatten())
    sampled.sum().backward()
    assert p.grad is not None and torch.isfinite(p.grad).all()


def test_global_oracle_on_pure_scale_error():
    y,x = np.mgrid[0:120,0:120]
    gt = np.linspace(1,8,x.size)
    score = external.held_oracles(2*gt,gt,y.ravel()/120,x.ravel()/120)
    assert abs(score[0]) < 1e-10
    assert all(np.isfinite(score))
