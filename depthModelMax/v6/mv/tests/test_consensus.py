import math

import numpy as np
import pytest
import torch

from depthModelMax.v6.mv import consensus as CS, geometry as G
from depthModelMax.v6.mv.tests.test_geometry import render, pose

K = (105.0, 108.0, 59.5, 44.5)
HW = (90, 120)
SCENE = dict(plane_z=[((0, 0, 1), 9.0), ((1, 0, 0), 5.0), ((-1, 0, 0), 5.0), ((0, 1, 0), 1.4), ((0, -1, 0), 2.5)],
             spheres=[((0.5, 0.2, 5.0), 1.0), ((-2.0, 0.0, 6.5), 0.8), ((1.8, 0.5, 3.2), 0.5), ((-1.2, 0.6, 3.6), 0.45), ((0.0, 0.8, 7.5), 0.9), ((2.2, -0.5, 6.0), 0.7)])

DT = torch.float64


def make_scene(eps, poses, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    views = []
    for i, (T, e) in enumerate(zip(poses, eps)):
        z = render(T, K, HW, **SCENE)
        D = z * math.exp(-e)                       # true z = e^{eps} D
        if noise:
            D = D * torch.from_numpy(np.exp(noise * rng.standard_normal(D.shape))).to(DT)
        views.append(CS.View(f'v{i}', D, K, T.numpy()))
    return views


POSES = [pose(0, (0, 0, 0)), pose(8, (0.9, 0.1, -0.5)), pose(-7, (-0.8, 0.0, -0.4)), pose(14, (1.4, -0.1, -0.9)), pose(-12, (-1.3, 0.1, -0.7))]
EPS = [0.12, -0.08, 0.05, -0.15, 0.2]


def test_pair_fit_recovers_relative_scale_and_baseline():
    views = make_scene(EPS, POSES)
    f = CS.fit_pair(views[0], views[1], step=3)
    assert f['ok'], f
    assert abs(f['a'] - (EPS[0] - EPS[1])) < 0.03
    # b = e^{-eps_w} |t|
    tn = float(G.rel_pose(torch.from_numpy(views[0].T_wc), torch.from_numpy(views[1].T_wc))[:3, 3].norm())
    assert abs(f['b_rel'] * f['zmed'] - math.exp(-EPS[1]) * tn) / (math.exp(-EPS[1]) * tn) < 0.15      # b trades off with a on near-planar content; the relative scale a is the well-determined quantity
    assert abs(f['eps_w_metric'] - EPS[1]) < 0.15


def expected_loo(v, fits):
    return np.mean([EPS[v] - EPS[w] for (i, w), f in fits.items() if i == v and f['ok']])


def test_consensus_labels_and_loo_semantics():
    views = make_scene(EPS, POSES)
    fits = CS.pair_graph(views, step=3)
    lab = CS.consensus(len(views), fits)
    assert sum(l['valid_view'] for l in lab) >= 4
    for v, l in enumerate(lab):
        if not l['valid_view']:
            continue
        m = l['n_partners']
        e = expected_loo(v, fits)
        assert abs(l['c_loo'] - e) < 0.02                                   # LOO = mean over valid partners (exact synthetic data)
        assert abs(l['c_all'] - e * m / (m + 1)) < 0.02                      # all-view label includes the view itself with a_vv = 0
        assert abs(l['c_metric'] - EPS[v]) < 0.2


def test_scale_free_labels_invariant_to_translation_scale():
    views = make_scene(EPS, POSES)
    base = CS.consensus(len(views), CS.pair_graph(views, step=3))
    for c in (1e-3, 0.3, 7.0, 1e3):
        sc = []
        for v in views:
            T = v.T_wc.copy(); T[:3, 3] *= c
            sc.append(CS.View(v.id, v.D, v.K, T))
        lab = CS.consensus(len(sc), CS.pair_graph(sc, step=3))
        for l0, l1 in zip(base, lab):
            assert abs(l0['c_all'] - l1['c_all']) < 1e-9 and abs(l0['c_loo'] - l1['c_loo']) < 1e-9 and abs(l0['q'] - l1['q']) < 1e-9
        # the metric label is NOT invariant (it must scale with |t|): eps_w_metric shifts by log(c)
        assert abs(lab[0]['c_metric'] - base[0]['c_metric'] - math.log(c)) < 1e-6


def test_factory_has_no_access_to_ground_truth():
    assert 'depth' not in CS.View.__dataclass_fields__ and 'gt' not in CS.View.__dataclass_fields__
    views = make_scene(EPS, POSES)
    a = CS.consensus(len(views), CS.pair_graph(views, step=3))
    b = CS.consensus(len(views), CS.pair_graph(views, step=3))
    assert a == b                                                         # deterministic


def test_zero_translation_pair_is_rejected():
    v = make_scene(EPS[:2], [pose(0), pose(10, (0, 0, 0))])
    f = CS.fit_pair(v[0], v[1], step=3)
    assert not f['ok'] and f['reason'] == 'zero_translation'


def test_noise_robustness_median_cost():
    views = make_scene(EPS, POSES, noise=0.01)
    fits = CS.pair_graph(views, step=3)
    lab = CS.consensus(len(views), fits)
    err = [abs(l['c_loo'] - expected_loo(v, fits)) for v, l in enumerate(lab) if l['valid_view']]
    assert len(err) >= 4 and np.median(err) < 0.05
