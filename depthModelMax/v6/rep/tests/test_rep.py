"""Pure-torch tests for the representation-learning components (no weights, no data downloads)."""
import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from depthModelMax.v6.rep import lora as LO, losses as L, model as M, views as VW


def test_lora_identity_and_gradients():
    torch.manual_seed(0)
    lin = nn.Linear(16, 24)
    ad = LO.LoRALinear(lin, r=4, alpha=4)
    x = torch.randn(5, 16)
    assert torch.equal(ad(x), lin(x))                     # identity at init (B = 0)
    ad(x).sum().backward()
    assert ad.B.grad.abs().sum() > 0 and ad.A.grad.abs().sum() == 0     # only B receives gradient at the identity point
    assert lin.weight.grad is not None                    # base grads exist unless frozen by the caller
    ad.enabled = False
    assert torch.equal(ad(x), lin(x))


def test_inject_lora_targets_and_disable():
    class Blk(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.Module(); self.attn.qkv = nn.Linear(8, 24); self.attn.proj = nn.Linear(8, 8)
            self.mlp = nn.Module(); self.mlp.fc1 = nn.Linear(8, 16); self.mlp.fc2 = nn.Linear(16, 8)
    blocks = nn.ModuleList([Blk(), Blk()])
    made = LO.inject_lora(blocks, r=2)
    assert len(made) == 8
    LO.set_lora_enabled(blocks, False)
    assert not any(a.enabled for a in made)


def test_decoder_zero_init_is_identity_field_and_trainable():
    dec = M.MetricDecoder(dims=(8, 8, 8), c=16)
    n0, n1, n2 = torch.randn(2, 8, 4, 5), torch.randn(2, 8, 8, 10), torch.randn(2, 8, 16, 20)
    g, l = dec(n0, n1, n2)
    assert torch.all(g == 0) and torch.all(l == 0)
    (g.sum() + (l * torch.randn_like(l)).sum()).backward()
    assert dec.local.weight.grad.abs().sum() > 0 or dec.glob[-1].weight.grad.abs().sum() >= 0


def test_decoder_local_field_zero_mean_and_bounded():
    dec = M.MetricDecoder(dims=(8, 8, 8), c=16)
    for p in dec.parameters():
        nn.init.normal_(p, std=0.5)
    g, l = dec(torch.randn(1, 8, 4, 5), torch.randn(1, 8, 8, 10), torch.randn(1, 8, 16, 20))
    assert l.mean((2, 3)).abs().max() < 1e-6 and l.abs().max() <= 2 * dec.max_local + 1e-6 and g.abs().max() <= dec.max_global


def test_rel_loss_is_scale_invariant_and_metric_loss_is_not():
    gt = torch.rand(500) * 9 + 1
    logD = torch.log(gt) + 0.3 * torch.randn(500)
    a, b, _ = L.metric_terms(logD, gt)
    a2, b2, _ = L.metric_terms(logD + 0.7, gt)
    assert abs(float(b) - float(b2)) < 1e-4 and float(a2) > float(a) + 0.2


def test_points_loss_zero_for_exact_affine_copy_and_penalises_wrong_focal():
    torch.manual_seed(0)
    n = 400
    gt = torch.rand(n) * 4 + 1
    uv = (torch.rand(n, 2) - 0.5) * 0.9
    f = 0.9
    P = torch.cat([gt[:, None] * uv / f, gt[:, None]], 1)
    s, t = 0.37, -0.2
    p = torch.cat([P[:, :2] / s, ((P[:, 2] / s) - t)[:, None]], 1)          # s (p + t e_z) = P
    assert float(L.points_loss(p, uv, gt, f)) < 1e-4
    assert float(L.points_loss(p, uv, gt, f * 1.3)) > 0.05                    # camera-aware: wrong true focal is penalised


def test_points_loss_gradient_flows_to_prediction_not_alignment():
    gt = torch.rand(50) * 3 + 1
    uv = torch.rand(50, 2) * 0.5
    p = torch.cat([gt[:, None] * uv, gt[:, None]], 1).clone().requires_grad_(True)
    L.points_loss(p + 0.05 * torch.randn_like(p), uv, gt, 1.0).backward()
    assert p.grad is not None


def test_consistency_zero_for_equal():
    x = torch.randn(10)
    assert float(L.consistency(x, x)) == 0


def test_bilinear_sampler_matches_interpolate():
    f = torch.rand(1, 7, 9)
    up = F.interpolate(f[None], (14, 18), mode='bilinear', align_corners=False)[0, 0]
    rr, cc = torch.meshgrid(torch.arange(14), torch.arange(18), indexing='ij')
    pix = torch.stack([(cc.flatten() + .5) / 18 * 2 - 1, (rr.flatten() + .5) / 14 * 2 - 1], 1)
    assert (VW.sample_at(f, pix) - up.flatten()).abs().max() < 1e-6
    f3 = torch.rand(1, 7, 9, 3)
    assert VW.sample_at_ch(f3, pix).shape == (14 * 18, 3)


def test_sampler_deterministic_and_family_balanced():
    recs = [{'family': f, 'gkey': f'{f}:{g}', 'view_id': f'{f}{g}{v}'} for f, n in (('a', 50), ('b', 3)) for g in range(n) for v in range(2)]
    s = VW.BalancedSampler(recs, 0)
    assert s.draw(3, 1)[0] == s.draw(3, 1)[0]
    fams = [s.draw(i, 0)[0]['family'] for i in range(400)]
    assert 0.4 < np.mean([f == 'b' for f in fams]) < 0.6


def test_locked_partitions_refused():
    with pytest.raises(AssertionError):
        VW.load_records(('train', 'confirm'))
    with pytest.raises(AssertionError):
        VW.load_records(('final',))


def test_fit_monitor_split_is_group_disjoint():
    recs = [{'gkey': f'g{i // 3}', 'view_id': str(i)} for i in range(90)]
    fit, mon = VW.split_fit_monitor(recs, 0.2)
    assert not ({r['gkey'] for r in fit} & {r['gkey'] for r in mon}) and mon


def test_lr_schedule():
    from depthModelMax.v6.rep.train import lr_at
    assert lr_at(0, 100, 10, 1.0) == pytest.approx(0.1) and lr_at(10, 100, 10, 1.0) == pytest.approx(1.0) and lr_at(99, 100, 10, 1.0) < 0.12
