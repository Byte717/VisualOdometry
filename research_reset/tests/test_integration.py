"""Integration with the real pretrained MoGe-2 ViT-B checkpoint (skipped if the local checkpoint is absent)."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.data import interface as DI  # noqa: E402
from research_reset.models import moge_adapter as MA  # noqa: E402
from research_reset.models.modules import ModifiedMoGe  # noqa: E402

pytestmark = pytest.mark.skipif(not (MA.CHECKPOINTS['moge2_vitb'].exists() and DI.V5_COHORT.exists()),
                                reason='pretrained checkpoint or local cohort missing')
DEV = 'cpu'


@pytest.fixture(scope='module')
def base():
    m, info = MA.load_moge2('moge2_vitb', DEV)
    return m


@pytest.fixture(scope='module')
def sample():
    return DI.resize_short_side(DI.V5Cohort().load('kitti', 0), 192)      # very non-square (192 x 636)


def image_tensor(s):
    return torch.from_numpy(s.rgb).permute(2, 0, 1)[None].float().div(255)


@pytest.mark.parametrize('variant', ['base', 'local', 'glx', 'glx_noscale', 'glx_oneway', 'field', 'lsf', 'lsf_ctrl', 'ngr'])
def test_variants_reproduce_pretrained_predictions_at_init(base, sample, variant):
    torch.manual_seed(0)
    m = ModifiedMoGe(base, variant).eval()
    with torch.no_grad():
        ref = base.forward(image_tensor(sample), num_tokens=600)
        out = m.forward(image_tensor(sample), num_tokens=600)
        if variant == 'field':
            out = m.forward_features(MA.encode(base, image_tensor(sample), 600))
    if variant == 'ngr':                                  # z' = z exactly; x, y rescaled by z'/z = 1 (floating point)
        assert torch.allclose(out['points'], ref['points'], rtol=1e-6, atol=1e-6)
    else:
        assert torch.equal(out['points'], ref['points'])
    assert torch.allclose(out.get('metric_scale', out.get('log_scale', torch.zeros(1)).exp()), ref['metric_scale'])
    if variant == 'field':
        assert torch.equal(out['log_field'], torch.zeros_like(out['log_field']))


@pytest.mark.parametrize('tokens', [600, 1200])
def test_positive_finite_depth_nonsquare_two_resolutions(base, sample, tokens):
    m = ModifiedMoGe(base, 'glx').eval()
    with torch.no_grad():
        out = m.forward_features(MA.encode(base, image_tensor(sample), tokens))
        rec = MA.recover_depth(out['points'], out['mask'], out['log_scale'])
    assert rec['depth'].shape[-2:] == sample.hw
    d = rec['depth'][rec['valid']]
    assert d.numel() > 0.5 * rec['valid'].numel() and torch.isfinite(d).all() and (d > 0).all()


def test_gradients_reach_decoder_and_module(base, sample):
    from research_reset.experiments.screen import solve_alignment
    m = ModifiedMoGe(base, 'glx').train()
    for p in m.parameters():
        p.requires_grad_(True)
    out = m.forward_features(MA.encode(base, image_tensor(sample), 600))
    loss = out['points'][..., 2].mean() + out['log_scale'].sum()
    loss.backward()
    assert m.module.out.weight.grad.abs().sum() > 0
    assert m.base.neck.input_blocks[0].weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_loss_ignores_invalid_pixels(base, sample):
    from research_reset.experiments.screen import view_loss
    m = ModifiedMoGe(base, 'base').eval()
    with torch.no_grad():
        enc = MA.encode(base, image_tensor(sample), 600)
    v = {'feat': enc['features'][0], 'cls': enc['cls'][0], 'grid': (enc['base_h'], enc['base_w']), 'hw': sample.hw,
         'depth': torch.from_numpy(sample.depth), 'valid': torch.from_numpy(sample.valid), 'K': torch.from_numpy(sample.K).float()}
    v2 = dict(v); d2 = v['depth'].clone(); d2[~v['valid']] = 123.0; v2['depth'] = d2
    with torch.no_grad():
        l1 = view_loss(m, v, DEV, torch.Generator().manual_seed(0))[0]
        l2 = view_loss(m, v2, DEV, torch.Generator().manual_seed(0))[0]
    assert torch.isfinite(l1) and float(l1) == float(l2)


def test_alignment_solver_recovers_known_scale_and_shift():
    from research_reset.experiments.screen import solve_alignment
    g = torch.Generator().manual_seed(0)
    P = torch.rand(500, 3, generator=g) + torch.tensor([0., 0., 1.])
    a, t = 2.5, 0.7
    G = a * P + torch.tensor([0., 0., t])
    ah, th = solve_alignment(P, G, G[:, 2])
    assert abs(float(ah) - a) < 1e-4 and abs(float(th) - t) < 1e-4


def test_checkpoint_roundtrip_of_modified_model(base, sample):
    torch.manual_seed(0)
    m = ModifiedMoGe(base, 'glx').eval()
    for p in m.module.parameters():
        torch.nn.init.normal_(p, std=0.02)
    buf = io.BytesIO(); torch.save(m.module.state_dict(), buf); buf.seek(0)
    m2 = ModifiedMoGe(base, 'glx').eval(); m2.module.load_state_dict(torch.load(buf, weights_only=True))
    with torch.no_grad():
        enc = MA.encode(base, image_tensor(sample), 600)
        a, b = m.forward_features(enc), m2.forward_features(enc)
    assert torch.equal(a['points'], b['points']) and torch.equal(a['log_scale'], b['log_scale'])


def test_encode_layers_matches_encode_exactly(base, sample):
    with torch.no_grad():
        a = MA.encode(base, image_tensor(sample), 600)
        b = MA.encode_layers(base, image_tensor(sample), 600, layers=[2, 8])
    assert torch.equal(a['features'], b['features']) and torch.equal(a['cls'], b['cls'])
    assert set(b['layers']) == {2, 5, 8, 11} and b['layers'][2].shape[1] == base.encoder.backbone.embed_dim


@pytest.mark.parametrize('variant', ['lsf', 'lsf_ctrl', 'ngr'])
def test_new_variants_receive_gradients(base, sample, variant):
    from research_reset.models.modules import count_params
    m = ModifiedMoGe(base, variant).train()
    out = m.forward(image_tensor(sample), num_tokens=600)
    (out['points'][..., 2].mean() + out['metric_scale'].sum()).backward()
    zero_init = [p for n, p in m.module.named_parameters() if n.endswith(('5.weight', 'gate.weight', 'logits.weight'))]
    assert zero_init and any(p.grad is not None and p.grad.abs().sum() > 0 for p in zero_init), variant
    base.zero_grad(set_to_none=True)


def test_layer_fusion_control_is_parameter_matched(base):
    from research_reset.models.modules import count_params
    a, b = ModifiedMoGe(base, 'lsf'), ModifiedMoGe(base, 'lsf_ctrl')
    assert count_params(a.module) == count_params(b.module) > 0
