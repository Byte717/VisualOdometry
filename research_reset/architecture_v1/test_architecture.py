"""No datasets. Integration tests use only locally staged official weights."""
import pytest
import torch
from torch import nn

from .branches import tiled
from .decoders import SplitFusion, OrderedDecoder, transport, distribution_loss
from .model import Architecture, ma
from research_reset.training.trainer import build_model


def test_tile_registration_on_odd_grid():
    # One token samples the centre of its patch, independent of halo and crop position.
    rgb = torch.arange(28*7*28*11.).reshape(1, 1, 28*7, 28*11)
    def sample(x, h, w):
        assert x.shape[-2:] == (14*h, 14*w)
        return x[..., 7::14, 7::14]
    assert torch.equal(tiled(sample, rgb, 7, 11), sample(rgb, 14, 22))


@pytest.mark.parametrize('mode', ['concat', 'gate', 'attention', 'ordered'])
def test_zero_start_and_delayed_gradient(mode):
    torch.manual_seed(7)
    adapter = OrderedDecoder(32, 16) if mode == 'ordered' else SplitFusion(32, 24, 16, mode)
    x, c, y = torch.randn(2, 32, 5, 7), torch.randn(2, 32), torch.randn(2, 24, 10, 14)
    opt = torch.optim.AdamW(adapter.parameters(), lr=.001)
    for step in range(2):
        a, b, detail, out = adapter(x, c, y)
        assert detail.shape == (2, 256, 10, 14)
        if step == 0:
            assert torch.equal(x, a) and torch.equal(c, b) and not detail.any()
        else:
            assert not torch.equal(c, b) and detail.any()
            if mode != 'ordered':
                torch.testing.assert_close(nn.functional.avg_pool2d(detail, 2),
                                           torch.zeros_like(detail[..., ::2, ::2]), atol=1e-6, rtol=0)
        loss = sum((t*torch.randn_like(t)).mean() for t in (a, b, detail))
        opt.zero_grad()
        loss.backward()
        if step:
            for name, p in adapter.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
        opt.step()


def test_transport_respects_metric_jumps_and_no_wrap():
    x = torch.zeros(1, 1, 3, 5)
    x[..., -1] = 1.
    p = torch.cat((1-x, x), dim=1)
    y = transport(x, p, 3.)
    torch.testing.assert_close(x, y)
    uniform = transport(x, torch.ones_like(p)/2, 3.)
    assert (uniform[..., -2] > 0).all() and (uniform[..., 0] == 0).all()


def test_sparse_soft_ce_ignores_nonmetric_and_invalid():
    logits = torch.randn(2, 3, 1, 1, requires_grad=True)
    depths = torch.tensor([[[1., torch.inf], [0., float('nan')]], [[8., 8.], [8., 8.]]])
    batch = {'depth': depths, 'is_metric': [True, False], 'depth_mask_fin': torch.ones_like(depths)}
    output = {'bin_logits': logits, 'bin_centres': torch.tensor([-.5, .5, 1.5])}
    loss = distribution_loss(output, batch)
    torch.testing.assert_close(loss, -logits.log_softmax(1)[0, :2].mean()/2)
    loss.backward()
    assert torch.isfinite(logits.grad).all() and not logits.grad[1].any()


@pytest.mark.skipif(not ma.CHECKPOINTS['moge2_vitb'].is_file(), reason='local ViT-B required')
def test_real_checkpoint_inference_cache_and_checkpointed_backward():
    path = str(ma.CHECKPOINTS['moge2_vitb'])
    base, _ = build_model({'research': {'init_checkpoint': path}}, 'cpu')
    image = torch.rand(1, 3, 67, 91)
    with torch.no_grad():
        ref = base.eval()(image, 48)
        ref_d = base.infer(image[0], 48, use_fp16=False, apply_mask=False)['depth']
    for opts in (dict(mode='gate', source='repeat'), dict(mode='ordered')):
        model = Architecture(base, **opts)
        enc = model.cache(image, 48)
        with torch.no_grad():
            out = model.forward_features(enc)
            for key, v in ref.items():
                assert torch.equal(out[key], v), key
            assert torch.equal(model.infer(image[0], 48, use_fp16=False, apply_mask=False)['depth'], ref_d)
    # Exercise the actual trainer factory, selective thaw and non-reentrant checkpoint wrappers.
    cfg = {'research': {'init_checkpoint': path, 'variant': 'architecture_v1',
                        'variant_kwargs': {'mode': 'ordered', 'tune_blocks': 1},
                        'gradient_checkpointing': True}}
    model, _ = build_model(cfg, 'cpu')
    with pytest.raises(ValueError, match='Caching'):
        model.cache(image, 48)
    out = model.train()(image, 48)
    (out['points'].square().mean()+out['metric_scale'].log().mean()).backward()
    blocks = model.encoder.backbone.blocks
    assert all(p.grad is None for p in blocks[-2].parameters())
    assert blocks[-1].attn.qkv.weight.grad.norm() > 0
    assert model.adapter.geometry.weight.grad.norm() > 0
