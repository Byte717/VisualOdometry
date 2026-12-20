"""No datasets. Integration tests use only locally staged official weights."""
import pytest
import torch
from torch import nn

from .branches import tiled
from .decoders import SplitFusion, OrderedDecoder, transport, distribution_loss
from .model import Architecture, ma
from research_reset.training.trainer import build_model
from research_reset.training.run_experiment import build_cfg, choose_tier
from .config import experiment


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


def test_stage_cost_uses_measured_arm_times_and_carries_ce():
    exp = experiment('decoder')
    seconds = {k: 2. for k in exp['arms'] if k != 'equal'}
    seconds['ordered'] = 3.
    plan = choose_tier(exp, {'throughput': {'step_s': seconds}}, 10, .2, 'auto')
    assert [r['steps'] for r in plan['runs'] if r['arm'] == 'equal'] == [900, 900]
    assert [r['steps'] for r in plan['runs'] if r['arm'] == 'B1'] == [600, 600]
    for arm in ('no_ce', 'ordered'):
        cfg = build_cfg(exp, arm, 1, 600, {}, '', 1, 16, True, 'fp32')
        assert cfg['loss'].get('distribution_weight', 0) == (0 if arm == 'no_ce' else .05)
    assert experiment('fusion', 'attention')['arms']['matched']['research']['variant_kwargs']['mode'] == 'attention'


def test_endpoint_comparison_intersects_masks_and_records_failures():
    from .compare import matched
    from .scenes import render
    from research_reset.data.interface import DepthSample
    s = render(94, 32, 48)
    gt = s['depth'][0]
    sample = DepthSample(rgb=s['image'][0].numpy(), depth=gt.numpy(), valid=gt.isfinite().numpy(), K=None)
    other = 2*gt
    other[0] = torch.inf
    a, b = matched([sample], {'base': [gt], 'other': [other]})
    assert a['common_valid'] == b['common_valid'] == gt.numel()-48
    assert a['native_valid'] > b['native_valid'] and b['abs_rel'] == pytest.approx(1.)
    assert b['aligned_abs_rel'] == pytest.approx(0.)
    assert matched([sample], {'invalid': [gt*0]})[0]['failed']


@pytest.mark.skipif(not ma.CHECKPOINTS['moge2_vitb'].is_file(), reason='local ViT-B required')
def test_trainer_stage_updates_geometry_scale_and_distribution(tmp_path):
    from research_reset.training.trainer import Trainer
    from research_reset.training.moge_format import write_instance, write_index
    from research_reset.data.interface import DepthSample, K_from_vector
    from .scenes import render
    import numpy as np
    s = render(98, 96, 128)
    k = s['intrinsics'][0]
    sample = DepthSample(rgb=(s['image'][0].permute(1, 2, 0).numpy()*255).astype(np.uint8),
                         depth=s['depth'][0].numpy(), valid=s['depth_mask_fin'][0].numpy(),
                         K=K_from_vector([128*float(k[0, 0]), 96*float(k[1, 1]), 63.5, 47.5]),
                         dataset='boxes', depth_type='planar', scene='98', sample_id='98',
                         split='train', exposure='synthetic', gt_source='synthetic')
    write_instance(tmp_path, 'fixture', sample)
    write_index(tmp_path, ['fixture'])
    data = dict(aspect_ratio_range=[1., 1.3], area_range=[6000, 8000], clamp_max_depth=1000.,
                center_augmentation=.5, fov_range_absolute=[1, 179], fov_range_relative=[.7, 1.],
                image_augmentation=[], datasets=[dict(name='boxes', path=str(tmp_path),
                                                       label_type='A', weight=1., depth_unit=1)])
    stage = experiment('screen')
    stage['training'].update(global_batch=1, num_tokens_range=[48, 48])
    cfg = build_cfg(stage, 'ordered', 0, 160, data, str(ma.CHECKPOINTS['moge2_vitb']), 1, 1, True, 'fp32')
    tr = Trainer(cfg, tmp_path/'work')
    try:
        adapter = tr.model.adapter
        before = adapter.logits.weight.detach().clone()
        for _ in range(2):
            metrics = tr.train_step()
            assert metrics['loss/distribution'] > 0 and np.isfinite(metrics['train/grad_norm'])
        assert adapter.geometry.weight.any() and adapter.scale.weight.any()
        assert not torch.equal(before, adapter.logits.weight)
        assert tr.ema.n_averaged == 2
    finally:
        tr.close()


@pytest.mark.skipif(not ma.CHECKPOINTS['moge2_vitb'].is_file(), reason='local ViT-B required')
def test_frozen_tile_control_has_matching_capacity_and_live_cache_parity():
    cfg = {'research': {'init_checkpoint': str(ma.CHECKPOINTS['moge2_vitb']),
                        'variant': 'architecture_v1', 'variant_kwargs': dict(mode='gate', source='vitb')}}
    torch.manual_seed(19)
    model, _ = build_model(cfg, 'cpu')
    cfg['research']['variant_kwargs']['source'] = 'interpolate'
    torch.manual_seed(19)
    control, _ = build_model(cfg, 'cpu')
    for k, p in model.adapter.state_dict().items():
        assert torch.equal(p, control.adapter.state_dict()[k])
    del control
    model.train()
    assert not model.dense_encoder.training
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 383424
    image = torch.rand(1, 3, 112, 154)
    cache = model.cache(image, 48)
    assert cache['dense'].shape[1] == 1024
    with torch.no_grad():
        model.adapter.geometry.weight.normal_(std=.01)
        model.adapter.scale.weight.normal_(std=.01)
        model.adapter.detail.weight.normal_(std=.01)
        live = model(image, 48)
        cached = model.forward_features(cache)
        for k in live:
            torch.testing.assert_close(live[k], cached[k], rtol=0, atol=0)


@pytest.mark.skipif(not ma.CHECKPOINTS['moge2_vitb'].is_file(), reason='local ViT-B required')
def test_real_checkpoint_inference_cache_and_checkpointed_backward():
    path = str(ma.CHECKPOINTS['moge2_vitb'])
    base, _ = build_model({'research': {'init_checkpoint': path}}, 'cpu')
    image = torch.rand(1, 3, 67, 91)
    with torch.no_grad():
        ref = base.eval()(image, 48)
        ref_d = base.infer(image[0], 48, use_fp16=False, apply_mask=False)['depth']
    for opts in (dict(mode='gate', source='interpolate'), dict(mode='ordered')):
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
