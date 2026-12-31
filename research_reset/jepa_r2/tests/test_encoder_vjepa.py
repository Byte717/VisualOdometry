"""V-JEPA 2.1 ViT-B encoder.  Skips where the code clone or the weights are absent (python -m research_reset.jepa_r2.encoder_vjepa)."""
import importlib
import sys

import numpy as np
import pytest
import torch
from PIL import Image
from torch.nn import functional as F

from research_reset.jepa_r2 import config
from research_reset.jepa_r2 import encoder_vjepa as V

if not (V.CODE_DIR / 'app').is_dir():
    pytest.skip('V-JEPA code not cloned', allow_module_level=True)

needs_weights = pytest.mark.skipif(not V.WEIGHTS.exists(), reason='V-JEPA weights not fetched')
needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason='no MPS')


@pytest.fixture(scope='module')
def encoder():
    return V.VJEPAEncoder().eval()


def photos():
    """The three rendered Hypersim/TartanAir frames kept in the repository, prepared like trainer images."""
    mean, std = torch.tensor(config.MEAN)[:, None, None], torch.tensor(config.STD)[:, None, None]
    out = []
    for i in range(3):
        image = Image.open(config.REPO / f'research_reset/fixtures/parity/frame_{i}.jpg').convert('RGB').resize((config.W, config.H), Image.BICUBIC)
        out.append((torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255 - mean) / std)
    return torch.stack(out)


def test_interface_with_a_tiny_random_network():
    enc = V.VJEPAEncoder(pretrained=False)
    out = enc(torch.randn(2, 3, config.H, config.W))
    assert enc.patch == 14 and enc.taps == [3, 6, 9, 12] and enc.dim == 64
    assert out['grid'] == (15, 20)                                  # DINOv2's grid at 210 x 280
    assert [tuple(t.shape) for t in out['layers']] == [(2, 300, 64)] * 4
    assert torch.equal(out['cls'], out['layers'][-1].mean(1))
    with pytest.raises(NotImplementedError):
        enc(torch.randn(1, 3, config.H, config.W), patch_mask=torch.zeros(1, 300, dtype=torch.bool))
    assert not any(p.requires_grad for p in enc.vit.patch_embed.parameters()) and not enc.vit.video_mod_embed.requires_grad
    assert str(V.CODE_DIR) not in sys.path and 'app' not in sys.modules      # the clone's generic names do not linger


@needs_weights
def test_every_encoder_key_loads(encoder):
    state = V.checkpoint_state()
    result = V._vision_transformer().vit_base(patch_size=16, img_size=(384, 384), num_frames=64, use_rope=True,
                                              img_temporal_dim_size=1, interpolate_rope=True).load_state_dict(state, strict=False)
    assert result.missing_keys == [] and result.unexpected_keys == []
    assert torch.equal(encoder.vit.patch_embed_img.proj.weight, state['patch_embed_img.proj.weight'])


@needs_weights
def test_a_still_goes_through_the_image_tokenizer(encoder):
    seen = {}
    hooks = [getattr(encoder.vit, name).register_forward_pre_hook(lambda m, args, name=name: seen.__setitem__(name, tuple(args[0].shape)))
             for name in ('patch_embed_img', 'patch_embed')]
    try:
        with torch.no_grad():
            encoder(photos()[:1])
    finally:
        for hook in hooks:
            hook.remove()
    assert seen == {'patch_embed_img': (1, 3, 1, 240, 320)}


@needs_weights
def test_same_features_as_the_official_hub_model(encoder):
    with V.official_code():
        official, _ = importlib.import_module('src.hub.backbones').vjepa2_1_vit_base_384(pretrained=False)
    official.load_state_dict(V.checkpoint_state(), strict=True)
    x = photos()[:1]
    with torch.no_grad():
        theirs = official.eval()(F.interpolate(x, size=(240, 320), mode='bilinear', align_corners=False).unsqueeze(2))
        ours = encoder(x)['layers'][-1]
    assert torch.allclose(ours, theirs, atol=1e-5)


@needs_weights
def test_features_are_deterministic_and_spatially_structured(encoder):
    x = photos()
    with torch.no_grad():
        a, b = encoder(x), encoder(x)
    for first, second in zip(a['layers'], b['layers']):
        assert torch.equal(first, second)
        assert torch.isfinite(first).all()
        h, w = a['grid']
        # the tokens share a large mean vector, so compare what is left after removing it
        g = F.normalize(first - first.mean(1, keepdim=True), dim=-1).reshape(len(x), h, w, -1)
        neighbour = (g[:, :, 1:] * g[:, :, :-1]).sum(-1).mean()
        flat = g.flatten(1, 2)
        distant = (flat * flat.roll(h * w // 2 + w // 2, 1)).sum(-1).mean()
        assert neighbour > distant + 0.2
        assert first.std(1).mean() > 0.05                            # not constant over the image
    assert not torch.allclose(a['cls'][0], a['cls'][1], atol=1e-2)


@needs_weights
@needs_mps
def test_gradients_are_finite_on_mps_and_match_cpu_features(encoder):
    x = photos()[:2]
    with torch.no_grad():
        reference = encoder(x)['layers']
    enc = V.VJEPAEncoder().to('mps').train()
    out = enc(x.to('mps'))
    for cpu, mps in zip(reference, out['layers']):
        assert (cpu - mps.detach().cpu()).abs().max() < 5e-3
    sum(t.pow(2).mean() for t in out['layers']).backward()
    for name, p in enc.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
