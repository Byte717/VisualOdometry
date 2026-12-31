"""remote/camrope.py: every variant starts as the baseline, trains, and uses the camera only where it should."""
import pytest
import torch

from research_reset.match import candidates as c
from research_reset.match import variants_moge
from research_reset.match.remote import camrope as cr

IMAGE = torch.rand(1, 3, 72, 96)                       # 4:3, so the 30 x 40 token grid
NEW = ('rope_', 'alibi_', 'mix_', 'qk2', 'diff_lam', 'early', 'cond')


def reference():
    torch.manual_seed(0)
    model = variants_moge.Detail12Moge5Blur().eval()
    with torch.no_grad():
        out = model(IMAGE)
    return model, out[0]


@pytest.fixture(scope='module')
def base():
    return reference()


def features(model):
    """The encoder's maps: the immediate effect of a change in its blocks (the random-weight decoder damps it)."""
    return model.encoder(IMAGE, (30, 40))[0]


def variant(key, base_model):
    model = cr.BUILDERS['detail12_moge5_blur_' + key]().eval()
    result = model.load_state_dict(base_model.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert result.missing_keys and all(any(n in k for n in NEW) for k in result.missing_keys), result.missing_keys
    return model


def perturb(model, scale=0.05):
    """Make the new parameters non-trivial (as training would)."""
    torch.manual_seed(1)
    for name, p in model.named_parameters():
        if any(n in name for n in ('rope_gate', 'alibi_gate', 'diff_lam', 'cond.weight')) or getattr(p, '_fresh', False) and p.ndim == 2 and 'mix_' in name:
            with torch.no_grad():
                p.add_(scale * torch.randn_like(p))


@pytest.mark.parametrize('key', sorted(cr.SPECS))
def test_every_variant_starts_as_the_baseline(base, key):
    model, expected = base
    got = variant(key, model)
    with torch.no_grad():
        out = got(IMAGE)[0]
    assert torch.allclose(out, expected, atol=2e-4, rtol=1e-3), float((out - expected).abs().max())


@pytest.mark.parametrize('key', ['p1', 'p2', 'p3', 'p4', 'p4s', 'p5', 'a1', 'a2', 'a5', 'cc'])
def test_a_variant_with_non_trivial_parameters_differs_and_gets_a_gradient_everywhere(base, key):
    model, expected = base
    got = variant(key, model)
    if key.startswith('a2') or key == 'a5':
        for attn in got.encoder.modified():
            attn.after_pretrained()
    perturb(got)
    got.train()
    with torch.no_grad():
        reference_maps = features(model)
    out = features(got)
    assert (out - reference_maps).abs().max() > 1e-3                               # the mechanism does something
    out.square().mean().backward()
    new = {n: p for n, p in got.named_parameters() if getattr(p, '_fresh', False) and not n.startswith('encoder.early')}
    assert new
    for name, p in new.items():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert any(p.grad.abs().max() > 0 for p in new.values())


@pytest.mark.parametrize('key', ['p1', 'p5', 'a1', 'a2'])
def test_variants_that_start_at_zero_can_still_learn(base, key):
    """At the identity start the gradient of the gate, penalty, mixing matrix or differential weight is not zero."""
    model, _ = base
    got = variant(key, model)
    got.train()
    features(got).square().mean().backward()
    target = {'p1': 'rope_gate', 'p5': 'alibi_gate', 'a1': 'mix_pre', 'a2': 'diff_lam'}[key]
    grads = [p.grad for n, p in got.named_parameters() if target in n]
    assert grads and all(g is not None and g.abs().max() > 0 for g in grads)


def test_only_the_camera_variants_react_to_the_camera(base):
    model, _ = base
    h, w = IMAGE.shape[-2:]
    nominal = c._camera(IMAGE, torch.full((1, 2), .9), torch.zeros(1, 2))
    zoomed = c._camera(IMAGE, torch.full((1, 2), 1.4), torch.zeros(1, 2))
    for key, reacts in (('p1', False), ('p3', True), ('p4', True), ('p4s', True), ('cc', True), ('p5', False)):
        got = variant(key, model)
        perturb(got, 0.3)
        with torch.no_grad():
            got.encoder.force = nominal
            a = features(got)
            got.encoder.force = zoomed
            b = features(got)
        assert ((a - b).abs().max() > 1e-3) == reacts, key


def test_the_camera_comes_from_the_hint_then_the_estimate_and_never_from_the_hint_when_training_without_it(base):
    model, _ = base
    given = c._camera(IMAGE, torch.full((1, 2), 1.4), torch.zeros(1, 2))
    got = variant('p3', model)
    perturb(got, 0.3)
    with torch.no_grad():
        got.encoder.hint = None
        by_estimate = features(got)
        got.encoder.force = got.encoder.early_estimate
        forced = features(got)
        got.encoder.force = None
        got.encoder.hint = given
        by_hint = features(got)
    assert torch.allclose(by_estimate, forced, atol=1e-5)
    assert (by_hint - by_estimate).abs().max() > 1e-3
    estimated_only = variant('p3e', model)
    perturb(estimated_only, 0.3)
    estimated_only.train()                                                       # a model trained on its own camera ignores the hint in training
    with torch.no_grad():
        estimated_only.encoder.hint = given
        a = features(estimated_only)
        estimated_only.encoder.hint = None
        b = features(estimated_only)
    assert torch.allclose(a, b, atol=1e-6)


def test_rotation_keeps_norms_and_makes_logits_depend_on_differences():
    torch.manual_seed(0)
    q, k = torch.randn(2, 6, 10, 64), torch.randn(2, 6, 10, 64)
    ang = torch.randn(2, 6, 10, 32)
    shift = torch.randn(2, 6, 1, 32)
    qr, kr = cr.rotate(q, ang.cos(), ang.sin()), cr.rotate(k, ang.cos(), ang.sin())
    assert torch.allclose(qr.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    shifted = ang + shift
    q2, k2 = cr.rotate(q, shifted.cos(), shifted.sin()), cr.rotate(k, shifted.cos(), shifted.sin())
    assert torch.allclose(qr @ kr.transpose(-1, -2), q2 @ k2.transpose(-1, -2), atol=1e-4)


def test_coordinates_agree_with_patch_indices_for_the_nominal_camera_and_follow_zoom():
    h, w = 30, 40
    image = torch.rand(1, 3, 480, 640)
    nominal = c._camera(image, torch.full((1, 2), .9), torch.zeros(1, 2))
    patch = cr.patch_coordinates(image, (h, w), nominal, 'patch')
    assert torch.allclose(cr.patch_coordinates(image, (h, w), nominal, 'norm'), patch, atol=1e-4)
    assert patch[0, 0, 0] == pytest.approx(.5 - w / 2) and patch[0, -1, 1] == pytest.approx(h - .5 - h / 2)
    angle = cr.patch_coordinates(image, (h, w), nominal, 'angle')
    assert (angle.abs() <= patch.abs() + 1e-5).all() and torch.allclose(angle[0, 20 * w + 20], patch[0, 20 * w + 20], atol=0.5)
    # a photo zoomed by 1.3 about its centre (focal 1.3 x): the patch at the same pixel looks at a ray 1.3 x nearer the axis
    zoomed = c._camera(image, torch.full((1, 2), .9 * 1.3), torch.zeros(1, 2))
    assert torch.allclose(cr.patch_coordinates(image, (h, w), zoomed, 'norm'), patch / 1.3, atol=1e-4)
    sphere = cr.patch_coordinates(image, (h, w), nominal, 'sphere')
    assert (sphere[..., 1].abs() <= angle[..., 1].abs() + 1e-5).all()               # elevation of a ray off to the side is smaller than atan(y)


def test_new_parameters_train_at_the_decoders_rate_and_pretrained_ones_do_not(base):
    model, _ = base
    got = variant('p2', model)
    old, rest = got.param_groups()
    assert not any(getattr(p, '_fresh', False) for p in old)
    names = {id(p): n for n, p in got.named_parameters()}
    assert {names[id(p)] for p in rest if 'rope_' in names[id(p)]} == {'encoder.backbone.blocks.%d.attn.%s' % (i, n) for i in (8, 9, 10, 11) for n in ('rope_gate', 'rope_freq')}
    assert sum(p.numel() for p in old) == sum(p.numel() for p in model.param_groups()[0])


def test_loading_pretrained_weights_keeps_new_entries_and_copies_the_differential_queries(base):
    model, _ = base
    got = cr.BUILDERS['detail12_moge5_blur_a2']()
    pretrained = {k[len('encoder.backbone.'):]: v for k, v in model.state_dict().items() if k.startswith('encoder.backbone.')}
    got.load_encoder(pretrained)
    attn = got.encoder.backbone.blocks[8].attn
    dim = attn.qkv.in_features
    assert torch.allclose(attn.qk2.weight, attn.qkv.weight[:2 * dim], atol=0.2 * float(attn.qk2.weight.std()))
    assert float(attn.diff_lam.abs().max()) == 0.0
    assert all(torch.equal(got.encoder.backbone.state_dict()[k], v) for k, v in pretrained.items())
