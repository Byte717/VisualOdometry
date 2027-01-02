"""remote/coupled.py: every arm starts as the baseline, the iterations read what they should, and every new parameter learns."""
import pytest
import torch

from research_reset.match import variants_moge
from research_reset.match.remote import coupled

IMAGE = torch.rand(2, 3, 72, 96)
KNOWN = torch.tensor([[70.0, 0, 47.5], [0, 70, 35.5], [0, 0, 1]]).repeat(2, 1, 1)


@pytest.fixture(scope='module')
def base():
    torch.manual_seed(0)
    model = variants_moge.Detail12Moge5Blur().eval()
    with torch.no_grad():
        out = model(IMAGE)
    return model, out


def variant(key, base_model):
    model = coupled.BUILDERS['detail12_moge5_blur_' + key]().eval()
    result = model.load_state_dict(base_model.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert all(k.startswith('steps.') for k in result.missing_keys), result.missing_keys
    return model


def open_up(model, scale=0.05):
    """The last layers start at zero; give them values so that the updates do something."""
    torch.manual_seed(5)
    with torch.no_grad():
        for step in model.steps:
            if model.spec.g:
                step.geometry[-1].weight.normal_(0, scale)
            if model.spec.sc:
                for head in (step.scale, step.camera):
                    head[-1][-1].weight.normal_(0, scale)
                    head[-1][-1].bias.normal_(0, scale)


@pytest.mark.parametrize('key', sorted(coupled.SPECS))
def test_every_arm_starts_as_the_baseline(base, key):
    model, (field, estimate, _) = base
    got = variant(key, model)
    with torch.no_grad():
        f, e, _ = got(IMAGE)
    assert torch.allclose(f, field, atol=2e-4, rtol=1e-3) and torch.allclose(e, estimate, atol=2e-3, rtol=1e-3)
    assert len(got._outs) == got.spec.k + 1


def test_the_geometry_scale_and_camera_of_every_iteration_change(base):
    model, (field, estimate, _) = base
    got = variant('cp3', model)
    open_up(got)
    with torch.no_grad():
        f, e, _ = got(IMAGE)
        outs = list(got._outs)
    assert not torch.allclose(f, field, atol=1e-3) and not torch.allclose(e, estimate, atol=1e-3)
    assert not torch.allclose(outs[1][0], outs[2][0], atol=1e-4) and not torch.allclose(outs[2][1], outs[3][1], atol=1e-5)
    assert torch.allclose(outs[0][0], field, atol=2e-4, rtol=1e-3)                    # iteration 0 is the baseline's read-out


def test_rollout_any_number_for_tied_and_no_more_than_k_for_untied(base):
    model, _ = base
    tied = variant('cp3', model)
    open_up(tied)
    for k in (1, 2, 5, 8):
        tied.rollout = k
        with torch.no_grad():
            f, _, _ = tied(IMAGE)
        assert torch.isfinite(f).all() and len(tied._outs) == k + 1
    untied = variant('cp3u', model)
    untied.rollout = 4
    with pytest.raises(AssertionError):
        with torch.no_grad():
            untied(IMAGE)


def test_a_given_camera_enters_the_geometry_and_scale_only_when_links_are_not_cut(base):
    model, _ = base
    linked, cut = variant('cp3', model), variant('cp3x', model)
    for m in (linked, cut):
        open_up(m)
    for m, expect_change in ((linked, True), (cut, False)):
        with torch.no_grad():
            m._given, m._given_mask = KNOWN, torch.ones(2, dtype=torch.bool)
            known = m(IMAGE)[0]
            m._given_mask = None
            unknown = m(IMAGE)[0]
            m._given = None
        assert (not torch.allclose(known, unknown, atol=1e-5)) == expect_change


def test_teacher_forcing_in_training_uses_the_true_camera_for_some_photos(base):
    model, _ = base
    got = variant('cp3', model).train()
    open_up(got)
    seen = set()
    for i in range(8):
        torch.manual_seed(i)
        got._given, got._given_mask = KNOWN, torch.rand(2) < 0.5
        seen.add(tuple(got._given_mask.tolist()))
    assert len(seen) > 1
    got._given = got._given_mask = None


def batch():
    torch.manual_seed(3)
    h, w = 120, 160
    depth = (2 + 2 * torch.linspace(0, 1, w)).expand(2, h, w).clone()
    K = torch.tensor([[130.0, 0, 79.5], [0, 130, 59.5], [0, 0, 1]]).repeat(2, 1, 1)
    return {'image': torch.rand(2, 3, h, w), 'depth': depth, 'valid': depth > 0, 'K': K, 'sharp': torch.tensor([True, False])}


def test_a_fresh_arm_has_the_baselines_loss(base):
    model, _ = base
    data = batch()
    torch.manual_seed(7)
    expected, _ = model.train().loss(data, 0)
    got = variant('cp3', model).train()
    torch.manual_seed(7)
    total, logs = got.loss(data, 0)
    assert abs(float(total) - float(expected)) < 5e-4 * max(1., abs(float(expected))), (float(total), float(expected))
    assert logs['passes'] == 3


@pytest.mark.parametrize('key', ['cp1', 'cp3', 'cp3u', 'cp3s', 'cp3x', 'cpg', 'cpsc'])
def test_every_new_parameter_learns(base, key):
    model, _ = base
    got = variant(key, model).train()
    open_up(got, 0.1)
    total, _ = got.loss(batch(), 0)
    assert torch.isfinite(total)
    total.backward()
    for name, p in got.named_parameters():
        if name.startswith('steps.'):
            assert p.grad is not None and float(p.grad.abs().sum()) > 0, name


def test_variable_counts_draw_1_to_k(base):
    model, _ = base
    got = variant('cp3v', model).train()
    open_up(got)
    seen, data = set(), batch()
    for step in range(12):
        _, logs = got.loss(data, step)
        seen.add(int(logs['passes']))
    assert seen <= {1, 2, 3} and len(seen) > 1


def test_parameter_counts_and_groups(base):
    model, _ = base
    n0 = sum(p.numel() for p in model.parameters())
    tied, untied, cut = variant('cp3', model), variant('cp3u', model), variant('cp3x', model)
    n_step = sum(p.numel() for p in tied.steps[0].parameters())
    assert sum(p.numel() for p in tied.parameters()) - n0 == n_step
    assert sum(p.numel() for p in untied.parameters()) - n0 == 3 * n_step
    assert sum(p.numel() for p in cut.parameters()) - n0 < n_step                    # no summary pooling in the cut arm
    old, rest = tied.param_groups()
    assert len(old) + len(rest) == sum(1 for _ in tied.parameters())
    assert all(id(p) in {id(q) for q in rest} for p in tied.steps.parameters())      # the new modules learn at the new-part rate


def test_rays():
    K = torch.tensor([[[100.0, 0, 49.5], [0, 100, 39.5], [0, 0, 1]]])
    r = coupled.grid_rays(K, 4, 5, 80, 100)
    assert r.shape == (1, 2, 4, 5)
    assert float(r[0, 0, :, 0].mean()) < 0 < float(r[0, 0, :, -1].mean()) and float(r[0, 1, 0, :].mean()) < 0 < float(r[0, 1, -1, :].mean())
    cam = coupled.raw_camera(K, 80, 100)
    assert torch.allclose(coupled.estimate_camera(torch.zeros(1, 3, 80, 100), cam)[0], K[0], atol=1e-3)
