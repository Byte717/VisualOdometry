"""remote/loops.py: every option starts as the baseline, tied and untied passes differ only by their weights, and every new parameter learns."""
import pytest
import torch

from research_reset.match import candidates as c
from research_reset.match import variants_moge
from research_reset.match.remote import loops

IMAGE = torch.rand(1, 3, 72, 96)                        # 4:3, so the 30 x 40 token grid


@pytest.fixture(scope='module')
def base():
    torch.manual_seed(0)
    model = variants_moge.Detail12Moge5Blur().eval()
    with torch.no_grad():
        out = model(IMAGE)
    return model, out[0]


def variant(key, base_model):
    model = loops.BUILDERS['detail12_moge5_blur_' + key]().eval()
    result = model.load_state_dict(base_model.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert all(any(n in k for n in ('gate', 'emb', 'blend', 'copies')) for k in result.missing_keys), result.missing_keys
    model.sync_copies()
    return model


def open_gates(model, value=0.2):
    with torch.no_grad():
        model.encoder.gate.fill_(value)
        if model.encoder.emb is not None:
            model.encoder.emb.add_(0.02 * torch.randn_like(model.encoder.emb))
        if model.encoder.blend is not None:
            model.encoder.blend.fill_(0.1)


@pytest.mark.parametrize('key', sorted(loops.SPECS))
def test_every_option_starts_as_the_baseline(base, key):
    model, expected = base
    got = variant(key, model)
    with torch.no_grad():
        out = got(IMAGE)[0]
    assert torch.allclose(out, expected, atol=2e-4, rtol=1e-3), float((out - expected).abs().max())


@pytest.mark.parametrize('key', ['lt2', 'lt4', 'lm2'])
def test_one_pass_is_the_baseline_even_with_open_gates(base, key):
    model, expected = base
    got = variant(key, model)
    open_gates(got)
    got.encoder.rollout = 1
    with torch.no_grad():
        out = got(IMAGE)[0]
    assert torch.allclose(out, expected, atol=2e-4, rtol=1e-3)            # also checks that _decode is DetailDepth's own


@pytest.mark.parametrize('tied,untied,k', [('lt2', 'lu2', 2), ('lt4', 'lu4', 4), ('lm2', 'lmu2', 2)])
def test_tied_and_untied_passes_are_the_same_function_until_the_weights_move_apart(base, tied, untied, k):
    model, expected = base
    a, b = variant(tied, model), variant(untied, model)
    open_gates(a)
    b.load_state_dict({**b.state_dict(), **{n: v for n, v in a.state_dict().items() if n.split('.')[1] in ('gate', 'emb')}})
    b.sync_copies()
    with torch.no_grad():
        oa, ob = a(IMAGE)[0], b(IMAGE)[0]
        assert not torch.allclose(oa, expected, atol=1e-3)                  # open gates do change the output
    assert torch.allclose(oa, ob, atol=2e-4, rtol=1e-3), float((oa - ob).abs().max())
    with torch.no_grad():
        for p in b.encoder.copies[0].parameters():
            p.add_(0.05 * torch.randn_like(p))                              # a copy's weights move: now they differ
        assert not torch.allclose(a(IMAGE)[0], b(IMAGE)[0], atol=1e-4)


def test_parameter_counts(base):
    model, _ = base
    n0 = sum(p.numel() for p in model.parameters())
    tied, untied = variant('lt4', model), variant('lu4', model)
    n_tied = sum(p.numel() for p in tied.parameters())
    n_untied = sum(p.numel() for p in untied.parameters())
    group = sum(p.numel() for b in list(model.encoder.backbone.blocks)[8:12] for p in b.parameters())
    assert n_tied - n0 == 3 + 3 * 384                                       # 3 gates and 3 iteration embeddings (pass 1 has none)
    assert n_untied - n_tied == 3 * group                                   # three more copies of the four blocks


def test_untied_copies_keep_the_encoder_learning_rate(base):
    model, _ = base
    got = variant('lu2', model)
    old, rest = got.param_groups()
    ids = {id(p) for p in old}
    assert all(id(p) in ids for p in got.encoder.copies.parameters())
    assert id(got.encoder.gate) not in ids and id(got.encoder.emb) not in ids
    assert len(old) + len(rest) == sum(1 for _ in got.parameters())


def batch():
    torch.manual_seed(3)
    h, w = 120, 160
    depth = (2 + 2 * torch.linspace(0, 1, w)).expand(2, h, w).clone()
    K = torch.tensor([[130.0, 0, 79.5], [0, 130, 59.5], [0, 0, 1]]).repeat(2, 1, 1)
    return {'image': torch.rand(2, 3, h, w), 'depth': depth, 'valid': depth > 0, 'K': K, 'sharp': torch.tensor([True, False])}


@pytest.mark.parametrize('key', ['lt2', 'lu2', 'lt4a', 'lm2', 'lt4i'])
def test_every_new_parameter_gets_a_gradient_and_the_loss_is_finite(base, key):
    model, _ = base
    got = variant(key, model).train()
    open_gates(got)
    total, logs = got.loss(batch(), 0)
    assert torch.isfinite(total)
    total.backward()
    for name, p in got.named_parameters():
        if any(n in name for n in ('gate', 'emb', 'blend', 'copies')):
            assert p.grad is not None and float(p.grad.abs().sum()) > 0, name


def test_intermediate_supervision_adds_a_term(base):
    model, _ = base
    plain, inter = variant('lt4', model).train(), variant('lt4i', model).train()
    for m in (plain, inter):
        open_gates(m)
    t_plain, l_plain = plain.loss(batch(), 0)
    t_inter, l_inter = inter.loss(batch(), 0)
    assert 'inter' in l_inter and l_inter['inter'] > 0 and 'inter' not in l_plain
    assert float(t_inter - t_plain) == pytest.approx(0.3 * l_inter['inter'], rel=1e-3, abs=1e-5)


def test_variable_pass_counts_in_training_and_any_count_at_evaluation(base):
    model, _ = base
    got = variant('lt4v', model).train()
    open_gates(got)
    seen, data = set(), batch()                                             # (batch() seeds the generator: draw it once)
    for step in range(12):
        _, logs = got.loss(data, step)
        seen.add(int(logs['passes']))
    assert seen <= {1, 2, 3, 4} and len(seen) > 1
    got.eval()
    outs = []
    for k in (1, 2, 4, 8, 16):                                              # beyond the training count: the last gate and embedding repeat
        got.encoder.rollout = k
        with torch.no_grad():
            outs.append(got(IMAGE)[0])
    assert all(torch.isfinite(o).all() for o in outs)
    assert not torch.allclose(outs[0], outs[1], atol=1e-4) and not torch.allclose(outs[2], outs[3], atol=1e-5)
    got.encoder.rollout = None


def test_untied_cannot_run_more_passes_than_it_has_copies(base):
    model, _ = base
    got = variant('lu2', model)
    got.encoder.rollout = 3
    with pytest.raises(AssertionError):
        with torch.no_grad():
            got(IMAGE)


def test_the_wide_model_starts_as_its_baseline_and_counts_its_parameters():
    torch.manual_seed(1)
    from research_reset.match.remote import vitb
    base = vitb.Detail12Moge5BlurViTB(checkpoint_blocks=False).eval()
    with torch.no_grad():
        expected = base(IMAGE)[0]
    group = sum(p.numel() for blk in list(base.encoder.blocks)[8:12] for p in blk.parameters())
    for key, extra in (('lt2', 1 + 768), ('lu2', 1 + 768 + group)):
        got = loops.BUILDERS['detail12_moge5_blur_vitb_' + key]().eval()
        result = got.load_state_dict({k: v for k, v in base.state_dict().items() if not k.startswith('encoder.')}, strict=False)
        assert not result.unexpected_keys
        got.load_encoder(base.encoder.state_dict())                        # what train.py does with the pretrained weights
        assert sum(p.numel() for p in got.parameters()) - sum(p.numel() for p in base.parameters()) == extra
        with torch.no_grad():
            out = got(IMAGE)[0]
        assert torch.allclose(out, expected, atol=2e-4, rtol=1e-3), (key, float((out - expected).abs().max()))
        old, rest = got.param_groups()
        assert len(old) + len(rest) == sum(1 for _ in got.parameters())
        assert id(got.encoder.gate) in {id(p) for p in rest} and not any(id(p) in {id(q) for q in old} for p in (got.encoder.gate, got.encoder.emb))
