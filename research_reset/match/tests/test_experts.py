"""remote/experts.py, routing_report.py, experts_profile.py: every arm starts as the baseline, every new parameter learns, the
aux losses enter the loss, the parameter groups, routing statistics and controls are what the module docstring says."""
import copy
import math

import numpy as np
import pytest
import torch

from research_reset.match import variants_moge
from research_reset.match.remote import experts as ex

IMAGE = torch.rand(1, 3, 72, 96)                        # 4:3, so the 30 x 40 token grid (1,201 tokens with the class token)
NEW = ('scale_experts.', 'head_experts.', 'encoder.layers.')
FFN_S = 384 * 1536 * 2 + 1536 + 384                     # one ViT-S FFN: 1,181,568


@pytest.fixture(scope='module')
def base():
    torch.manual_seed(0)
    model = variants_moge.Detail12Moge5Blur().eval()
    with torch.no_grad():
        out = model(IMAGE)
    return model, out[0]


def variant(key, base_model):
    model = ex.BUILDERS['%s_%s' % (ex.BASE, key)]().eval()
    result = model.load_state_dict(base_model.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert all(k.startswith(NEW) for k in result.missing_keys), result.missing_keys
    model.sync_experts()                                 # what load_encoder does after the pretrained weights are in
    return model


def count(model):
    return sum(p.numel() for p in model.parameters())


def new_names(model, base_model):
    known = set(base_model.state_dict())
    return [n for n, _ in model.named_parameters() if n not in known]


def perturb(model, base_model, scale=0.02):
    """Move every new parameter a little (experts apart, routers off zero, c4's gate open), as training would."""
    torch.manual_seed(5)
    names = set(new_names(model, base_model))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in names:
                p.add_(scale * torch.randn_like(p))
                if n.endswith('.gate'):
                    p.fill_(0.2)


def batch():
    torch.manual_seed(3)
    h, w = 120, 160
    depth = (2 + 2 * torch.linspace(0, 1, w)).expand(2, h, w).clone()
    K = torch.tensor([[130.0, 0, 79.5], [0, 130, 59.5], [0, 0, 1]]).repeat(2, 1, 1)
    return {'image': torch.rand(2, 3, h, w), 'depth': depth, 'valid': depth > 0, 'K': K, 'sharp': torch.tensor([True, False])}


# ------------------------------------------------------------------------------------------------ function preservation
@pytest.mark.parametrize('key', sorted(ex.SPECS))
def test_every_arm_starts_as_the_baseline(base, key):
    model, expected = base
    got = variant(key, model)
    with torch.no_grad():
        out = got(IMAGE)[0]
    assert torch.allclose(out, expected, atol=2e-4, rtol=1e-3), float((out - expected).abs().max())


def test_masked_computation_equals_gather(base):
    model, _ = base
    for key in ('xc1', 'xc3', 'xc2img'):
        got = variant(key, model)
        perturb(got, model)
        with torch.no_grad():
            a = got(IMAGE)[0]
            got.set_impl('masked')
            b = got(IMAGE)[0]
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (key, float((a - b).abs().max()))


# ------------------------------------------------------------------------------------------------ gradients and aux losses
GRAD_KEYS = ['xa1', 'xa1f', 'xa2', 'xa3', 'xa_rand', 'xb1', 'xb2', 'xb_randgate', 'xc1', 'xc2', 'xc3', 'xc4', 'xc2img', 'xc_hash']   # wide arms: below


@pytest.mark.parametrize('key', GRAD_KEYS)
def test_every_new_parameter_gets_a_gradient_and_the_loss_is_finite(base, key):
    model, _ = base
    got = variant(key, model).train()
    perturb(got, model)
    got.record_routing(True)
    total, logs = got.loss(batch(), 0)
    assert torch.isfinite(total) and all(math.isfinite(v) for v in logs.values()), logs
    total.backward()
    spec = got.spec
    names = new_names(got, model)
    assert names
    params = dict(got.named_parameters())
    silent = [n for n in names if params[n].grad is None or float(params[n].grad.abs().sum()) == 0]
    allowed = set()
    if spec.level == 'image' and spec.route == 'top1':
        # two photos choose at most two of the experts: the others cannot learn from this batch (the router must)
        for _, m in got.routed_modules():
            chosen = set(m.last_routing['ids'].flatten().tolist())
            listed = list(m.experts) if isinstance(m, ex.ScaleExperts) else list(m.copies)
            allowed |= {id(p) for e, expert in enumerate(listed) if e not in chosen for p in expert.parameters()}
    assert all(id(params[n]) in allowed for n in silent), silent
    assert all('router' not in n for n in silent)


def test_the_aux_losses_enter_the_loss_and_the_logs(base):
    model, _ = base
    for key, expected in (('xa2', ('balance', 'zloss', 'aux', 'max_share')), ('xa3', ('source_ce', 'aux')),
                          ('xc1', ('balance', 'zloss', 'aux', 'max_share')), ('xc3', ('balance', 'zloss', 'aux')),
                          ('xc2img', ('balance', 'zloss', 'aux')), ('xc4', ('moe_gate',))):
        got = variant(key, model).train()
        perturb(got, model)
        total, logs = got.loss(batch(), 0)
        assert all(k in logs and math.isfinite(logs[k]) for k in expected), (key, logs)
        s = got.spec
        weighted = s.balance * logs.get('balance', 0) + s.zloss * logs.get('zloss', 0) + s.source * logs.get('source_ce', 0)
        assert logs.get('aux', 0) == pytest.approx(weighted, rel=1e-4, abs=1e-7), key
        main = sum(v for k, v in logs.items() if k in ('camera', 'edge', 'metric', 'calibrated')) + \
            5.0 * sum(v for k, v in logs.items() if k.startswith('m_'))
        assert float(total.detach()) == pytest.approx(main + logs.get('aux', 0), rel=1e-4), key
        if key in ('xc1', 'xc3'):
            assert 2.0 - 1e-4 <= logs['balance'] <= 2 * s.k + 1e-4        # two layers, each between 1 (uniform) and E
    plain = variant('xa1', model).train()
    _, logs = plain.loss(batch(), 0)
    assert 'aux' not in logs and 'balance' not in logs


# ------------------------------------------------------------------------------------------------ parameter groups and counts
@pytest.mark.parametrize('key', ['xa1', 'xa_rand', 'xb2', 'xc1', 'xc2', 'xc4', 'xc5', 'xc_widen', 'xc_hash'])
def test_param_groups_partition_the_parameters(base, key):
    model, _ = base
    got = variant(key, model)
    old, rest = got.param_groups()
    ids_old, ids_rest = {id(p) for p in old}, {id(p) for p in rest}
    assert not ids_old & ids_rest and len(ids_old) == len(old) and len(ids_rest) == len(rest)
    assert ids_old | ids_rest == {id(p) for p in got.parameters()}
    backbone = {id(p) for p in got.encoder.backbone.parameters()}
    assert backbone <= ids_old
    copied = {id(p) for m in got.expert_modules() for p in m.parameters()}
    if got.spec.expert_rate == 'new':
        assert copied and copied <= ids_rest                                 # c5: the copies learn at the new-part rate
    else:
        assert copied <= ids_old
    assert ids_old == backbone | (copied if got.spec.expert_rate == 'encoder' else set())
    for name, p in got.named_parameters():
        if 'router' in name or name.endswith(('.gate', '.phi', '.scale')) or name.startswith(('scale_experts', 'head_experts')):
            assert id(p) in ids_rest, name


def test_parameter_counts(base):
    model, _ = base
    n0 = count(model)
    c = {k: count(variant(k, model)) for k in ('xa1', 'xa_wide', 'xa_ens', 'xa_rand', 'xc1', 'xc2', 'xc2e8', 'xc_widen', 'xc_widen2',
                                               'xc_hash', 'xc1hash', 'xc4', 'xb2', 'xb_wide', 'xb_ens', 'xb_randgate')}
    path = 768 * 128 + 128 + 128 + 1
    assert c['xa_ens'] - n0 == 4 * path and c['xa_rand'] == c['xa_ens']             # the frozen router is buffers
    assert c['xa1'] - n0 == 4 * path + 768 * 4 + 4
    assert c['xa1'] - c['xa_wide'] == 768 * 4 + 4 + 3                              # matched but for the router and 3 output biases
    router = 384 * 4 + 4
    assert c['xc1'] - n0 == 2 * (3 * FFN_S + router)
    assert c['xc2'] - n0 == 2 * (4 * FFN_S + router)
    assert c['xc2e8'] - n0 == 2 * (8 * FFN_S + 384 * 8 + 8)
    assert c['xc_widen'] == c['xc1'] - 2 * router - 2 * 3 * 384                    # total-parameter-matched to c1 (no extra output bias)
    assert c['xc_widen2'] - n0 == 2 * (FFN_S - 384)
    assert c['xc_hash'] - n0 == 2 * 4 * FFN_S and c['xc1hash'] - n0 == 2 * 3 * FFN_S
    assert c['xc4'] - n0 == 2 * (4 * FFN_S + 384 * 256 + 2)
    branch = 9 * 64 * 32 + 64 + 32 + 1
    assert c['xb_ens'] - n0 == 4 * branch and c['xb_randgate'] == c['xb_ens']
    assert c['xb2'] - n0 == 4 * branch + 64 * 4 + 4
    assert c['xb_wide'] - n0 == 9 * 64 * 128 + 2 * 128 + 128 + 1


def test_accounting_of_active_parameters_and_flops(base):
    model, _ = base
    dense = ex.accounting(model)
    assert dense['active_params'] == dense['params'] == count(model) and dense['gflop_rel'] == 1.0
    c1, c2, c3 = (ex.accounting(variant(k, model)) for k in ('xc1', 'xc2', 'xc3'))
    assert c1['params'] - c1['active_params'] == 2 * round(4 * FFN_S * 3 / 4)   # 3 of the 4 experts idle per token
    assert c2['params'] - c2['active_params'] == 2 * round(4 * FFN_S * 3 / 4)   # the shared expert always active
    assert c3['params'] - c3['active_params'] == 2 * round(4 * FFN_S * 2 / 4)
    ffn = 2 * 1201 * 2 * 384 * 1536 / 1e9                                       # 2.83 GFLOP, ARCHITECTURE.md / LIT_MOE.md
    assert c1['gflop_delta'] == pytest.approx(2 * 2 * 1201 * 384 * 4 / 1e9, rel=1e-3)
    assert c2['gflop_delta'] == pytest.approx(2 * ffn, rel=1e-2)
    masked = ex.accounting(variant('xc1', model), impl='masked')
    assert masked['active_params'] == masked['params'] and masked['gflop_delta'] == pytest.approx(2 * 3 * ffn, rel=1e-2)
    widen = ex.accounting(variant('xc_widen', model))
    assert widen['active_params'] == widen['params'] and widen['gflop_delta'] == pytest.approx(2 * 3 * ffn, rel=1e-3)
    b2 = ex.accounting(variant('xb2', model))
    assert b2['gflop_delta'] == pytest.approx(4 * 0.709, rel=0.02)              # 0.71 GFLOP per head expert (LIT_MOE.md)


# ------------------------------------------------------------------------------------------------ routing statistics
def test_routing_statistics_shapes_and_sums(base):
    model, _ = base
    checks = {'xc2': ('token', (1, 1201, 4), (1, 1201, 1)), 'xc3': ('token', (1, 1201, 4), (1, 1201, 2)),
              'xc4': ('token', (1, 1201, 4), (1, 1201, 1)), 'xc2img': ('image', (1, 4), (1, 1)),
              'xc_hash': ('token', (1, 1201, 4), (1, 1201, 1)), 'xb2': ('pixel', (1, 120, 160, 4), (1, 120, 160, 1)),
              'xb1': ('image', (1, 4), (1, 1)), 'xa1': ('image', (1, 4), (1, 1)), 'xa2': ('image', (1, 4), (1, 1))}
    for key, (level, probs, ids) in checks.items():
        got = variant(key, model)
        perturb(got, model)
        with torch.no_grad():
            got(IMAGE)
        assert all(m.last_routing is None for _, m in got.routed_modules())     # nothing kept unless asked
        got.record_routing(True, probe=True)
        with torch.no_grad():
            got(IMAGE)
        for _, m in got.routed_modules():
            r = m.last_routing
            assert r['level'] == level and tuple(r['probs'].shape) == probs and tuple(r['ids'].shape) == ids, (key, r['probs'].shape)
            assert torch.allclose(r['probs'].sum(-1), torch.ones(()), atol=1e-5)
            assert not r['probs'].requires_grad and r['probs'].device.type == 'cpu'
            if key == 'xc3':
                assert (r['ids'][..., 0] != r['ids'][..., 1]).all()
            if key == 'xc2':
                cos = r['expert_cosine']
                assert cos.shape == (4, 4) and torch.allclose(cos.diagonal(), torch.ones(4), atol=1e-4)
        assert len(got.routed_modules()) == (2 if key.startswith('xc') else 1)


def layer_of(base_model, key, block=10):
    spec = ex.SPECS[key]
    dense = base_model.encoder.backbone.blocks[block].mlp
    layer = ex.ExpertFFN(dense, spec)
    layer.sync(dense)
    torch.manual_seed(7)
    with torch.no_grad():
        for e in layer.copies:
            for p in e.parameters():
                p.add_(0.05 * torch.randn_like(p))
    return layer, dense


def test_top1_routing_with_one_forced_expert_equals_that_expert(base):
    model, _ = base
    h = torch.randn(2, 50, 384)
    for key in ('xc1', 'xc2'):
        layer, dense = layer_of(model, key)
        experts = layer.experts(dense)
        for j in range(4):
            with torch.no_grad():
                layer.router.weight.zero_()
                layer.router.bias.zero_()
                layer.router.bias[j] = 20.
                for impl in ('gather', 'masked'):
                    layer.impl = impl
                    got = layer(h, dense)
                    want = experts[j](h) if key == 'xc1' else 0.5 * dense(h) + 0.5 * experts[j](h)
                    assert torch.allclose(got, want, atol=1e-5), (key, j, impl)
        assert layer.aux['balance'].item() == pytest.approx(4.0, rel=1e-3)      # everything on one expert: the Switch maximum E


def test_identical_experts_give_the_dense_ffn_whatever_the_routing(base):
    model, _ = base
    h = torch.randn(2, 50, 384)
    dense = model.encoder.backbone.blocks[11].mlp
    with torch.no_grad():
        want = dense(h)
        for key in ('xc1', 'xc2', 'xc3', 'xc_hash', 'xc2img'):
            layer = ex.ExpertFFN(dense, ex.SPECS[key])
            layer.sync(dense)
            if layer.router is not None:
                layer.router.weight.normal_()
            assert torch.allclose(layer(h, dense), want, atol=1e-5), key


# ------------------------------------------------------------------------------------------------ controls
def test_widening_is_function_preserving_and_is_applied_once(base):
    model, _ = base
    h = torch.randn(2, 50, 384)
    for key, factor in (('xc_widen', 4), ('xc_widen2', 2)):
        dense = copy.deepcopy(model.encoder.backbone.blocks[10].mlp)
        with torch.no_grad():
            want = dense(h)
            layer = ex.ExpertFFN(dense, ex.SPECS[key])
            layer.sync(dense)
            layer.sync(dense)                                               # a second call must not divide again
            assert torch.allclose(layer(h, dense), want, atol=1e-5), key
            assert layer.extra.fc1.out_features == (factor - 1) * 1536
            chunks = torch.cat((dense.fc2.weight, layer.extra.fc2.weight), 1).reshape(384, factor, 1536)
            original = model.encoder.backbone.blocks[10].mlp.fc2.weight
            assert torch.allclose(chunks.sum(1), original, atol=1e-6)            # the copies' output weights sum to the original
            assert not torch.allclose(chunks[:, 0], chunks[:, 1])                  # but differ (symmetry broken, zero-sum)
            assert torch.equal(layer.extra.fc1.weight[:1536], dense.fc1.weight)   # hidden units duplicated exactly


@pytest.mark.parametrize('key', ['xa1', 'xa_ens', 'xa_wide', 'xb2', 'xb_wide', 'xc_widen'])
def test_uniform_copies_do_not_stay_copies(base, key):
    """From the unperturbed start: identical copies behind a uniform mixture (or duplicated hidden units) get different
    gradients, and a zero-initialised soft router gets a gradient, so training can move them apart."""
    model, _ = base
    got = variant(key, model).train()
    total, _ = got.loss(batch(), 0)
    total.backward()
    if key == 'xc_widen':
        layer, dense = got.encoder.layers[0], got.encoder.backbone.blocks[10].mlp
        g = torch.cat((dense.fc1.weight.grad, layer.extra.fc1.weight.grad)).reshape(4, 1536, 384)
    else:
        m = got.routed_modules()[0][1]
        if m.wide is not None:
            first = m.wide[0] if key == 'xa_wide' else m.wide[0][0]
            g = first.weight.grad.reshape(4, -1, *first.weight.shape[1:])
        else:
            g = torch.stack([(e[0] if key.startswith('xa') else e[0][0]).weight.grad for e in m.experts])
        if m.router is not None:
            assert float(m.router.weight.grad.abs().sum()) > 0
    assert float(g.abs().sum()) > 0 and not torch.allclose(g[0], g[1], rtol=1e-3, atol=0)


def test_hash_routing_is_fixed_balanced_and_has_no_router(base):
    model, _ = base
    layer, dense = layer_of(model, 'xc_hash')
    assert layer.router is None and not any('router' in n for n, _ in layer.named_parameters())
    layer.record = True
    with torch.no_grad():
        layer(torch.randn(1, 1201, 384), dense)
        a = layer.last_routing['ids'].clone()
        layer(3 * torch.randn(1, 1201, 384) + 1, dense)
        b = layer.last_routing['ids']
    assert torch.equal(a, b)
    counts = torch.bincount(a.flatten(), minlength=4)
    assert counts.min() > 0.8 * 1201 / 4
    again = ex.ExpertFFN(dense, ex.SPECS['xc_hash'])
    assert torch.equal(again.table, layer.table)                             # the same table in every process


def test_frozen_random_routers_are_buffers_and_ensembles_have_none(base):
    model, _ = base
    for key in ('xa_rand', 'xb_randgate'):
        got = variant(key, model)
        m = got.routed_modules()[0][1]
        assert m.router.frozen and not any('router' in n for n, _ in got.named_parameters())
        assert any('router.weight' in k for k in got.state_dict())           # saved with the checkpoint
        assert float(m.router.weight.abs().sum()) > 0
    for key in ('xa_ens', 'xb_ens', 'xa_wide', 'xb_wide'):
        assert variant(key, model).routed_modules()[0][1].router is None


# ------------------------------------------------------------------------------------------------ ViT-B twins
def test_the_wide_model_starts_as_its_baseline_and_counts_its_parameters():
    torch.manual_seed(1)
    from research_reset.match.remote import vitb
    base = vitb.Detail12Moge5BlurViTB(checkpoint_blocks=False).eval()
    with torch.no_grad():
        expected = base(IMAGE)[0]
    ffn = 768 * 3072 * 2 + 3072 + 768
    for key, extra in (('xa1', 4 * (1536 * 128 + 128 + 128 + 1) + 1536 * 4 + 4), ('xc2', 2 * (4 * ffn + 768 * 4 + 4))):
        got = ex.BUILDERS['%s_vitb_%s' % (ex.BASE, key)]().eval()
        result = got.load_state_dict({k: v for k, v in base.state_dict().items() if not k.startswith('encoder.')}, strict=False)
        assert not result.unexpected_keys
        got.load_encoder(base.encoder.state_dict())                          # what train.py does with the pretrained weights
        assert count(got) - count(base) == extra, key
        with torch.no_grad():
            out = got(IMAGE)[0]
        assert torch.allclose(out, expected, atol=2e-4, rtol=1e-3), (key, float((out - expected).abs().max()))
        old, rest = got.param_groups()
        assert len(old) + len(rest) == count_tensors(got)
        assert {id(p) for p in got.backbone().parameters()} <= {id(p) for p in old}


def count_tensors(model):
    return sum(1 for _ in model.parameters())


# ------------------------------------------------------------------------------------------------ routing_report pure functions
def test_entropy_and_effective_number():
    from research_reset.match.remote import routing_report as rr
    assert rr.entropy(np.full(4, .25)) == pytest.approx(math.log(4))
    assert rr.effective_number(np.full(4, .25)) == pytest.approx(4)
    assert rr.effective_number(np.array([1., 0, 0, 0])) == pytest.approx(1)
    assert rr.entropy(np.array([[.5, .5], [1, 0]])) == pytest.approx([math.log(2), 0])
    s = rr.usage_summary(np.array([3., 1, 0, 0]))
    assert s['max_share'] == pytest.approx(.75) and s['share'] == pytest.approx([.75, .25, 0, 0])
    assert s['effective'] == pytest.approx(math.exp(-(.75 * math.log(.75) + .25 * math.log(.25))))


def test_bins_regions_and_complexity():
    from research_reset.match.remote import routing_report as rr
    values = np.arange(1, 10, dtype=float)
    edges = rr.tercile_edges(values)
    assert len(edges) == 2 and edges[0] < edges[1]
    names = [rr.bin_of(v, edges) for v in values]
    assert names.count('low') == names.count('mid') == names.count('high') == 3
    assert rr.bin_of(float('nan'), edges) == 'unknown'
    masks = rr.region_masks(6, 9)
    assert set(masks) >= {'top', 'middle', 'bottom', 'left', 'centre_col', 'right', 'centre', 'border'}
    assert (masks['top'] | masks['middle'] | masks['bottom']).all() and not (masks['top'] & masks['bottom']).any()
    assert (masks['centre'] ^ masks['border']).all() and int(masks['centre'].sum()) == 2 * 3
    flat = np.zeros((40, 40, 3), np.uint8)
    stripes = np.zeros((40, 40, 3), np.uint8)
    stripes[:, ::4] = 255
    assert rr.edge_density(flat) == 0 and rr.edge_density(stripes) > 0.3


def test_mutual_information_and_permutation_null():
    from research_reset.match.remote import routing_report as rr
    assert rr.mutual_information(np.array([[10., 0], [0, 10]])) == pytest.approx(math.log(2))
    assert rr.mutual_information(np.array([[5., 5], [5, 5]])) == pytest.approx(0, abs=1e-12)
    labels = np.array(['a'] * 20 + ['b'] * 20)
    usage = np.zeros((40, 2))
    usage[:20, 0], usage[20:, 1] = 1, 1
    mi, p = rr.mi_with_null(labels, usage, permutations=200, seed=0)
    assert mi == pytest.approx(math.log(2)) and p < 0.02
    rng = np.random.default_rng(0)
    mi, p = rr.mi_with_null(labels, rng.dirichlet([1, 1], 40), permutations=200, seed=0)
    assert p > 0.01


def test_weight_divergence():
    from research_reset.match.remote import routing_report as rr
    w0 = torch.randn(100)
    d = rr.divergence([w0.clone(), w0 + 0.1 * w0, w0 + 0.1 * torch.randn(100)], w0)
    assert d['relative_distance'][0] == pytest.approx(0, abs=1e-7) and d['relative_distance'][1] == pytest.approx(0.1, rel=1e-4)
    assert len(d['pairwise_relative_distance']) == 3 and d['pairwise_relative_distance'][0][1] == pytest.approx(0.1, rel=1e-4)
    assert d['pairwise_delta_cosine'][1][1] == pytest.approx(1.0)


def test_image_rows_from_token_routing():
    from research_reset.match.remote import routing_report as rr
    probs = torch.zeros(1, 1 + 6 * 9, 3)
    probs[..., 0] = 1
    probs[0, 1:1 + 9, 0], probs[0, 1:1 + 9, 2] = 0, 1                          # the first token row goes to expert 2
    ids = probs.argmax(-1, keepdim=True)
    row = rr.routing_row({'level': 'token', 'probs': probs, 'ids': ids}, grid=(6, 9))
    assert row['top_e2'] == pytest.approx(9 / 54) and row['usage_e0'] == pytest.approx(45 / 54)
    assert row['top_top_e2'] == pytest.approx(0.5) and row['top_bottom_e2'] == 0
    assert row['entropy_token'] == pytest.approx(0)


# ------------------------------------------------------------------------------------------------ profile smoke test
def test_profile_smoke_on_the_cpu():
    from research_reset.match.remote import experts_profile as ep
    out = ep.profile('%s_xc1' % ex.BASE, torch.device('cpu'), size=(56, 70), train_batch=1, batches=(1,), iters=1, warmup=0,
                     impl='masked')
    assert out['accounting']['impl'] == 'masked' and out['train_step_ms'] > 0 and out['latency_ms']['1'] > 0
    assert out['peak_memory_mb'] is None                                      # not measured off an NVIDIA chip
