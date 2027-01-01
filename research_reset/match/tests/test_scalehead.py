"""remote/scalehead.py: everything but the new scale head is frozen, the head sees what it is meant to see, and the trunk file leaves the head out."""
import copy

import pytest
import torch

from research_reset.match import moge_s, train
from research_reset.match.remote import scalehead

H, W = 112, 154
K = torch.tensor([[120.0, 0, 77], [0, 120, 56], [0, 0, 1]])


def batch(n=2):
    torch.manual_seed(1)
    depth = (2 + 2 * torch.linspace(0, 1, W)).expand(n, H, W).clone()
    return {'image': torch.rand(n, 3, H, W), 'depth': depth, 'valid': depth > 0, 'K': K.repeat(n, 1, 1), 'sharp': torch.tensor([True, False][:n])}


def donor_state():
    torch.manual_seed(0)
    return {k: v for k, v in moge_s.MoGeS().state_dict().items() if not k.startswith('model.scale_head.')}


@pytest.mark.parametrize('cls', [scalehead.Cls, scalehead.Pool, scalehead.PoolK])
def test_only_the_head_learns_and_the_rest_is_exactly_the_donors(cls):
    state = donor_state()
    model = cls()
    model.load_encoder(state)
    model.num_tokens = 88
    model.train()
    assert [n for n, p in model.named_parameters() if p.requires_grad and not n.startswith('model.scale_head.')] == []
    assert all(not m.training for n, m in model.named_modules() if n and not n.startswith('model.scale_head'))
    loss, logs = model.loss(batch(), 0)
    assert torch.isfinite(loss) and logs['metric_scale'] > 0
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.model.scale_head.parameters())
    assert all(p.grad is None for n, p in model.named_parameters() if not n.startswith('model.scale_head.'))
    for k, v in model.state_dict().items():
        if not k.startswith('model.scale_head.'):
            assert torch.equal(v, state[k]), k


def test_inputs_of_each_head_and_the_camera_is_read_only_by_pool_k():
    torch.manual_seed(0)
    tokens = torch.randn(2, 1 + 12, 384)
    got = {}
    for kind in ('cls', 'pool', 'pool_k'):
        torch.manual_seed(3)
        head = scalehead.ScaleHead(kind)
        head.tokens = tokens
        with torch.no_grad():
            head.mlp[-1].weight.normal_(0, 1)
            head.camera = torch.zeros(2, 2)
            off = head(None)
            head.camera = torch.tensor([[0.3, 1.0], [-0.2, 1.0]])
            on = head(None)
        got[kind] = (off, on)
    assert scalehead.ScaleHead('cls').mlp[0].in_features == 384 and scalehead.ScaleHead('pool').mlp[0].in_features == 768
    assert torch.equal(got['cls'][0], got['cls'][1]) and torch.equal(got['pool'][0], got['pool'][1])
    assert not torch.allclose(got['pool_k'][0], got['pool_k'][1])
    # the class-only head ignores the patch tokens, the pooled ones do not
    other = tokens.clone()
    other[:, 1:] += 1
    for kind, same in (('cls', True), ('pool', False)):
        torch.manual_seed(3)
        head = scalehead.ScaleHead(kind)
        with torch.no_grad():
            head.mlp[-1].weight.normal_(0, 1)
            head.tokens = tokens
            a = head(None)
            head.tokens = other
            b = head(None)
        assert torch.equal(a, b) == same


def test_known_camera_reaches_the_head_of_pool_k_through_predict():
    state = donor_state()
    m = scalehead.PoolK()
    m.load_encoder(state)
    m.num_tokens = 88
    m.eval()
    seen = []
    m.model.scale_head.register_forward_pre_hook(lambda module, args: seen.append(module.camera.clone()))
    x = batch(1)['image']
    with torch.no_grad():
        m.predict(x, None)
        m.predict(x, K[None])
    assert torch.equal(seen[0], torch.zeros(1, 2))
    assert torch.allclose(seen[1], torch.tensor([[float(torch.tensor(120.0 / W).log()), 1.0]]))


def test_copy_of_the_model_keeps_its_own_hook_and_make_leaves_the_head_out(tmp_path, monkeypatch):
    model = scalehead.Pool()
    model.load_encoder(donor_state())
    twin = copy.deepcopy(model).eval()
    twin.num_tokens = 88
    with torch.no_grad():
        out = twin.predict(batch(1)['image'], None)
    assert torch.isfinite(out['depth']).all() and twin.model.scale_head.tokens is not None and model.model.scale_head.tokens is None
    monkeypatch.setattr(train, 'RUNS', tmp_path)
    monkeypatch.setattr(scalehead, 'FILE', tmp_path / 'scalehead_trunks' / 'copy_full.pt')
    (tmp_path / scalehead.DONOR).mkdir()
    full = moge_s.MoGeS().state_dict()
    torch.save({'model': full, 'step': 8000}, tmp_path / scalehead.DONOR / 'last.pt')
    assert scalehead.main(3, 'x', '--run', 'r', '--make') == 0
    got = torch.load(tmp_path / 'scalehead_trunks' / 'copy_full.pt', weights_only=True)
    assert not any(k.startswith('model.scale_head.') for k in got) and len(got) == len(full) - len([k for k in full if k.startswith('model.scale_head.')])


def ours_model():
    m = scalehead.OursHead()
    m.load_encoder(donor_state())
    m.num_tokens = 88
    return m


def test_ours_only_the_head_learns_and_the_true_camera_term_vanishes_on_its_own_prediction():
    m = ours_model()
    m.train()
    loss, logs = m.loss(batch(), 0)
    assert torch.isfinite(loss) and logs['metric'] > 0
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.model.scale_head.parameters())
    assert all(p.grad is None for n, p in m.named_parameters() if not n.startswith('model.scale_head.'))
    # depth the model itself predicts with the true camera is a zero error of the true-camera term: the loss and predict use one formula
    m.eval()
    b = batch()
    with torch.no_grad():
        own = m.predict(b['image'], b['K'])['depth']
    b = dict(b, depth=own.clone(), valid=torch.ones_like(own, dtype=torch.bool))
    m.train()
    _, logs = m.loss(b, 0)
    assert logs['calibrated'] < 1e-4 and logs['metric'] > 1e-4


def test_ours_multiplies_the_focal_into_the_depth_and_survives_a_failed_focal(monkeypatch):
    m = ours_model().eval()
    x = batch(1)['image']
    state = {'focal': torch.tensor([1.3]), 'shift': torch.tensor([0.4])}
    monkeypatch.setattr(scalehead, 'recover_focal_shift', lambda points, mask, focal=None: (state['focal'] if focal is None else focal, state['shift']))
    with torch.no_grad():
        out = m(x)
        guess = m.predict(x, None)
        half = (H ** 2 + W ** 2) ** 0.5 / 2
        doubled = m.predict(x, 2 * K[None])
        plain = m.predict(x, K[None])
    z = (out['points'][..., 2] + 0.4).clamp_min(1e-6) * out['metric_scale'][:, None, None]
    assert torch.allclose(guess['depth'], z * 1.3, rtol=1e-5)
    assert torch.allclose(plain['depth'], z * (K[0, 0] / half), rtol=1e-5)
    assert torch.allclose(doubled['depth'], 2 * plain['depth'], rtol=1e-5)      # the camera's focal is a factor of the depth
    assert torch.allclose(guess['K'][0, 0, 0], 1.3 * torch.tensor(half), rtol=1e-5)
    state['focal'] = torch.tensor([float('nan')])
    with torch.no_grad():
        bad = m.predict(x, None)
    assert torch.isfinite(bad['depth']).all()


def test_ours_is_registered_and_differs_from_pool_only_in_the_scale_path():
    assert scalehead.BUILDERS['scalehead_ours_blur'] is scalehead.Ours and scalehead.Ours.kind == 'pool'
    a, b = scalehead.Ours(), scalehead.Pool()
    assert [tuple(p.shape) for p in a.model.scale_head.parameters()] == [tuple(p.shape) for p in b.model.scale_head.parameters()]
