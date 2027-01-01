"""remote/scaleweight.py: only the scale term changes, by the factor, and the upstream loss function is put back afterwards."""
import copy

import torch

from research_reset.match import moge_s
from research_reset.match.remote import scaleweight

H, W = 112, 154
K = torch.tensor([[120.0, 0, 77], [0, 120, 56], [0, 0, 1]])


def batch(n=2):
    torch.manual_seed(1)
    depth = (2 + 2 * torch.linspace(0, 1, W)).expand(n, H, W).clone()
    return {'image': torch.rand(n, 3, H, W), 'depth': depth, 'valid': depth > 0, 'K': K.repeat(n, 1, 1), 'sharp': torch.tensor([True, False][:n])}


def model(factor):
    torch.manual_seed(0)
    m = scaleweight.CopyScale()
    m.factor = factor
    m.num_tokens = 88
    m.eval()
    return m


def test_the_total_moves_by_exactly_the_scale_term_and_the_rest_is_the_copys():
    original = moge_s.losses.metric_scale_loss
    base = model(1.0)
    heavy = model(10.0)
    heavy.load_state_dict(base.state_dict())
    total1, logs1 = base.loss(batch(), 0)
    total10, logs10 = heavy.loss(batch(), 0)
    assert moge_s.losses.metric_scale_loss is original                          # put back
    assert logs1['metric_scale'] > 0 and abs(logs10['metric_scale'] / logs1['metric_scale'] - 10) < 1e-4
    # the upstream weight of the term is 0.1: the total grows by 0.1 x (10 - 1) x the unscaled term
    assert abs(float(total10 - total1) - 0.9 * logs1['metric_scale']) < 1e-4
    for k in logs1:
        if k not in ('metric_scale', 'loss'):
            assert abs(logs1[k] - logs10[k]) < 1e-6, k


def test_gradient_of_the_scale_head_grows_and_the_factor_one_model_is_the_plain_copy():
    plain = moge_s.MoGeS()
    torch.manual_seed(0)
    plain = moge_s.MoGeS().eval()
    plain.num_tokens = 88
    one = model(1.0)
    one.load_state_dict(plain.state_dict())
    t_plain, _ = plain.loss(batch(), 0)
    t_one, _ = one.loss(batch(), 0)
    assert torch.equal(t_plain, t_one)                                          # factor 1 is the copy itself
    grads = {}
    for f in (1.0, 10.0):
        m = model(f)
        m.load_state_dict(plain.state_dict())
        total, _ = m.loss(batch(), 0)
        total.backward()
        grads[f] = sum(float(p.grad.abs().sum()) for p in m.model.scale_head.parameters() if p.grad is not None)
    assert grads[10.0] > 2 * grads[1.0]


def test_the_patch_is_undone_when_the_loss_raises(monkeypatch):
    original = moge_s.losses.metric_scale_loss
    m = model(10.0)
    bad = batch()
    bad['image'] = bad['image'][:, :2]                                          # a broken batch: the forward pass fails
    try:
        m.loss(bad, 0)
    except Exception:
        pass
    assert moge_s.losses.metric_scale_loss is original
    assert scaleweight.BUILDERS['moge_s_blur_scale10'].factor == 10.0 and copy.deepcopy(m).factor == 10.0
