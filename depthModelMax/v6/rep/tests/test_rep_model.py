"""Integration tests against the real MoGe-2 ViT-B weights in the research archive (skipped when absent). Tiny inputs, CPU."""
import pytest
import torch

from depthModelMax.v6 import campaign as C

W = C.RESEARCH / 'models' / 'v4_a1' / 'pretrained' / 'model.pt'
pytestmark = pytest.mark.skipif(not W.exists(), reason='archive weights absent')


@pytest.fixture(scope='module')
def base():
    from depthModelMax.v6.rep import model as M
    b, sha = M.load_base(torch.device('cpu'))
    return b


def test_identity_parity_and_gradient_flow(base):
    from depthModelMax.v6.rep import model as M
    torch.manual_seed(0)
    img = torch.rand(1, 3, 112, 154)
    with torch.no_grad():
        ref = base(img, num_tokens=88)
    m = M.RepModel(base, 'T3', lora_blocks=2, lora_r=4)
    o = m(img, 88, points_grad=True)
    assert torch.equal(o['points'], ref['points']) and torch.equal(o['log_s_cls'].exp(), ref['metric_scale'])
    d = M.RepModel.depth_map(o, torch.zeros(1))
    d.log().mean().backward()
    tr = m.trainable()
    assert all(not p.requires_grad for n, p in m.named_parameters() if n not in tr)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in tr.items() if n.startswith('decoder'))
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in tr.items() if n.endswith('.B'))


def test_adapter_toggle_restores_teacher(base):
    from depthModelMax.v6.rep import model as M
    from depthModelMax.v6.rep.lora import set_lora_enabled
    m = M.RepModel(base, 'T3', lora_blocks=2, lora_r=4)
    for n, p in m.trainable().items():
        if n.endswith('.B'):
            torch.nn.init.normal_(p, std=0.05)
    img = torch.rand(1, 3, 112, 154)
    with torch.no_grad():
        a = m.trunk(img, 88)[0]
        set_lora_enabled(m, False)
        t = m.trunk(img, 88)[0]
        ref = base.encoder(img, 8, 11, return_class_token=True)[1]
    assert not torch.allclose(a, t) and torch.allclose(t, ref, atol=1e-5)


def test_checkpoint_roundtrip(base):
    from depthModelMax.v6.rep import model as M
    a = M.RepModel(base, 'T3', lora_blocks=2, lora_r=4)
    for p in a.trainable().values():
        torch.nn.init.normal_(p, std=0.01)
    b = M.RepModel(base, 'T3', lora_blocks=2, lora_r=4)
    b.load_train_state(a.train_state())
    assert all(torch.equal(a.trainable()[k], b.trainable()[k]) for k in a.trainable())
