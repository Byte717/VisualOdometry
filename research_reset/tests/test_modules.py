import io
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.models.modules import GLX, LocalControl, RegionalField, count_params  # noqa: E402


def feats(b=2, c=64, h=6, w=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, c, h, w, generator=g), torch.randn(b, c, generator=g)


@pytest.mark.parametrize('hw', [(6, 9), (9, 6), (4, 4), (12, 17)])
def test_glx_identity_at_init_any_shape(hw):
    torch.manual_seed(0)
    m = GLX(64, d=32, n_global=4, heads=4)
    f, c = feats(h=hw[0], w=hw[1])
    o = m(f, c)
    assert o['features'].shape == f.shape
    assert torch.equal(o['features'], f)
    assert torch.equal(o['delta_log_scale'], torch.zeros(2))
    assert torch.isfinite(o['global_tokens']).all()


def test_glx_gradient_flow_from_step_zero():
    torch.manual_seed(0)
    m = GLX(64, d=32, n_global=4, heads=4)
    f, c = feats()
    o = m(f, c)
    target = torch.randn_like(f)
    loss = ((o['features'] - target) ** 2).mean() + (o['delta_log_scale'] - 0.3).pow(2).mean()
    loss.backward()
    assert m.out.weight.grad.abs().sum() > 0                       # zero-initialised projection still learns
    assert m.scale_mlp[-1].weight.grad.abs().sum() > 0
    assert m.l2g.q.weight.grad is None or m.l2g.q.weight.grad.abs().sum() == 0   # blocked only at step 0
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    opt.step(); opt.zero_grad()
    o = m(f, c)
    loss = ((o['features'] - target) ** 2).mean() + (o['delta_log_scale'] - 0.3).pow(2).mean()
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert m.l2g.q.weight.grad.abs().sum() > 0 and m.g2l.kv.weight.grad.abs().sum() > 0


def test_glx_deterministic_and_checkpoint_roundtrip():
    torch.manual_seed(1); a = GLX(64, d=32, n_global=4, heads=4)
    torch.manual_seed(1); b = GLX(64, d=32, n_global=4, heads=4)
    for p in a.parameters():
        torch.nn.init.normal_(p, std=0.05)
    b.load_state_dict(a.state_dict())
    buf = io.BytesIO(); torch.save(a.state_dict(), buf); buf.seek(0)
    c = GLX(64, d=32, n_global=4, heads=4); c.load_state_dict(torch.load(buf, weights_only=True))
    f, cl = feats()
    oa, ob, oc = a(f, cl), b(f, cl), c(f, cl)
    assert torch.equal(oa['features'], ob['features']) and torch.equal(oa['features'], oc['features'])
    a.train(); ot = a(f, cl); a.eval(); oe = a(f, cl)                # no dropout / batch-norm: modes agree
    assert torch.allclose(ot['features'], oe['features'])


def test_glx_mixed_precision_forward_is_finite():
    torch.manual_seed(0)
    m = GLX(64, d=32, n_global=4, heads=4)
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.05)
    f, c = feats()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        o = m(f, c)
    assert torch.isfinite(o['features'].float()).all() and torch.isfinite(o['delta_log_scale'].float()).all()


def test_glx_ablations_and_local_control_identity():
    f, c = feats()
    one = GLX(64, d=32, n_global=4, heads=4, bidirectional=False)
    o = one(f, c)
    assert torch.equal(o['features'], f) and 'delta_log_scale' in o
    nos = GLX(64, d=32, n_global=4, heads=4, scale_readout=False)
    assert 'delta_log_scale' not in nos(f, c)
    lc = LocalControl(64, hidden=16)
    assert torch.equal(lc(f, c)['features'], f)
    assert count_params(lc) > 0


def test_regional_field_is_bounded_zero_mean_and_zero_at_init():
    torch.manual_seed(0)
    rf = RegionalField(in_ch=16, grid=4, r_max=0.25)
    x = torch.randn(2, 16, 24, 33)
    r0 = rf(x, (50, 70))
    assert torch.equal(r0, torch.zeros_like(r0))
    torch.nn.init.normal_(rf.net[-1].weight, std=5.0); torch.nn.init.constant_(rf.net[-1].bias, 3.0)
    valid = (torch.rand(2, 50, 70) > 0.3).float()
    r = rf(x, (50, 70), valid)
    assert r.abs().max() <= 0.5 + 1e-5                               # |r - mean| <= 2 r_max
    mean = (r * valid).sum((1, 2)) / valid.sum((1, 2))
    assert torch.allclose(mean, torch.zeros(2), atol=1e-5)           # cannot duplicate the global scale


def _plane_geometry(h=24, w=32, focal=1.2, shift=0.3):
    import sys as _s
    from research_reset.models import moge_adapter as MA
    MA.add_pinned_moge()
    from moge.utils.geometry_torch import normalized_view_plane_uv
    uv = normalized_view_plane_uv(width=w, height=h, aspect_ratio=w / h, dtype=torch.float32, device='cpu')
    rays = torch.cat([uv / focal, torch.ones(h, w, 1)], -1)
    n = torch.nn.functional.normalize(torch.tensor([0.2, -0.3, 1.0]), dim=0)
    z = 2.0 / (rays @ n)                                             # plane n . X = 2
    X = z[..., None] * rays
    points = X - torch.tensor([0.0, 0.0, shift])                      # affine-invariant convention: z_pred = z - t
    normals = n.expand(h, w, 3)
    return points[None], normals[None], torch.tensor([focal]), torch.tensor([shift]), n


def test_normal_refine_keeps_an_exact_plane_and_denoises_a_perturbed_one():
    from research_reset.models.modules import NormalRefine
    points, normals, focal, shift, n = _plane_geometry()
    m = NormalRefine(feat_ch=4, iterations=3)
    feat = torch.zeros(1, 4, 24, 32); img = torch.zeros(1, 3, 24, 32); mask = torch.ones(1, 24, 32)
    out = m(points, normals, mask, feat, img, focal, shift, gate_override=1.0)
    assert torch.allclose(out, points, atol=1e-4)                     # fixed point
    g = torch.Generator().manual_seed(0)
    noisy = points.clone(); noisy[..., 2] += 0.05 * torch.randn(1, 24, 32, generator=g)
    def plane_err(p):
        X = p + torch.tensor([0.0, 0.0, 0.3])
        return float(((X @ n) - 2.0).abs().mean())
    ref = m(noisy, normals, mask, feat, img, focal, shift, gate_override=1.0)
    assert plane_err(ref) < 0.5 * plane_err(noisy)
    ident = m(noisy, normals, mask, feat, img, focal, shift)          # learned gate is zero at init -> identity
    assert torch.allclose(ident, noisy, atol=1e-6)
