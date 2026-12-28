import torch

from research_reset.jepa_r2 import geometry as G


def _K(f, W, H, B=1):
    return torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]]).expand(B, -1, -1)


def test_sideways_shift_is_f_t_over_z():
    H, W, f = 40, 60, 500.0
    for Z, shift in ((5.0, 50.0), (10.0, 25.0)):
        depth = torch.full((1, H, W), Z)
        grid, _, z2 = G.reproject(depth, _K(f, W, H), _K(f, W, H), torch.eye(3)[None], torch.tensor([[0.5, 0.0, 0.0]]))
        u2 = (grid[..., 0] + 1) * W / 2
        u1 = torch.arange(W) + 0.5
        assert torch.allclose(u2 - u1, torch.full_like(u2, shift), atol=1e-3)
        assert torch.allclose(z2, depth)


def test_forward_motion_expands_about_the_centre():
    H, W = 2, 401
    depth = torch.full((1, H, W), 20.0)
    grid, _, _ = G.reproject(depth, _K(500.0, W, H), _K(500.0, W, H), torch.eye(3)[None], torch.tensor([[0.0, 0.0, -5.0]]))
    r1 = torch.arange(W) + 0.5 - W / 2
    r2 = (grid[0, 0, :, 0] + 1) * W / 2 - W / 2
    assert torch.allclose(r2, r1 * 20.0 / 15.0, atol=1e-3)


def test_identity_warp_returns_the_image():
    img = torch.rand(2, 3, 30, 40)
    out, valid = G.warp(img, torch.full((2, 30, 40), 3.0), _K(50.0, 40, 30, 2), _K(50.0, 40, 30, 2), torch.eye(3).expand(2, -1, -1), torch.zeros(2, 3))
    assert valid.all() and torch.allclose(out, img, atol=1e-5)


def test_rotation_alone_ignores_depth():
    a = torch.tensor(0.1)
    R = torch.tensor([[torch.cos(a), 0, torch.sin(a)], [0, 1, 0], [-torch.sin(a), 0, torch.cos(a)]])[None]
    K = _K(60.0, 40, 30)
    g1, _, _ = G.reproject(torch.full((1, 30, 40), 2.0), K, K, R, torch.zeros(1, 3))
    g2, _, _ = G.reproject(torch.full((1, 30, 40), 9.0), K, K, R, torch.zeros(1, 3))
    assert torch.allclose(g1, g2, atol=1e-5)
