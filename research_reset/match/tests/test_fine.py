"""The finest patch loss: all but silent on the every-second-pixel grid, alive on the full one, and it reaches both designs."""
import torch

from research_reset.match import moge_s, variants_moge
from research_reset.match.remote import clean_dev, fine

import utils3d  # noqa: E402
from moge.train import losses  # noqa: E402

H, W = 480, 640
K = torch.tensor([[550.0, 0, 320], [0, 550, 240], [0, 0, 1]])


def room():
    u = torch.linspace(0, 1, W).expand(H, W)
    v = torch.linspace(0, 1, H)[:, None].expand(H, W)
    return 2.5 + 0.3 * torch.sin(25 * u) * torch.sin(19 * v)


def batch():
    torch.manual_seed(1)
    depth = room().expand(2, H, W).clone()
    return {'image': torch.rand(2, 3, H, W), 'depth': depth, 'valid': depth > 0, 'K': K.repeat(2, 1, 1),
            'sharp': torch.tensor([True, False])}


def test_all_but_silent_on_every_second_pixel_and_alive_on_all():
    """A network's mistake is smooth: here it flattens a gently bumpy room."""
    torch.manual_seed(0)
    u = torch.linspace(0, 1, W).expand(H, W)
    v = torch.linspace(0, 1, H)[:, None].expand(H, W)
    truth = 2.5 + 0.3 * torch.sin(12 * u) * torch.sin(9 * v)
    K_n = K * K.new_tensor([1 / W, 1 / H, 1.0])[:, None]
    gt = utils3d.pt.depth_map_to_point_map(truth, intrinsics=K_n)
    flat = utils3d.pt.depth_map_to_point_map(torch.full((H, W), 2.5), intrinsics=K_n)
    mask = torch.ones(H, W, dtype=torch.bool)
    at = fine.AT
    focal = 1 / (1 / K_n[0, 0] ** 2 + 1 / K_n[1, 1] ** 2) ** 0.5
    _, _, scale, _ = losses.affine_invariant_global_loss(flat[at, at], gt[at, at], mask[at, at], align_resolution=48)
    half, _ = losses.affine_invariant_local_loss(flat[at, at], gt[at, at], mask[at, at], focal, scale,
                                                 **moge_s.PATCHES['patch_64'])
    full = float(fine.finest(flat, truth, mask, K))
    assert full > 1e-4 and float(half) < full / 10


def check(base_cls, fine_cls):
    torch.manual_seed(0)
    base = base_cls().train()
    new = fine_cls().train()
    new.load_state_dict(base.state_dict())
    data = batch()
    torch.manual_seed(2)
    before, _ = base.loss(data, 0)
    torch.manual_seed(2)
    after, logs = new.loss(data, 0)
    assert float(after) > float(before), (float(before), float(after))
    after.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in new.parameters())
    return logs


def test_reaches_our_design():
    logs = check(variants_moge.Detail12Moge5Blur, fine.OursFine)
    assert logs['m_patch_64'] > 0


def test_reaches_the_copy():
    logs = check(variants_moge.MoGeSBlur, fine.CopyFine)
    assert logs['fine_64'] > 0


def test_shared_building_photos_are_set_aside():
    dev = [{'group': g, 'split': 'dev'} for g in ('ai_001_005', 'ai_002_001')]
    train = [{'group': 'ai_001_002', 'split': 'train'}, {'group': 'ai_003_001', 'split': 'train'}]
    shared = clean_dev.shared_scenes(dev, train + dev)
    assert shared == {'ai_001_005'}
    one = lambda group, e: {'group': group, 'absrel': e, 'absrel_si': e}
    got = clean_dev.scores([one('room', 0.1)], [one('ai_001_005', 0.1), one('ai_002_001', 0.3)], shared)
    assert abs(got['raw'] - 0.15) < 1e-9 and abs(got['raw_clean'] - 0.2) < 1e-9
