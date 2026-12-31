"""CPU tests of arms/structures.py with a tiny random encoder (no files, no downloads)."""
import math

import pytest
import torch

from research_reset.jepa_r2 import config, geometry
from research_reset.jepa_r2.arms import structures as S
from research_reset.jepa_r2.arms.base import DenseDepth
from research_reset.jepa_r2.model import Encoder

NAMES = ['da2metric', 'moge_like', 'metric3d_like', 'unidepth_like', 'bins', 'distcond']


def _batch(H=56, W=84, B=2):
    """Noise photos with smooth depth, two different cameras, one corner of unknown depth."""
    g = torch.Generator().manual_seed(1)
    image = torch.randn(B, 3, H, W, generator=g)
    u = torch.linspace(0, 1, W).expand(H, W)
    v = torch.linspace(0, 1, H)[:, None].expand(H, W)
    planes = [1.2 + 1.0 * u, 3.0 + 2.0 * v]
    depth = torch.stack([planes[i % 2] for i in range(B)]).clone()
    depth[:, :8, :10] = 0.0
    K = torch.tensor([[[f * W, 0, W / 2], [0, f * W, H / 2], [0, 0, 1.0]] for f in ([0.8, 1.2] * B)[:B]])
    return {'image': image, 'depth': depth, 'valid': depth > 0, 'K': K}


def _arm(name):
    torch.manual_seed(0)
    return S.ARMS[name](Encoder(pretrained=False))


def _should_train(arm):
    """Every parameter except DINOv2's mask token, which is only used when patches are masked."""
    return [(n, p) for n, p in arm.named_parameters() if p.requires_grad and not n.endswith('mask_token')]


def _error(arm, batch):
    pred = arm.predict(batch)
    v = batch['valid']
    return (pred[v].log() - batch['depth'][v].log()).abs().mean().item()


def test_exports():
    assert sorted(S.ARMS) == sorted(NAMES)
    for name, ctor in S.ARMS.items():
        assert ctor.name == name and ctor.notes and ctor.protocol in ('U', 'K') and not ctor.needs_pairs
    assert {n for n, c in S.ARMS.items() if c.protocol == 'K'} == {'metric3d_like'}


@pytest.mark.parametrize('name', NAMES)
def test_shapes_at_the_real_size(name):
    arm, batch = _arm(name), _batch(config.H, config.W)
    loss, logs = arm.supervised_loss(batch)
    assert loss.ndim == 0 and torch.isfinite(loss) and all(math.isfinite(x) for x in logs.values())
    seen = {'image': batch['image'], 'K': batch['K']} if arm.protocol == 'K' else {'image': batch['image']}
    pred = arm.predict(seen)                                    # protocol U must work without a camera
    assert pred.shape == (2, config.H, config.W) and torch.isfinite(pred).all() and not pred.requires_grad
    assert pred.min() >= config.MIN_DEPTH and pred.max() <= config.MAX_DEPTH
    assert 0.5 < pred.median() < 8.0                            # starts at indoor distances


@pytest.mark.parametrize('name', NAMES)
def test_every_parameter_gets_a_finite_nonzero_gradient(name):
    arm, batch = _arm(name), _batch()
    opt = torch.optim.Adam(arm.parameters(), 1e-3)
    for step in range(3):                                       # zero-initialised last layers block step 0 only
        opt.zero_grad(set_to_none=True)
        arm.supervised_loss(batch)[0].backward()
        for n, p in _should_train(arm):
            assert p.grad is not None and torch.isfinite(p.grad).all(), (step, n)
        if step < 2:
            opt.step()
    assert not [n for n, p in _should_train(arm) if p.grad.abs().sum() == 0]
    enc, rest = arm.trainable()
    assert enc and rest


@pytest.mark.parametrize('name', NAMES)
def test_a_photo_without_any_depth_is_harmless(name):
    arm, batch = _arm(name), _batch()
    batch['depth'][1] = 0.0
    batch['valid'][1] = False
    loss, _ = arm.supervised_loss(batch)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for _, p in _should_train(arm) if p.grad is not None)


@pytest.mark.parametrize('name', NAMES)
def test_overfits_one_batch(name):
    arm, batch = _arm(name), _batch()
    before = _error(arm, batch)
    opt = torch.optim.Adam(arm.parameters(), 3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 250, eta_min=1e-4)
    for _ in range(250):
        opt.zero_grad(set_to_none=True)
        arm.supervised_loss(batch)[0].backward()
        torch.nn.utils.clip_grad_norm_(arm.parameters(), 1.0)
        opt.step()
        sched.step()
    after = _error(arm, batch)
    print(f'{name}: log-L1 {before:.3f} -> {after:.4f}')
    assert after < 0.06 and after < 0.2 * before


def test_scale_align_recovers_the_scale_and_says_when_it_cannot():
    pred = torch.rand(4, 500) + 0.1
    target = pred * torch.tensor([0.5, 2.0, 7.0, -3.0])[:, None]
    target[:, :100] *= 30.0                                     # outliers do not move a median
    weight = torch.ones_like(pred)
    weight[2] = 0.0
    s, solved = S.scale_align(pred, target, weight)
    assert torch.allclose(s, torch.tensor([0.5, 2.0, 1.0, 1.0]), atol=1e-4)
    assert solved.tolist() == [True, True, False, False]        # no weight; no positive scale


def test_samples_come_from_the_valid_pixels():
    valid = torch.zeros(3, 56, 84, dtype=torch.bool)
    valid[0, 1::4, 3::5] = True                                 # no pixel on a stride-4 or stride-5 grid from row 0
    valid[1, 37, 51] = True
    index = S.valid_samples(valid, 200)
    for i in (0, 1):
        assert valid[i].flatten()[index[i]].all()
    assert index[0].unique().numel() == min(200, int(valid[0].sum()))


def test_moge_solves_the_scale_on_striped_depth():
    """A geometry that is right up to a factor 3, depth known only off the old solve grid."""
    arm, batch = _arm('moge_like'), _batch()
    batch['valid'] = torch.zeros_like(batch['valid'])
    batch['valid'][:, 1::4, 1::4] = True
    truth = geometry.rays(batch['K'], 56, 84, (56, 84)) * batch['depth'][:, None]
    arm.parts = lambda images: (truth / 3.0, torch.full((2,), math.log(3.0)))
    _, logs = arm.supervised_loss(batch)
    assert logs['solved'] == 1.0 and logs['points'] < 1e-5 and logs['log_scale_mse'] < 1e-10


@pytest.mark.parametrize('name', NAMES)
def test_an_empty_photo_does_not_dilute_the_loss(name):
    """With the same predictions, a photo without depth changes no depth term of the loss."""
    arm, batch = _arm(name), _batch()
    with torch.no_grad():                                       # give the heads something that differs between photos
        for p in arm.parameters():
            p.add_(1e-2 * torch.randn_like(p))
    one = {k: v[:1] for k, v in batch.items()}
    two = {k: v.clone() for k, v in batch.items()}
    two['depth'][1] = 0.0
    two['valid'][1] = False
    with torch.no_grad():
        torch.manual_seed(5)
        _, alone = arm.supervised_loss(one)
        torch.manual_seed(5)
        _, both = arm.supervised_loss(two)
    skip = {'ray_mse', 'rpnl', 'solved'}                        # the camera is known without depth; rpnl draws random crops
    for key in alone.keys() - skip:
        assert both[key] == pytest.approx(alone[key], rel=1e-4, abs=1e-6), key


def test_proposal_loss_ignores_scale_and_shift():
    target = torch.rand(2, 56, 84) * 3 + 1
    valid = torch.ones(2, 56, 84, dtype=torch.bool)
    assert S.proposal_norm_loss(2.5 * target + 0.7, target, valid) < 1e-4
    assert S.proposal_norm_loss(torch.rand(2, 56, 84), target, valid) > 0.5


def test_canonical_camera_depth_follows_the_focal_length():
    arm, batch = _arm('metric3d_like'), _batch()
    near = arm.predict(batch)
    longer = batch['K'].clone()
    longer[:, 0, 0] *= 1.5
    longer[:, 1, 1] *= 1.5
    assert torch.allclose(arm.predict({'image': batch['image'], 'K': longer}), 1.5 * near, rtol=1e-4)
    K = torch.tensor([[[S.CANON_F_OVER_W * 280, 0, 140], [0, S.CANON_F_OVER_W * 280, 105], [0, 0, 1.0]]])
    assert torch.allclose(arm.to_canonical(K, 280), torch.ones(1, 1, 1))


def test_predicted_camera_is_learned_from_the_true_one():
    arm, batch = _arm('unidepth_like'), _batch()
    opt = torch.optim.Adam(arm.camera.parameters(), 1e-2)
    cls = arm.encoder(batch['image'])['cls']
    for _ in range(300):
        opt.zero_grad()
        arm.supervised_loss(batch)[0].backward()
        opt.step()
    K = arm.intrinsics(cls, batch['image'].shape[-2:])
    assert torch.allclose(K[:, 0, 0], batch['K'][:, 0, 0], rtol=0.05)
    assert torch.allclose(K[:, 1, 1], batch['K'][:, 1, 1], rtol=0.05)


def test_bin_centres_are_ordered_inside_the_range():
    arm, batch = _arm('bins'), _batch()
    _, centres = arm.parts(batch['image'])
    assert centres.shape == (2, S.N_DISTANCES)
    assert (centres.diff(dim=1) > 0).all() and centres.min() > config.MIN_DEPTH and centres.max() < config.MAX_DEPTH


def test_distance_scores_and_extra_parameters():
    arm, batch = _arm('distcond'), _batch()
    assert arm.scores(arm.encoder(batch['image']), (56, 84)).shape == (2, S.N_DISTANCES, 28, 42)
    base = sum(p.numel() for p in DenseDepth(Encoder(pretrained=False)).parameters())
    for name in NAMES:                                          # heads stay small and alike
        extra = sum(p.numel() for p in _arm(name).parameters()) - base
        assert -1000 <= extra < 80_000, (name, extra)
