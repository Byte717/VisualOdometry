"""CPU tests of the pose-pair arms on a synthetic textured plane seen by two cameras (tiny random encoder, no files)."""
import copy
import math

import pytest
import torch
from torch.nn import functional as F

from research_reset.jepa_r2 import config
from research_reset.jepa_r2.arms import jepa
from research_reset.jepa_r2.arms.base import DenseDepth
from research_reset.jepa_r2.geometry import rays
from research_reset.jepa_r2.model import Encoder

H, W, Z = config.H, config.W, 3.0


def _rot(a):
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def plane_pairs(B=3, seed=0, depth=Z, same_t=None):
    """A plane at `depth` in front of camera 1 with a smooth random texture; both photos are drawn from it exactly."""
    g = torch.Generator().manual_seed(seed)
    K = torch.tensor([[230.0, 0, W / 2], [0, 230.0, H / 2], [0, 0, 1]]).expand(B, 3, 3)
    R = torch.stack([_rot(a) for a in (0.03, -0.05, 0.02, 0.0)[:B]])
    t = torch.tensor([[0.3, 0.02, 0.05], [-0.12, 0.05, -0.1], [0.5, -0.05, 0.0], [0.2, 0.0, 0.3]])[:B]
    if same_t is not None:
        t = torch.tensor(same_t).expand(B, 3)
    waves = torch.randn(B, 3, 24, 2, generator=g) * 6
    phase = torch.rand(B, 3, 24, generator=g) * 6.28

    def texture(x, y):
        a = waves[..., 0, None, None] * x[:, None, None] + waves[..., 1, None, None] * y[:, None, None] + phase[..., None, None]
        return (0.5 + 0.11 * a.sin().sum(2) / 24 ** 0.5 * 2).clamp(0, 1)
    X1 = rays(K, H, W, (H, W)) * depth
    d = torch.einsum('bji,bjhw->bihw', R, rays(K, H, W, (H, W)))                      # rays of photo 2 in camera 1
    c = -torch.einsum('bji,bj->bi', R, t)[:, :, None, None]
    X = c + d * (depth - c[:, 2:]) / d[:, 2:]
    mean, std = torch.tensor(config.MEAN).view(1, 3, 1, 1), torch.tensor(config.STD).view(1, 3, 1, 1)
    im1, im2 = ((texture(x[:, 0], x[:, 1]) - mean) / std for x in (X1, X))
    return {'image1': im1, 'image2': im2, 'clean1': im1, 'clean2': im2, 'K1': K, 'K2': K, 'R': R, 't': t}


@pytest.fixture(scope='module')
def pairs():
    return plane_pairs()


def make(name, seed=0):
    torch.manual_seed(seed)
    arm = jepa.ARMS[name](Encoder(pretrained=False))
    torch.nn.init.normal_(arm.head.weight, std=0.01)                                 # zero head weights would block the decoder
    return arm


@pytest.mark.parametrize('name', list(jepa.ARMS))
def test_step_is_finite_and_ownership_is_clean(name, pairs):
    arm = make(name)
    enc, rest = arm.trainable()
    ids = [id(p) for p in enc + rest]
    assert len(ids) == len(set(ids)) and len(enc) == len(list(arm.encoder.parameters()))
    if hasattr(arm, 'target'):
        assert not any(p.requires_grad for p in arm.target.parameters())
        assert not {id(p) for p in arm.target.parameters()} & set(ids)
    loss, logs = arm.pair_loss(pairs, 0)
    assert loss.ndim == 0 and torch.isfinite(loss) and all(math.isfinite(v) for v in logs.values())
    loss.backward()
    grads = [p.grad for p in enc + rest if p.grad is not None]
    assert all(torch.isfinite(g).all() for g in grads)
    assert sum(float(p.grad.abs().sum()) for p in enc if p.grad is not None) > 0
    decoder = sum(float(p.grad.abs().sum()) for p in arm.decoder.parameters() if p.grad is not None)
    assert (decoder > 0) == (name in ('latent_warp', 'photo_warp', 'jepa_render'))
    if hasattr(arm, 'target'):
        assert all(p.grad is None for p in arm.target.parameters())
        assert 'tgt_std' in logs
    batch = {'image': pairs['image1'], 'depth': torch.full((3, H, W), Z), 'valid': torch.ones(3, H, W, dtype=torch.bool), 'K': pairs['K1']}
    assert arm.predict(batch).shape == (3, H, W)
    assert type(arm).supervised_loss is DenseDepth.supervised_loss and type(arm).predict is DenseDepth.predict
    arm.after_step(0)


def test_weight_multiplies_the_loss(pairs):
    torch.manual_seed(0)
    enc = Encoder(pretrained=False)
    for name in ('photo_warp', 'jepa_motion'):
        torch.manual_seed(1)
        a = jepa.ARMS[name](copy.deepcopy(enc), weight=1.0)
        b = copy.deepcopy(a)
        b.weight = 0.25
        assert torch.allclose(a.pair_loss(pairs, 0)[0] * 0.25, b.pair_loss(pairs, 0)[0])


def test_direction_arm_ignores_length_and_metric_arm_does_not(pairs):
    longer = {**pairs, 't': pairs['t'] * 3.7}
    for name, same in (('jepa_dir', True), ('jepa_motion', False)):
        a = make(name)
        b = copy.deepcopy(a)
        close = torch.allclose(a.pair_loss(pairs, 0)[0], b.pair_loss(longer, 0)[0], atol=1e-5)
        assert close == same
    torch.manual_seed(0)
    enc = Encoder(pretrained=False)
    torch.manual_seed(5)
    a = jepa.JepaMotion(copy.deepcopy(enc))
    torch.manual_seed(5)
    b = jepa.JepaDir(copy.deepcopy(enc))
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    metre = {**pairs, 't': jepa._unit(pairs['t'])}                                    # at |t| = 1 m the two arms are the same function
    assert torch.allclose(a.pair_loss(metre, 0)[0], b.pair_loss(metre, 0)[0], atol=1e-5)


def test_photometric_loss_is_lowest_at_the_true_depth(pairs):
    arm = make('photo_warp')
    scales = [0.5, 0.7, 0.85, 0.95, 1.0, 1.05, 1.18, 1.4, 2.0]
    losses = [float(arm.photometric(torch.full((3, H, W), Z * s), pairs)[0]) for s in scales]
    assert min(range(len(scales)), key=losses.__getitem__) == scales.index(1.0), losses
    z = torch.full((3, H, W), Z * 1.04).requires_grad_()
    arm.photometric(z, pairs)[0].backward()
    assert z.grad.sum() > 0                                                          # too far: descending makes it nearer


def test_edge_sampling_matches_border_padding():
    m, at = torch.rand(2, 4, 15, 20), torch.rand(2, 30, 40, 2) * 4 - 2
    a = at.clone().requires_grad_()
    b = at.clone().requires_grad_()
    x = jepa._sample(m, a)
    y = F.grid_sample(m, b, mode='bilinear', padding_mode='border', align_corners=False)
    assert torch.allclose(x, y, atol=1e-5)
    x.square().sum().backward()
    y.square().sum().backward()
    assert torch.allclose(a.grad, b.grad, atol=1e-3)


class _Pixels(torch.nn.Module):
    """Stand-in encoder whose features are the photo's own patch colours at several offsets: they really move with the scene."""
    patch, dim = 14, 12

    def forward(self, images, patch_mask=None):
        x = F.avg_pool2d(images, 7)
        x = F.pixel_unshuffle(x, 2)
        return {'layers': [x.flatten(2).transpose(1, 2)] * 4, 'cls': None, 'grid': x.shape[-2:]}


@pytest.mark.parametrize('name', ['latent_warp', 'jepa_render'])
def test_feature_arms_prefer_the_true_depth(name, pairs):
    torch.manual_seed(0)
    arm = jepa.ARMS[name](_Pixels())
    losses = {}
    for s in (0.5, 0.7, 1.0, 1.4, 2.0):
        arm.depth_from = lambda enc, size, s=s: torch.full((3, *size), Z * s)
        arm.target.started.fill_(False)
        losses[s] = arm.pair_loss(pairs, 0)[1]['pair']
    assert min(losses, key=losses.get) == 1.0, losses


def test_useful_ignores_length_and_drops_epipole_and_unseen_patches():
    p = plane_pairs(1, same_t=[0.0, 0.0, 0.4])
    p['R'] = torch.eye(3)[None]
    w = jepa.useful(p, (15, 20), (H, W)).reshape(15, 20)
    assert w[7, 9:11].max() < 0.1 < w[2:13, 3:17].max()                              # forward motion: the centre does not move
    assert torch.allclose(w, jepa.useful({**p, 't': p['t'] * 5}, (15, 20), (H, W)).reshape(15, 20), atol=1e-5)
    p['R'], p['t'] = _rot(0.4)[None], torch.tensor([[0.3, 0.0, 0.0]])
    w = jepa.useful(p, (15, 20), (H, W)).reshape(15, 20)
    assert (w[:, 0].max() == 0) != (w[:, -1].max() == 0)                             # one side has turned out of photo 1


def test_mask_blocks_hide_a_sensible_share():
    share = jepa.JepaMask.blocks(200, (15, 20), 'cpu').float().mean(1)
    assert 0.15 <= share.min() and share.max() <= 0.8 and 0.4 < share.mean() < 0.65


def test_motion_spread_tells_guessable_lengths_from_free_ones():
    g = torch.Generator().manual_seed(0)
    way = jepa._unit(torch.randn(400, 3, generator=g))
    eye = torch.eye(3).expand(400, 3, 3)
    free = jepa.motion_spread(way * torch.exp(torch.randn(400, 1, generator=g) * 0.5), eye)
    tied = jepa.motion_spread(way * torch.exp(way[:, :1]), eye)
    assert free['length_r2'] < 0.1 and tied['length_r2'] > 0.8 and free['ln_t_std'] > 0.4


def test_action_gap_reports_and_leaves_state_alone(pairs):
    for name in ('jepa_motion', 'jepa_dir', 'jepa_which_motion', 'jepa_render'):
        arm = make(name)
        arm.pair_loss(pairs, 0)
        before = {k: v.clone() for k, v in arm.state_dict().items()}
        gap = arm.action_gap(pairs)
        assert {'true', 'shuffled', 'double_t', 'copy', 'near_best', 'far_best', 'ln_t_std'} <= set(gap)
        assert all(torch.equal(v, before[k]) for k, v in arm.state_dict().items())
        if name == 'jepa_dir':
            assert abs(gap['true'] - gap['double_t']) < 1e-5 and math.isnan(gap['near_best'])


def _two_depths(use_scene_depth):
    """Scene: left half near (1.5 m), right half far (6 m).  The stand-in prediction is exact when it is told Z / Z_used times t."""
    arm = make('jepa_motion')
    near = torch.zeros(15, 20, dtype=torch.bool)
    near[:, :10] = True
    z = torch.where(near, 1.5, 6.0).flatten()
    arm.depth_from = lambda enc, size: torch.where(torch.arange(size[1]) < size[1] // 2, 1.5, 6.0).expand(len(enc['cls']), *size)
    p = plane_pairs(3, same_t=[0.3, 0.0, 0.0])
    p['R'] = torch.eye(3).expand(3, 3, 3)
    y = arm.target.normalise(arm.target(p['image2']))

    def imagine(enc, pairs, R, t):
        s = t.norm(dim=-1)[:, None] / 0.3
        off = (s * (1.0 if use_scene_depth else z[None] / 3.0)).log()                # 0 when the implied shift t / Z is right
        return y + off[..., None]
    arm.imagine = imagine
    return arm.action_gap(p)


def test_action_gap_exposes_a_predictor_that_assumes_one_depth():
    good, lazy = _two_depths(True), _two_depths(False)
    assert abs(good['near_best'] - 1) < 0.05 and abs(good['far_best'] - 1) < 0.05
    assert lazy['near_best'] > 1.6 and lazy['far_best'] < 0.6
    assert lazy['far_over_near_depth'] == pytest.approx(4, rel=0.05) and lazy['near_over_far_best'] == pytest.approx(4, rel=0.25)


def test_inverse_motion_returns_a_rotation(pairs):
    t, ln, R = make('inverse_motion').estimate(pairs)
    assert t.shape == (3, 3) and torch.allclose(R @ R.transpose(1, 2), torch.eye(3).expand(3, 3, 3), atol=1e-4)
    assert torch.allclose(torch.linalg.det(R), torch.ones(3), atol=1e-4)


# ------------------------------------------------ regressions from the reviews before the first long run
def test_photo_warp_ignores_colour_jitter_of_the_encoder_input(pairs):
    arm = make('photo_warp')
    mean, std = torch.tensor(config.MEAN).view(1, 3, 1, 1), torch.tensor(config.STD).view(1, 3, 1, 1)
    jittered = {**pairs, 'image2': ((pairs['image2'] * std + mean) * 1.2 - mean) / std, 'image1': pairs['image1'] * 0.8}
    z = torch.full((3, H, W), Z)
    assert torch.equal(arm.photometric(z, pairs)[0], arm.photometric(z, jittered)[0])
    seen = []
    arm.encoder.register_forward_pre_hook(lambda m, x: seen.append(x[0]))
    arm.pair_loss(jittered, 0)
    assert len(seen) == 1 and seen[0] is jittered['image1']


@pytest.mark.parametrize('k', [1, 2, 5])
def test_photo_warp_needs_a_whole_window(k):
    """A cell that lands outside photo 2 may not get a gradient through the window of a neighbour that lands inside."""
    p = plane_pairs(1, same_t=[0.2, 0.05, 0.0], depth=2.0)
    arm = make('photo_warp')
    arm.pools, arm.smooth = (k,), 0.0
    p['clean2'] = torch.randn_like(p['clean2'])                                      # noise: the warp often wins by chance
    z = torch.full((1, H, W), 2.0).requires_grad_()
    arm.photometric(z, p)[0].backward()
    cells = F.avg_pool2d(z.detach()[:, None], k)[:, 0]
    valid = jepa.reproject(cells, p['K1'], p['K2'], p['R'], p['t'], (H, W))[1]
    grad = F.avg_pool2d(z.grad.abs()[:, None], k)[:, 0]
    assert (~valid).any() and grad[valid].max() > 0 and grad[~valid].max() == 0


def _render(depth, f1, p):
    arm = make('jepa_render')
    torch.nn.init.zeros_(arm.refine[-1].weight), torch.nn.init.zeros_(arm.refine[-1].bias)
    arm.depth_from = lambda enc, size: torch.full((len(p['t']), *size), depth)
    return arm.look({'layers': [f1] * 4, 'grid': (15, 20)}, p, p['R'], p['t'])


def test_render_uses_only_tries_inside_photo_1():
    p = plane_pairs(1, same_t=[0.5, 0.0, 0.0])
    p['R'] = torch.eye(3)[None]
    column = torch.arange(20.0).repeat(15)[None, :, None].expand(1, 300, 64)
    out, seen = _render(0.1, column, p)                                              # the best agreeing tries are the invisible ones
    bins = torch.linspace(math.log(0.3), math.log(12.0), 32).exp()
    u = 14 * (torch.arange(20) + 0.5)[:, None] - 230 * 0.5 / bins[None]              # (columns, tries)
    inside = u >= 0
    score = -2 * (torch.sqrt(1 + ((bins / 0.1).log() / 0.2) ** 2) - 1)
    for c in range(20):
        assert bool(seen[0, 140 + c]) == bool(inside[c].any())
        if inside[c].any():
            want = (score[inside[c]].softmax(0) * (u[c, inside[c]] / 14 - 0.5).clamp(0, 19)).sum()
            assert float(out[0, 140 + c, 0]) == pytest.approx(float(want), abs=1e-3)
        else:
            assert out[0, 140 + c].abs().max() == 0
    assert not inside[0].any() and inside[1:].any()


def test_render_without_any_visible_try_is_silent_and_finite(pairs):
    arm = make('jepa_render')
    away = {**pairs, 'R': _rot(math.pi).expand(3, 3, 3)}                             # camera 2 looks the other way
    loss, logs = arm.pair_loss(away, 0)
    loss.backward()
    assert float(loss) == 0 and logs['useful'] == 0 and logs['skill'] == 0
    assert all(torch.isfinite(q.grad).all() for q in arm.parameters() if q.grad is not None)


def test_action_gap_compares_on_common_support(pairs):
    arm = make('jepa_motion')
    y = arm.target.normalise(arm.target(pairs['image2']))
    left = (torch.arange(300) % 20 < 10).float()
    length = pairs['t'].norm(dim=-1)

    def look(enc, p, R, t):                                                          # wrong on the left, which 2 t cannot see
        long = t.norm(dim=-1) > 1.9 * length
        return y + left[None, :, None], 1 - left[None] * long[:, None].float()
    arm.look = look
    gap = arm.action_gap(pairs)
    assert gap['true'] < 1e-6 and gap['double_t'] < 1e-6 and gap['near'] < 1e-6 and 0 < gap['support'] < 1
    arm.look = lambda enc, p, R, t: (y, torch.zeros(3, 300))
    assert math.isnan(arm.action_gap(pairs)['true'])


def test_latent_warp_gains_nothing_from_losing_points(pairs):
    arm = make('latent_warp')
    still = torch.tensor([[[0.2, 0.3]]])

    def loss_with(valid):
        def compare(f1, y2, depth, p, t):
            if not t.any():
                return still, torch.ones(1, 1, 2)
            return torch.tensor([[[0.1, 0.9]]], requires_grad=True), torch.tensor([[valid]])
        arm.compare = compare
        return arm.pair_loss(pairs, 0)
    inside, out, none = (loss_with(v) for v in ([1.0, 1.0], [1.0, 0.0], [0.0, 0.0]))
    assert out[1]['pair'] >= inside[1]['pair'] - 1e-6 and none[1]['pair'] >= inside[1]['pair'] - 1e-6
    assert inside[1]['warp_err'] == pytest.approx(0.5) and inside[1]['no_parallax'] == pytest.approx(0.25)
    assert out[1]['warp_err'] == pytest.approx(0.1) and out[1]['no_parallax'] == pytest.approx(0.2)      # the same single point
    assert math.isnan(none[1]['warp_err']) and math.isnan(none[1]['no_parallax'])


def test_latent_warp_with_nothing_in_frame_is_not_perfect(pairs):
    torch.manual_seed(0)
    arm = jepa.LatentWarp(_Pixels())
    logs = {}
    for z in (Z, 0.02):
        arm.depth_from = lambda enc, size, z=z: torch.full((3, *size), z)
        arm.target.started.fill_(False)
        logs[z] = arm.pair_loss(pairs, 0)[1]
    assert logs[0.02]['warp_valid'] < 0.01 and logs[0.02]['pair'] > logs[Z]['pair'] > 0


@pytest.mark.parametrize('name', ['jepa_motion', 'jepa_which_motion', 'jepa_render', 'latent_warp'])
def test_a_batch_is_not_normalised_with_its_own_statistics(name):
    old, new = plane_pairs(4, seed=1), plane_pairs(4, seed=2)
    a = make(name)
    a.pair_loss(old, 0)
    b = copy.deepcopy(a)
    other = {**new, 'image2': torch.cat([new['image2'][:2], new['image2'][2:] * 3 + 1])}      # only the last two targets differ
    seen = {}
    for key, arm, p in (('a', a, new), ('b', b, other)):
        inner = arm.target.normalise
        arm.target.normalise = lambda x, inner=inner, key=key: seen.setdefault(key, []).append(inner(x)) or seen[key][-1]
        arm.pair_loss(p, 1)
    assert len(seen['a']) == len(seen['b']) == (2 if name in ('jepa_render', 'latent_warp') else 1)
    assert all(torch.allclose(x[:2], y[:2], atol=1e-5) for x, y in zip(seen['a'], seen['b']))
    assert not torch.allclose(a.target.mean, b.target.mean, atol=1e-5)               # but the next batch does see them


def test_motion_and_direction_arms_keep_the_same_statistics():
    a, b = make('jepa_motion'), make('jepa_dir')
    for step in range(3):
        p = plane_pairs(3, seed=step)
        la, lb = a.pair_loss(p, step)[1], b.pair_loss(p, step)[1]
        assert la['tgt_std'] == lb['tgt_std'] and la['useful'] == lb['useful']
    assert all(torch.equal(x, y) for x, y in zip(a.target.state_dict().values(), b.target.state_dict().values()))
