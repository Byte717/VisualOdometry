import torch

from research_reset.jepa_r2 import data
from research_reset.jepa_r2.arms import registry
from research_reset.jepa_r2.arms.arms_round2 import perturb_motion


def test_shuffle_borrows_another_pose_and_keeps_the_photos():
    t = torch.arange(12.).view(4, 3) + 1
    R = torch.eye(3).repeat(4, 1, 1)
    pairs = {'R': R, 't': t, 'image1': torch.zeros(4, 3, 2, 2)}
    out = perturb_motion(pairs, 'shuffle')
    assert torch.equal(out['t'], t.roll(1, 0)) and not (out['t'] == t).all(1).any()
    assert out['image1'] is pairs['image1'] and torch.equal(pairs['t'], t)


def test_restricted_sampler_uses_only_the_labelled_visits():
    arms = registry()
    assert arms['photo_warp_12'].pair_split == 'train_scarce'
    scarce = {r['group'] for r in data.rows_of('train_scarce')}
    sampler = data.PairSampler(16, 0, 'train_scarce')
    used = {sampler.rows[i]['group'] for step in range(200) for pair in sampler.choose(step)[0] for i in pair}
    assert used == scarce and len(scarce) == 12
