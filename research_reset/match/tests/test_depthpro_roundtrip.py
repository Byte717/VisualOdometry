"""The Depth Pro copy's canonical inverse depth, focal conversion and read-out agree with each other (audit test 1, no weights).

The network is replaced by an oracle that returns the exact canonical inverse depth C = fx / (W z) at network resolution and the true
horizontal field of view, so that what is tested is the code around the network: the loss target, the resize, the conversion with
the camera given and with the field of view, and the loss itself.
"""
import math

import torch

try:
    import pytest
except ImportError:                                      # the 4080 has no pytest: it runs this file as a script
    pytest = None
if pytest is not None:
    pytest.importorskip("timm")                          # not in the Mac environment

from research_reset.match import depthpro_s  # noqa: E402
from research_reset.match.depthpro_s import _resize  # noqa: E402

H, W = 96, 128
FX, FY = 110.0, 95.0                                    # fx != fy on purpose; Depth Pro's conversion uses the horizontal one


def scene(batch=2):
    y, x = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing='ij')
    z = 2.0 + 1.5 * torch.sin(2.0 * x) * torch.cos(1.5 * y) + 0.5 * y                 # smooth, between about 0.5 and 4 m
    depth = torch.stack([z * (1 + 0.2 * i) for i in range(batch)])
    K = torch.tensor([[FX, 0, (W - 1) / 2], [0, FY, (H - 1) / 2], [0, 0, 1.0]]).repeat(batch, 1, 1)
    return depth, K


def oracle(model, depth, K):
    side = model.net.img_size
    fx = K[:, 0, 0]
    canonical = (fx / W)[:, None, None] / depth                                      # the loss's target, at full resolution
    small = _resize(canonical[:, None], (side, side))
    angle = torch.rad2deg(2 * torch.atan(0.5 * W / fx))
    model.forward = lambda image: (small, angle)


def test_oracle_round_trip_through_the_field_of_view_and_through_the_given_camera():
    model = depthpro_s.depthpro_s_one().eval()
    depth, K = scene()
    oracle(model, depth, K)
    image = torch.rand(depth.shape[0], 3, H, W)
    by_fov = model.predict(image)["depth"]
    by_camera = model.predict(image, K=K)["depth"]
    assert (by_fov - depth).abs().div(depth).max() < 0.01                            # resize down to the network's grid and back
    assert (by_fov - by_camera).abs().div(depth).max() < 1e-4                         # estimated and given focal agree for the true angle


def test_a_wrong_focal_resizes_the_whole_picture_by_the_same_ratio():
    model = depthpro_s.depthpro_s_one().eval()
    depth, K = scene(1)
    oracle(model, depth, K)
    image = torch.rand(1, 3, H, W)
    right = model.predict(image, K=K)["depth"]
    wrong = K.clone()
    wrong[:, 0, 0] *= 1.1                                                            # 10 % too long a focal length
    ratio = model.predict(image, K=wrong)["depth"] / right
    assert torch.allclose(ratio, torch.full_like(ratio, 1.1), rtol=1e-4)               # depth = fx / (W C): a focal 10 % too long makes every depth 10 % too long


def test_the_loss_is_near_zero_for_the_oracle_and_its_target_is_the_canonical_map():
    model = depthpro_s.depthpro_s_one().eval()
    depth, K = scene()
    oracle(model, depth, K)
    batch = {'image': torch.rand(depth.shape[0], 3, H, W), 'depth': depth, 'valid': torch.ones_like(depth, dtype=torch.bool),
             'K': K, 'sharp': torch.zeros(depth.shape[0], dtype=torch.bool)}
    total, terms = model.loss(batch, 0)
    canonical = (K[0, 0, 0] / W / depth[0]).mean().item()
    assert terms['fov'] < 1e-10
    assert terms['canonical_mae'] < 0.02 * canonical                                  # the resize alone costs under 2 % of the target's mean
    assert math.isfinite(total.item())


if __name__ == '__main__':                               # no pytest on the 4080: run every test_ function
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok', name)
