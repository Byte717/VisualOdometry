"""MoGe-2's finest patch loss on every labelled pixel (PREREG stage 14).

Both designs take MoGe-2's shape losses on every second pixel.  At level 64 a patch of that grid holds at most 29 labelled
points on a surface facing the camera and the loss needs 32, so that level all but never counted, in our design and in the
MoGe-2 copy alike.  These two models add it on the full label grid, on rendered photos as upstream does; everything else is
unchanged.  This file lives in
remote/ so that it does not change the code fingerprint of the other runs.

    python -m research_reset.match.remote.fine --run NAME --model detail12_moge5_blur_fine ...   # train.py's arguments
"""
from __future__ import annotations

from research_reset.match import moge_s, variants, variants_loss, variants_moge
from research_reset.match.remote import train_tilt

import torch  # noqa: E402  (after moge_s, which sets up the pinned packages)
import utils3d  # noqa: E402
from moge.train import losses  # noqa: E402

LEVEL = 'patch_64'
AT = slice(moge_s.STRIDE // 2, None, moge_s.STRIDE)


def usable(valid):
    """Images with enough labels on the loss grid, as the other terms count them."""
    return valid[:, AT, AT].flatten(1).sum(1) >= 32


def finest(points, depth, valid, K):
    """Level 64 for one image on full-resolution predicted points (H x W x 3)."""
    h, w = depth.shape
    K_n = K.float() * K.new_tensor([1 / w, 1 / h, 1.0]).float()[:, None]
    gt = utils3d.pt.depth_map_to_point_map(torch.where(valid, depth.float(), float('nan')), intrinsics=K_n)
    mask = torch.isfinite(gt).all(dim=-1)
    gt = torch.where(mask[..., None], gt, 1)
    focal = 1 / (1 / K_n[0, 0] ** 2 + 1 / K_n[1, 1] ** 2) ** 0.5
    # the whole picture's scale, which the patch loss only uses to reject wild local fits
    _, _, scale, _ = losses.affine_invariant_global_loss(points[AT, AT], gt[AT, AT], mask[AT, AT], align_resolution=48)
    loss, _ = losses.affine_invariant_local_loss(points, gt, mask, focal, scale.detach(), **moge_s.PATCHES[LEVEL])
    return loss


class OursFine(variants_moge.Detail12Moge5Blur):
    name = 'detail12_moge5_blur_fine'

    def parts(self, batch):
        ours, moge, field = super().parts(batch)
        depth, valid = variants_loss._labels(batch)
        q = (field - field.mean((-2, -1), keepdim=True)).clamp(-7, 7).exp()
        h, w = depth.shape[-2:]
        K = batch['K'].float()
        K_n = K * K.new_tensor([1 / w, 1 / h, 1.0])[:, None]
        counted = usable(valid)
        total = q.sum() * 0
        for i, rendered in enumerate(batch['sharp'].tolist()):
            if rendered and counted[i]:
                points = utils3d.pt.depth_map_to_point_map(q[i].float(), intrinsics=K_n[i])
                total = total + finest(points, depth[i], valid[i], K[i])
        moge[LEVEL] = moge.get(LEVEL, 0) + total / max(int(counted.sum()), 1)
        return ours, moge, field


class CopyFine(variants_moge.MoGeSBlur):
    name = 'moge_s_blur_fine'

    def forward(self, image):
        self._last = super().forward(image)
        return self._last

    def loss(self, batch, step):
        total, logs = super().loss(batch, step)
        points, self._last = self._last['points'], None
        counted = usable(batch['valid'])
        extra = points.sum() * 0
        for i, rendered in enumerate(batch['sharp'].tolist()):
            if rendered and counted[i]:
                extra = extra + finest(points[i], batch['depth'][i], batch['valid'][i], batch['K'][i])
        extra = extra / max(int(counted.sum()), 1)
        value = float(extra.detach())
        return total + extra, {**logs, 'fine_64': value, 'loss': logs['loss'] + value}


BUILDERS = {cls.name: cls for cls in (OursFine, CopyFine)}


def main(argc: int, *argv: str) -> int:
    variants.BUILD.update(BUILDERS)
    return train_tilt.main(argc, *argv)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
