"""detail12 with MoGe-2's shape supervision added on top of its own loss.

reference_simple (MoGe-2's network, our simple loss) scores 0.239 against 0.217 for the same network trained with
MoGe-2's loss: much of that model's lead is its supervision.  Here our design keeps detail12's network and adds MoGe-2's
global, patch and edge terms, called as moge_s.py calls them, times `weight`.

The terms judge shape only: the predicted relative depth exp(field - mean) is unprojected with the labelled camera, so
a wrong focal estimate cannot bend a right shape and they send no gradient to the camera (training only; inference never
sees K).  MoGe-2's normal term is left out: it trains a separate head there, and applied to normals of our points it
pulls harder than the global term (measured before the runs).  Detail12Moge5Split also separates size from shape in our
own terms, so that a wrong size cannot cancel the shape signal.

    python -m research_reset.match.variants_moge --run NAME --model detail12_moge ...
"""
from __future__ import annotations

import numpy as np
import torch

from research_reset.match import candidates as c, moge_s, variants, variants_loss, variants_twelve

losses, utils3d = moge_s.losses, moge_s.utils3d


def shape_terms(q, depth, valid, K, sharp, normals=False):
    """MoGe-2's per-image terms for a B x H x W relative depth q, on every STRIDE-th pixel.

    Returns the weighted terms, each averaged over the images with 32 or more labelled pixels."""
    at = slice(moge_s.STRIDE // 2, None, moge_s.STRIDE)
    h, w = depth.shape[-2:]
    K_n = K.float() * K.new_tensor([1 / w, 1 / h, 1.0]).float()[:, None]
    q, depth, valid = q[:, at, at].float(), depth[:, at, at].float(), valid[:, at, at]
    gt = utils3d.pt.depth_map_to_point_map(torch.where(valid, depth, float('nan')), intrinsics=K_n)
    mask = torch.isfinite(gt).all(dim=-1)
    gt = torch.where(mask[..., None], gt, 1)
    pred = utils3d.pt.depth_map_to_point_map(q, intrinsics=K_n)
    focal = 1 / (1 / K_n[..., 0, 0] ** 2 + 1 / K_n[..., 1, 1] ** 2) ** 0.5

    sums, seen = {'global': q.sum() * 0}, 0
    for i, rendered in enumerate(sharp.tolist()):
        if int(mask[i].sum()) < 32:
            continue
        terms = {}
        terms['global'], _, scale, _ = losses.affine_invariant_global_loss(pred[i], gt[i], mask[i], align_resolution=48)
        weights = {'global': 1.0}
        for name in moge_s.LEVELS['A' if rendered else 'C']:
            terms[name], _ = losses.affine_invariant_local_loss(pred[i], gt[i], mask[i], focal[i], scale.detach(),
                                                                **moge_s.PATCHES[name])
            weights[name] = 1.0
        if rendered:
            terms['edge3d'], _ = losses.edge_loss(pred[i], gt[i], mask[i])
            weights['edge3d'] = 1.0
        if rendered and normals:
            target, ok = utils3d.np.depth_map_to_normal_map(depth[i].cpu().numpy(), intrinsics=K_n[i].cpu().numpy(),
                                                            mask=mask[i].cpu().numpy(), edge_threshold=88)
            target = torch.from_numpy(np.where(ok[..., None], target, np.nan).astype(np.float32)).to(q.device)
            normal, _ = utils3d.pt.point_map_to_normal_map(pred[i], mask[i])
            terms['normal'], _ = losses.normal_map_loss(normal, target)
            weights['normal'] = 0.1
        seen += 1
        for k, v in terms.items():
            sums[k] = sums.get(k, 0) + weights[k] * v
    return {k: v / max(seen, 1) for k, v in sums.items()}


class Detail12Moge(variants_loss.DetailGlobal, variants.Detail12):
    name = 'detail12_moge'
    weight, split, relative = 1.0, False, False

    def parts(self, batch):
        """Our own terms and MoGe-2's, both unsummed, with the log-depth field they pull on."""
        image, K = batch['image'], batch['K']
        depth, valid = variants_loss._labels(batch)
        field, estimate, _ = self(image)
        ours = variants_loss._simple(batch, depth, valid, estimate, self._log_z(image, field, estimate),
                                     self._log_z(image, field, K))
        ours = {'camera': .4 * ours['camera'], 'edge': .5 * ours['edge'], 'metric': ours['metric'],
                'calibrated': .5 * ours['calibrated']}
        if self.split:
            # `level` is what log(focal / width) must be for the field's present shape to have the right size.  The size
            # terms reach the scene output through (scene - scene.detach()), which is zero in value.
            log_gt, scene = depth.log(), field.mean((-2, -1))
            with torch.no_grad():
                rest = torch.where(valid, log_gt - field, float('nan')).flatten(1)
                level = torch.nan_to_num(rest.nanmedian(1).values)
            zero = scene - scene.detach()
            counted = (valid.flatten(1).sum(1) >= 32).float()
            size = lambda cam: (c._robust(zero + (cam[:, 0, 0].float().clamp_min(1e-4) / image.shape[-1]).log() - level)
                                * counted).sum() / counted.sum().clamp_min(1)
            del ours['metric'], ours['calibrated']
            ours['shape'] = .5 * c._masked(c._robust(field + level[:, None, None] - log_gt), valid)
            ours['size'] = size(estimate)
            ours['size_known'] = .5 * size(K)
        if self.relative:
            # The score is |predicted / true - 1|, which charges "too big" more than "too small"; the log error charges
            # them alike.  On the one number that sets the size, the mean of the field, swap the metric term's log
            # gradient for the score's: `u` moves only with that mean, and its robust log part cancels the metric one.
            scene, log_gt = field.mean((-2, -1)), depth.log()
            u = self._log_z(image, field, estimate).detach() + (scene - scene.detach())[:, None, None]
            ours['rel_size'] = c._masked((u.clamp(-9, 9).exp() / depth - 1).abs() - c._robust(u - log_gt), valid)
        q = (field - field.mean((-2, -1), keepdim=True)).clamp(-7, 7).exp()
        return ours, shape_terms(q, depth, valid, K, batch['sharp'].bool()), field

    def loss(self, batch, step):
        ours, moge, _ = self.parts(batch)
        total = sum(ours.values()) + self.weight * sum(moge.values())
        logs = {k: float(v.detach()) for k, v in ours.items()}
        logs.update({'m_' + k: float(v.detach()) for k, v in moge.items()}, loss=float(total.detach()))
        return total, logs


class Detail12Moge5(Detail12Moge):
    """The shape terms weighted up, nearer MoGe-2's balance of shape against absolute size."""
    name = 'detail12_moge5'
    weight = 5.0


class Detail12Moge5Split(Detail12Moge5):
    name = 'detail12_moge5_split'
    split = True


class Detail12Moge5Rel(Detail12Moge5):
    name = 'detail12_moge5_rel'
    relative = True


class Detail12Moge5Blur(variants_twelve.Soft, Detail12Moge5):
    name = 'detail12_moge5_blur'


class MoGeSBlur(variants_twelve.Soft, moge_s.MoGeS):
    """The MoGe-2 copy given the same blurred training photos, so that the comparison stays level."""

    name = 'moge_s_blur'


BUILDERS = {cls.name: cls for cls in (Detail12Moge, Detail12Moge5, Detail12Moge5Split, Detail12Moge5Rel,
                                      Detail12Moge5Blur, MoGeSBlur)}


if __name__ == '__main__':
    from research_reset.match import train

    variants.BUILD.update(BUILDERS)
    raise SystemExit(train.main())
