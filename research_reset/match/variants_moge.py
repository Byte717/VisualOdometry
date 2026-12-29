"""detail12 with MoGe-2's shape supervision added on top of its own loss.

reference_simple (MoGe-2's network, our simple loss) loses 0.022 of the 0.239 it then scores against the same network
trained with MoGe-2's loss: much of that model's lead is its supervision.  Here our design keeps its own terms, which
anchor absolute depth (our readout has no shift to recover), and adds MoGe-2's global, patch, edge and normal terms,
called as moge_s.py calls them, times `weight`.

The terms judge shape only: the predicted relative depth exp(field - mean) is unprojected with the labelled camera, so
they send no gradient to the camera estimate (training only; inference never sees K).  Normals come from the point map,
so the network is detail12's, weight for weight.

    python -m research_reset.match.variants_moge --run NAME --model detail12_moge ...
"""
from __future__ import annotations

import numpy as np
import torch

from research_reset.match import moge_s, variants, variants_loss

losses, utils3d = moge_s.losses, moge_s.utils3d


def shape_terms(q, depth, valid, K, sharp):
    """MoGe-2's per-image terms for a B x H x W relative depth q, on every STRIDE-th pixel; returns (mean, logs)."""
    at = slice(moge_s.STRIDE // 2, None, moge_s.STRIDE)
    h, w = depth.shape[-2:]
    K_n = K.float() * K.new_tensor([1 / w, 1 / h, 1.0]).float()[:, None]
    q, depth, valid = q[:, at, at].float(), depth[:, at, at].float(), valid[:, at, at]
    gt = utils3d.pt.depth_map_to_point_map(torch.where(valid, depth, float('nan')), intrinsics=K_n)
    mask = torch.isfinite(gt).all(dim=-1)
    gt = torch.where(mask[..., None], gt, 1)
    pred = utils3d.pt.depth_map_to_point_map(q, intrinsics=K_n)
    focal = 1 / (1 / K_n[..., 0, 0] ** 2 + 1 / K_n[..., 1, 1] ** 2) ** 0.5

    total, seen, logs = q.sum() * 0, 0, {}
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
            target, ok = utils3d.np.depth_map_to_normal_map(depth[i].cpu().numpy(), intrinsics=K_n[i].cpu().numpy(),
                                                            mask=mask[i].cpu().numpy(), edge_threshold=88)
            target = torch.from_numpy(np.where(ok[..., None], target, np.nan).astype(np.float32)).to(q.device)
            normal, _ = utils3d.pt.point_map_to_normal_map(pred[i], mask[i])
            terms['normal'], _ = losses.normal_map_loss(normal, target)
            weights['normal'] = 0.1
        total = total + sum(weights[k] * terms[k] for k in terms)
        seen += 1
        for k, v in terms.items():
            logs[k] = logs.get(k, 0) + v.detach()
    return total / max(seen, 1), {k: float(v) / max(seen, 1) for k, v in logs.items()}


class Detail12Moge(variants_loss.DetailGlobal, variants.Detail12):
    name = 'detail12_moge'
    weight = 1.0

    def loss(self, batch, step):
        image, K = batch['image'], batch['K']
        depth, valid = variants_loss._labels(batch)
        field, estimate, _ = self(image)
        terms = variants_loss._simple(batch, depth, valid, estimate, self._log_z(image, field, estimate),
                                      self._log_z(image, field, K))
        total, logs = variants_loss._finish(terms)
        q = (field - field.mean((-2, -1), keepdim=True)).clamp(-7, 7).exp()
        shape, shape_logs = shape_terms(q, depth, valid, K, batch['sharp'].bool())
        total = total + self.weight * shape
        logs.update(shape_logs, shape=float(shape.detach()), loss=float(total.detach()))
        return total, logs


class Detail12Moge5(Detail12Moge):
    """The shape terms weighted up, nearer MoGe-2's balance of shape against absolute size."""
    name = 'detail12_moge5'
    weight = 5.0


BUILDERS = {cls.name: cls for cls in (Detail12Moge, Detail12Moge5)}


if __name__ == '__main__':
    from research_reset.match import train

    variants.BUILD.update(BUILDERS)
    raise SystemExit(train.main())
