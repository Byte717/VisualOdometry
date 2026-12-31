"""How many of MoGe's local patches have the 32 points the loss requires, on the training photos as our code feeds them."""
import math
import sys

import numpy as np
import torch

sys.path.insert(0, 'DepthModelMax_Research/.scratch/size_20261229')
import size_env as E  # noqa: E402
from research_reset.match import moge_s, variants_moge  # noqa: E402

lf, utils3d = variants_moge.losses, variants_moge.utils3d
rows = E.data.rows('hypersim', 'train')[::40][:24]
at = slice(moge_s.STRIDE // 2, None, moge_s.STRIDE)
found = {name: [] for name in moge_s.LEVELS['A']}
torch.manual_seed(0)
for row in rows:
    _, depth, K = E.data.load(row)
    d = torch.from_numpy(depth)[at, at]
    valid = (d >= E.data.MIN_DEPTH) & (d <= E.data.MAX_DEPTH)
    Kn = torch.from_numpy(K) * torch.tensor([1 / 640, 1 / 480, 1.0])[:, None]
    gt = utils3d.pt.depth_map_to_point_map(torch.where(valid, d, float('nan')), intrinsics=Kn)
    mask = torch.isfinite(gt).all(dim=-1)
    gt = torch.where(mask[..., None], gt, 1)[None]
    mask = mask[None]
    focal = (1 / (1 / Kn[0, 0] ** 2 + 1 / Kn[1, 1] ** 2) ** 0.5).reshape(1)
    height, width = d.shape
    for name in moge_s.LEVELS['A']:
        level, n = moge_s.PATCHES[name]['level'], moge_s.PATCHES[name]['num_patches']
        r2 = math.ceil(0.5 / level * (height ** 2 + width ** 2) ** 0.5)
        r3 = 0.5 / level / focal[:, None, None] * gt[..., 2]
        weight = lf.compute_anchor_sampling_weight(gt, mask, r2, r3, num_test=64)
        where = torch.where(mask)
        pick = torch.multinomial(weight[where], n, replacement=True)
        b, ai, aj = [ix[pick] for ix in where]
        pi, pj = torch.meshgrid(torch.arange(-r2, r2 + 1), torch.arange(-r2, r2 + 1), indexing='ij')
        pi, pj = pi + ai[:, None, None], pj + aj[:, None, None]
        inside = (pi >= 0) & (pi < height) & (pj >= 0) & (pj < width)
        pi, pj = pi.clamp(0, height - 1), pj.clamp(0, width - 1)
        anchor = gt[b, ai, aj]
        radius = 0.5 / level / focal[b] * anchor[:, 2]
        near = (gt[b[:, None, None], pi, pj] - anchor[:, None, None, :]).norm(dim=-1) <= radius[:, None, None]
        count = (inside & mask[b[:, None, None], pi, pj] & near).sum((-2, -1)).float()
        found[name].append((float((count >= 32).float().mean()), float(count.median()), float((count >= 8).float().mean())))
print('%d rendered training photos, loss grid %dx%d' % (len(rows), height, width))
for name, v in found.items():
    keep, median, keep8 = np.mean(v, axis=0)
    print('%-9s level %-3d patches that count: %5.1f %%   median points per patch %.0f   (would count with a floor of 8: %.1f %%)'
          % (name, moge_s.PATCHES[name]['level'], 100 * keep, median, 100 * keep8))
