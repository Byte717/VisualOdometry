"""Shared helpers for the size study (inference only; everything written goes to this folder)."""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.dont_write_bytecode = True

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import size_env as E  # noqa: E402
import torch  # noqa: E402

from research_reset.match import candidates as c  # noqa: E402

OURS = {'s0': 'detail12_moge5_blur_all__long', 's1': 'detail12_moge5_blur_all_s1__long', 's2': 'detail12_moge5_blur_all_s2__long'}
COPY = {'c0': 'moge_s_blur_all__long', 'c1': 'moge_s_blur_all_s1__long'}
Q = 200                                                     # quantiles kept of each photo's log(predicted / true)
H, W = 480, 640


def dev(split):
    """Development / benchmark photos as (id, group, image01, depth, K)."""
    for x in E.items(split):
        yield x['id'], x['group'], x['image'].astype(np.float32) / 255, x['depth'], x['K'].astype(np.float32)


def train(source, per_group=None, seed=0):
    rows = E.data.rows(source, 'train')
    if per_group is not None:
        rng, by = np.random.default_rng(seed), {}
        for r in rows:
            by.setdefault(r['group'], []).append(r)
        rows = [r for g in sorted(by) for r in [by[g][i] for i in rng.permutation(len(by[g]))[:per_group]]]
    for r in rows:
        image, depth, K = E.data.load(r)
        yield r['id'], r['group'], image, depth, K


def quant(pred, depth):
    """Q equally weighted quantiles of log(pred / true) over the scored pixels, or None if fewer than 100."""
    m = (depth >= .1) & (depth <= 20)
    if m.sum() < 100:
        return None
    r = np.log(np.maximum(pred[m].astype(np.float64), 1e-9) / depth[m])
    return np.quantile(r, (np.arange(Q) + .5) / Q).astype(np.float32)


def absrel(q, shift=0.):
    """Per-photo AbsRel from the quantiles (photos x Q) after multiplying the prediction by exp(shift), one number or one per photo."""
    return np.abs(np.exp(q + np.reshape(shift, (-1, 1))) - 1).mean(-1)


def tensor(images, device='mps'):
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().to(device)


@torch.no_grad()
def ours_forward(model, x):
    """(field, estimated K, pooled 768, scene 5) of a detail12 model."""
    keep = {}
    hook = model.scene.register_forward_hook(lambda m, i, o: keep.update(pooled=i[0].detach(), scene=o.detach()))
    try:
        field, est, _ = model(x)
    finally:
        hook.remove()
    return field, est, keep['pooled'].float(), keep['scene'].float()


class Clock:
    def __init__(self):
        self.t = time.time()

    def __call__(self, *what):
        print('%6.0fs' % (time.time() - self.t), *what, flush=True)
