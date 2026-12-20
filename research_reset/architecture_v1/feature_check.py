"""Direct test of complementary spatial evidence, no depth fitting or prediction alignment."""
from __future__ import annotations

import json
import resource
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

from .branches import load_encoder, tiled
from .local import code_identity, ma
from .scenes import render


def ap(label, score):
    """Threshold AP with tied scores grouped."""
    order = np.argsort(-score, kind='stable')
    t = label[order].cumsum()
    end = np.r_[score[order][1:] != score[order][:-1], True]
    # At each positive, take precision after the LAST sample at its threshold.
    last = np.flatnonzero(end)
    indices = last[np.searchsorted(last, np.flatnonzero(label[order]))]
    return float(np.mean(t[indices] / (indices+1)))


def evaluate(depth, features):
    # Nearest pixel to each normalized centre, ties towards the lower-right.
    h, w = next(iter(features.values())).shape[-2:]
    y = ((torch.arange(h)+.5)*depth.shape[-2]/h).long()
    x = ((torch.arange(w)+.5)*depth.shape[-1]/w).long()
    z = depth[0, y[:, None], x].log()

    def pairs(v):
        return torch.cat([part.diff(dim=dim).flatten(-2) for dim in (-2, -1)
                          for part in v.chunk(2, dim=dim)], -1)

    dz = pairs(z)
    mask = dz.isfinite()
    label = (dz[mask].abs() > .1).numpy()
    if not label.any():
        raise ValueError('No positive boundaries')
    metrics = {}
    for name, feat in features.items():
        # Half squared distance between unit vectors = 1 - cosine.
        contrast = pairs(F.normalize(feat.cpu(), dim=1)).square().sum(1)[0] / 2
        metrics[name] = ap(label, contrast[mask].numpy())
    return dict(pairs=int(mask.sum()), positive=int(label.sum()), ap=metrics)


@torch.no_grad()
def main(argc: int, *argv: str) -> int:
    start = time.monotonic()
    torch.manual_seed(51)
    torch.set_num_threads(4)
    print(json.dumps(dict(revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                          code_identity=code_identity(), torch=torch.__version__, device='mps', precision='fp32',
                          weights={k: ma.sha256_file(p) for k, p in ma.CHECKPOINTS.items()})), flush=True)
    encoders = {name: load_encoder(name).to('mps') for name in ('vitb', 'vitl')}
    rows = []
    for i in range(300, 312):
        s = render(i, 672, 896)
        rgb = s['image'].to('mps')
        maps = {}
        for name, encoder in encoders.items():
            maps[name] = F.interpolate(encoder(rgb, 30, 40), scale_factor=2., mode='bilinear', align_corners=False)
            maps[name+'_tile'] = tiled(encoder, rgb, 30, 40)
        row = evaluate(s['depth'], maps)
        rows.append(row)
        mem = torch.mps.driver_allocated_memory()
        print(json.dumps(dict(scene=i, **row, elapsed=time.monotonic()-start, driver_bytes=mem,
                              peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                         allow_nan=False), flush=True)
        if time.monotonic()-start > 180 or mem > 10_000_000_000:
            raise RuntimeError('Resource bound')
    print(json.dumps({k: float(np.mean([r['ap'][k] for r in rows])) for k in maps}), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
