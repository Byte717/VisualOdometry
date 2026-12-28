"""Scores. Per photo over valid pixels with depth in [MIN_DEPTH, MAX_DEPTH]; a split's score is the mean over groups (places) of
the mean over its photos.  absrel / d1 use the raw metric prediction.  absrel_oracle rescales each prediction by the median of
truth / prediction (a diagnostic that isolates shape; never available at deployment).  size = |median ln(pred / truth)|."""
from __future__ import annotations

import collections
import csv
from pathlib import Path

import torch

from research_reset.jepa_r2 import config

METRICS = ('absrel', 'd1', 'size', 'absrel_oracle')


def image_metrics(pred: torch.Tensor, depth: torch.Tensor, valid: torch.Tensor):
    """(H, W) tensors on CPU -> dict, or None when fewer than 100 scoreable pixels."""
    m = valid & (depth >= config.MIN_DEPTH) & (depth <= config.MAX_DEPTH)
    if int(m.sum()) < 100:
        return None
    p, d = pred[m].double(), depth[m].double()
    if not torch.isfinite(p).all() or (p <= 0).any():
        return {'absrel': float('nan'), 'd1': float('nan'), 'size': float('nan'), 'absrel_oracle': float('nan')}
    ratio = torch.maximum(p / d, d / p)
    s = torch.median(d / p)
    return {'absrel': float(((p - d).abs() / d).mean()), 'd1': float((ratio < 1.25).double().mean()),
            'size': float(torch.median(torch.log(p / d)).abs()), 'absrel_oracle': float(((p * s - d).abs() / d).mean())}


@torch.no_grad()
def evaluate(arm, batches, device):
    """Returns (per-photo rows, summary)."""
    was_training = arm.training
    arm.eval()
    rows, skipped = [], 0
    for batch in batches:
        ids, groups = batch.pop('id'), batch.pop('group')
        tensors = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
        visible = {'image': tensors['image']}
        if arm.protocol == 'K':
            visible['K'] = tensors['K']                       # a U arm is never handed the camera or the truth
        pred = arm.predict(visible).float().cpu()
        for i, (sid, group) in enumerate(zip(ids, groups)):
            m = image_metrics(pred[i], batch['depth'][i], batch['valid'][i])
            if m is None:
                skipped += 1
            else:
                rows.append({'id': sid, 'group': group, **m})
    arm.train(was_training)
    if not rows:
        raise RuntimeError(f'no photo could be scored ({skipped} skipped)')
    by_group = collections.defaultdict(list)
    for r in rows:
        by_group[r['group']].append(r)
    summary = {k: sum(sum(r[k] for r in g) / len(g) for g in by_group.values()) / len(by_group) for k in METRICS}
    summary.update(photos=len(rows), groups=len(by_group), skipped=skipped, failed=sum(r['absrel'] != r['absrel'] for r in rows), protocol=arm.protocol)
    return rows, summary


def write_rows(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'group', *METRICS])
        w.writeheader()
        w.writerows(rows)
