"""Data access for representation learning: manifest records, family-balanced sampling, one view -> tensors (fed image, GT pixel samples, intrinsics).

Only train and dev buckets can be requested (`confirm` and `final` raise). Records are the view manifests of the earlier sessions (original views only), so every view
has a cached baseline (T0) at identical GT pixels.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from depthModelMax.v6 import campaign as C, data as D, s2cohort as S2, cache as CA

ALLOWED = ('train', 'dev')
HI = S2.HI
LO = 0.1
SHORT = CA.SHORT


def load_records(buckets=('train',), foundation='A.vitb'):
    assert set(buckets) <= set(ALLOWED), f'buckets {buckets}: confirm/final are locked'
    out, seen = [], set()
    for fn in (f'cache_{foundation}.jsonl', f'cache2_{foundation}.jsonl'):
        p = C.CAMPAIGN / 'manifests' / fn
        for line in p.read_text().splitlines():
            m = json.loads(line)
            if m.get('failed') or m['view'] != 'orig' or m['bucket'] not in buckets or m['view_id'] in seen:
                continue
            seen.add(m['view_id'])
            m['family'] = S2.family_of(m['dataset'], m['camera_id'])
            m['gkey'] = f"{m['dataset']}:{m['group']}"
            out.append(m)
    out.sort(key=lambda m: m['view_id'])
    return out


def split_fit_monitor(recs, frac=0.15, seed=0):
    """Hold a fixed fraction of scene groups (per whole set) out of fitting for training-curve monitoring. Deterministic; groups never straddle the split."""
    groups = sorted({r['gkey'] for r in recs})
    rng = np.random.default_rng(seed)
    mon = set(rng.choice(groups, max(2, int(frac * len(groups))), replace=False))
    return [r for r in recs if r['gkey'] not in mon], [r for r in recs if r['gkey'] in mon]


class BalancedSampler:
    """Family-balanced, then group-balanced, then view-uniform sampling; deterministic in (seed, step, slot)."""

    def __init__(self, recs, seed):
        self.seed = seed
        self.fams = sorted({r['family'] for r in recs})
        self.by = {f: {} for f in self.fams}
        for r in recs:
            self.by[r['family']].setdefault(r['gkey'], []).append(r)

    def draw(self, step, slot):
        rng = np.random.default_rng([self.seed, step, slot])
        f = self.fams[rng.integers(len(self.fams))]
        gs = sorted(self.by[f])
        g = gs[rng.integers(len(gs))]
        v = self.by[f][g]
        return v[rng.integers(len(v))], rng


def fed_tensors(rgb, depth, K, n_pix, rng, lo=LO, hi=100.0, crop=None):
    """rgb (H,W,3) u8, depth (H,W) m (0 invalid), K pixel intrinsics on that grid. Optional crop=(frac) random crop (returns the offset).
    Returns dict: img (3,h,w) fed image (short side 384), pix (N,2) normalised (x,y) in [-1,1] of the GT samples on the image, gt (N), f_true (MoGe focal),
    uv (N,2) MoGe view-plane coordinates, hw_gt, K_gt, crop offset."""
    off = (0, 0)
    if crop is not None:
        rgb, depth, K, off = D.crop_view(rgb, depth, K, crop, rng)
    h, w = depth.shape
    mask = (depth >= lo) & (depth <= hi) & np.isfinite(depth)
    flat = np.flatnonzero(mask.ravel())
    n_valid = len(flat)
    if n_valid < 200:
        return None
    pick = np.sort(rng.choice(flat, min(n_pix, n_valid), replace=False))
    img, Kf = CA.feed(rgb, depth, K)
    fh, fw = img.shape[-2:]
    rr, cc = pick // w, pick % w
    x = (cc + 0.5) / w * 2 - 1
    y = (rr + 0.5) / h * 2 - 1
    a = w / h
    span_x, span_y = a / math.sqrt(1 + a * a), 1 / math.sqrt(1 + a * a)
    return {'img': img, 'pix': torch.from_numpy(np.stack([x, y], 1).astype(np.float32)), 'gt': torch.from_numpy(depth.ravel()[pick].astype(np.float32)),
            'uv': torch.from_numpy(np.stack([span_x * x, span_y * y], 1).astype(np.float32)), 'f_true': D.moge_focal(Kf, fh, fw), 'hw_gt': (h, w), 'K_gt': K, 'off': off,
            'crop': crop, 'n_valid': n_valid}


def load_view(rec, rng, n_pix=4096, crop=None):
    rgb, depth = D.load_sample(D.sample_dir(rec), rec['id'])
    return fed_tensors(rgb, depth, tuple(rec['K_view']), n_pix, rng, hi=HI[rec['dataset']], crop=crop)


def _bilinear_taps(h, w, pix):
    """Border-clamped bilinear taps for normalised (x, y) in [-1, 1] (align_corners=False). MPS grid_sample lacks border padding, so gathers are explicit."""
    x = ((pix[:, 0] + 1) * w - 1) / 2
    y = ((pix[:, 1] + 1) * h - 1) / 2
    x0, y0 = torch.floor(x), torch.floor(y)
    ax, ay = x - x0, y - y0
    x0, y0 = x0.long(), y0.long()
    x1, y1 = (x0 + 1).clamp(0, w - 1), (y0 + 1).clamp(0, h - 1)
    x0, y0 = x0.clamp(0, w - 1), y0.clamp(0, h - 1)
    return x0, x1, y0, y1, ax, ay


def sample_at(field, pix):
    """Bilinear sample of a (1,h,w) map at normalised coordinates pix (N,2). Matches F.interpolate(align_corners=False) at pixel centres, border-clamped."""
    h, w = field.shape[-2:]
    pix = pix.to(field.device)
    x0, x1, y0, y1, ax, ay = _bilinear_taps(h, w, pix)
    f = field[0]
    return (f[y0, x0] * (1 - ax) * (1 - ay) + f[y0, x1] * ax * (1 - ay) + f[y1, x0] * (1 - ax) * ay + f[y1, x1] * ax * ay)


def sample_at_ch(field, pix):
    """(1,h,w,C) map -> (N,C)."""
    h, w = field.shape[1:3]
    pix = pix.to(field.device)
    x0, x1, y0, y1, ax, ay = _bilinear_taps(h, w, pix)
    f = field[0]
    ax, ay = ax[:, None], ay[:, None]
    return f[y0, x0] * (1 - ax) * (1 - ay) + f[y0, x1] * ax * (1 - ay) + f[y1, x0] * (1 - ax) * ay + f[y1, x1] * ax * ay
