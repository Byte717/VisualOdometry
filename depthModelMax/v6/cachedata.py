"""Loader and pixel-level evaluation primitives for the V6 feature cache (see cache.py).

All quantities with `oracle`/`gt` in the name read ground truth and are used for TRAINING TARGETS or EVALUATION only.
"""
from __future__ import annotations

import json

import numpy as np

from . import campaign as C
from .cache import DELTAS, N_PIX


class Cohort:
    """Arrays over V views. Missing pixels (V,N) are NaN. Meta fields are numpy arrays of length V."""

    def __init__(self, foundation, views=('orig',), buckets=('train', 'dev', 'confirm'), datasets=None):
        man = [json.loads(l) for l in (C.CAMPAIGN / 'manifests' / f'cache_{foundation}.jsonl').read_text().splitlines()]
        man = [m for m in man if not m.get('failed') and m['view'] in views and m['bucket'] in buckets and (datasets is None or m['dataset'] in datasets)]
        man.sort(key=lambda m: m['view_id'])
        V = len(man)
        self.meta = man
        self.view_id = np.array([m['view_id'] for m in man])
        for k in ('dataset', 'camera_id', 'group', 'bucket', 'view', 'id'):
            setattr(self, k, np.array([m[k] for m in man]))
        self.domain = np.array(['av2' if m['dataset'] == 'av2' else 'sun_' + m['camera_id'].split('/')[1] for m in man])
        self.heldout_camera = np.array([bool(m.get('heldout_camera', False)) for m in man])
        self.crop_frac = np.array([m.get('crop_frac') or 1.0 for m in man])
        self.gt = np.full((V, N_PIX), np.nan, np.float32)
        self.logD_u = np.full((V, N_PIX), np.nan, np.float32)
        self.logD_k = np.full((V, N_PIX), np.nan, np.float32)
        self.logD_grid = np.full((V, len(DELTAS), N_PIX), np.nan, np.float32)
        self.yx = np.full((V, N_PIX, 2), np.nan, np.float32)
        feat_d = None
        scal = []
        enc_cls, enc_mean, enc_grid = [], [], []
        d = C.SCRATCH / 'cache' / foundation
        for i, m in enumerate(man):
            z = np.load(d / f"{m['view_id']}.npz")
            n = len(z['gt'])
            self.gt[i, :n] = z['gt']
            self.logD_u[i, :n] = z['logD_u']
            self.logD_k[i, :n] = z['logD_k']
            self.logD_grid[i, :, :n] = z['logD_grid']
            self.yx[i, :n] = z['yx']
            scal.append(json.loads(str(z['scalars'])))
            enc_cls.append(z['enc_cls']); enc_mean.append(z['enc_mean']); enc_grid.append(z['enc_grid'])
        self.scal = scal
        self.enc_cls = np.stack(enc_cls).astype(np.float32)
        self.enc_mean = np.stack(enc_mean).astype(np.float32)
        self.enc_grid = np.stack(enc_grid).astype(np.float32)
        self.log_f_true = np.log([s['focal_true'] for s in scal])
        self.log_f_u = np.log([s['focal_u'] for s in scal])
        self.hw_fed = np.array([s['hw_fed'] for s in scal])
        self.valid_gt = np.isfinite(self.gt)

    def __len__(self):
        return len(self.meta)

    def select(self, mask):
        """Boolean/index selection view -> a shallow-copied Cohort restricted to those views."""
        idx = np.nonzero(mask)[0] if np.asarray(mask).dtype == bool else np.asarray(mask)
        new = object.__new__(Cohort)
        V = len(self)
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray) and v.shape[:1] == (V,):
                setattr(new, k, v[idx])
            elif isinstance(v, list) and len(v) == V:
                setattr(new, k, [v[i] for i in idx])
            else:
                setattr(new, k, v)
        return new

    def scalar(self, key):
        return np.array([s[key] for s in self.scal], float)

    def logD_at_focal(self, log_f):
        """Base log-depth at pixels for a camera whose log-focal is `log_f` (V,): linear interpolation in delta = log_f - log_f_true over the
        stored grid, clipped to the grid ends (|delta| <= 0.3). Returns (V,N)."""
        delta = np.clip(np.asarray(log_f) - self.log_f_true, DELTAS[0], DELTAS[-1])
        out = np.empty_like(self.logD_u)
        j = np.clip(np.searchsorted(DELTAS, delta) - 1, 0, len(DELTAS) - 2)
        w = (delta - DELTAS[j]) / (DELTAS[j + 1] - DELTAS[j])
        for i in range(len(self)):
            out[i] = (1 - w[i]) * self.logD_grid[i, j[i]] + w[i] * self.logD_grid[i, j[i] + 1]
        return out


def weighted_median_rows(values, weights):
    """Row-wise weighted median of (V,N) values with (V,N) weights; NaN entries are ignored. Returns (V,)."""
    out = np.full(len(values), np.nan)
    for i in range(len(values)):
        ok = np.isfinite(values[i]) & np.isfinite(weights[i])
        if ok.sum() == 0:
            continue
        v, w = values[i][ok], weights[i][ok]
        o = np.argsort(v)
        c = np.cumsum(w[o])
        out[i] = v[o][min(np.searchsorted(c, 0.5 * c[-1]), len(v) - 1)]
    return out


def oracle_log_scale(logD, gt):
    """y* = log s*, s* = AbsRel-optimal global scalar = weighted median of g/p with weights p/g (ORACLE)."""
    p = np.exp(logD.astype(np.float64))
    g = gt.astype(np.float64)
    return np.log(weighted_median_rows(g / p, p / g))


def oracle_median_log(logD, gt):
    return np.nanmedian(np.log(gt.astype(np.float64)) - logD, axis=1)


def oracle_logl2(logD, gt):
    return np.nanmean(np.log(gt.astype(np.float64)) - logD, axis=1)


def absrel_rows(logD, gt, y=0.0):
    """Per-view AbsRel of exp(logD + y) at the stored pixels. y scalar or (V,)."""
    y = np.asarray(y, np.float64)
    y = y[:, None] if y.ndim else y
    p = np.exp(logD.astype(np.float64) + y)
    g = gt.astype(np.float64)
    with np.errstate(invalid='ignore'):
        r = np.abs(p - g) / g
    return np.nanmean(r, axis=1)


def per_domain_composite(values, domain, groups=None):
    """Geometric mean over domains of the per-domain mean (the V5/V6 composite). `values` (V,)."""
    per = {d: float(np.nanmean(values[domain == d])) for d in np.unique(domain)}
    return float(np.exp(np.mean(np.log(list(per.values()))))), per
