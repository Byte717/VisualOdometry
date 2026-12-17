"""Pixel-sample feature cache. One foundation pass per (sample, view) -> everything the scale/camera experiments need, so that no model
is re-run for each head experiment.

Stored per view (npz):
  gt          (N,)   ground-truth planar depth at N sampled valid GT pixels            [ORACLE side; never a model input]
  yx          (N,2)  normalised pixel coordinates in [0,1]
  logD_u      (N,)   log of base metric depth, unknown-camera (the foundation's own solver focal and shift)
  logD_k      (N,)   same with the TRUE intrinsics (known-camera pipeline)
  logD_grid   (G,N)  same with focal = f_true * exp(delta_g), delta_g in DELTAS (interpolate for any estimated focal)
  scalars     dict   focal_u, shift_u, focal_true, shift_k, shift_grid[G], metric_scale (median), valid fraction, quantiles of log D_u over the
                     whole predicted map, mask statistics, image size, tokens, forward seconds
  enc_grid    (R*C,D) regional evidence: encoder tokens pooled onto a (4,6) grid;  enc_mean, enc_cls (D,)
Depth under a camera other than the stored ones is obtained by linear interpolation of log D in delta (checked in the V6 tests/experiments).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from . import data as D

DELTAS = np.array([-0.3, -0.15, 0.0, 0.15, 0.3])
N_PIX = 2048
SHORT = 384


def feed(rgb, depth, K, short=SHORT):
    """Resize image to short side `short` (the V5 'common' protocol) and scale K; the depth map stays on its own grid."""
    import torch.nn.functional as F
    h, w = depth.shape
    s = short / min(h, w)
    h2, w2 = max(1, int(round(h * s))), max(1, int(round(w * s)))
    img = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
    if (h2, w2) != (h, w):
        img = F.interpolate(img[None], (h2, w2), mode='bilinear', antialias=True, align_corners=False)[0].clamp(0, 1)
    return img, D.scale_K(K, w2 / w, h2 / h)


def depth_at(fm, raw, mapping, K_fed, focal, gt_shape, yx_idx, solver='lm'):
    from depthModelMax.v5 import diagnostics as dg
    m = fm.metric(raw, None, solver, focal=focal) if focal is not None else fm.metric(raw, None, solver)
    if m['depth'] is None:
        return None, m
    pred, pv = dg.to_gt_grid(m['depth'], m['valid_raw'], gt_shape)
    v = pred.flatten()[yx_idx]
    ok = pv.flatten()[yx_idx] & (v > 0)
    out = torch.where(ok, v, torch.full_like(v, float('nan')))
    return torch.log(out).numpy().astype(np.float32), m


def extract(fm, tokens, rgb, depth, K, rec_id, lo=0.1, hi=200.0, solver='lm', pick=None):
    """One view -> dict of arrays/scalars (see module docstring). rgb (H,W,3) u8, depth (H,W) m (0 invalid), K pixel intrinsics on that grid."""
    from depthModelMax.v5 import diagnostics as dg
    h, w = depth.shape
    gt = torch.from_numpy(depth.astype(np.float32))
    mask = (gt >= lo) & (gt <= hi) & torch.isfinite(gt)
    n_valid = int(mask.sum())
    if n_valid < 200:
        return None
    rng = np.random.default_rng(int(__import__('hashlib').sha256(rec_id.encode()).hexdigest()[:8], 16))
    flat = torch.nonzero(mask.flatten()).squeeze(1).numpy()
    pick = np.sort(rng.choice(flat, min(N_PIX, len(flat)), replace=False)) if pick is None else np.asarray(pick)     # `pick`: explicit flat pixel indices (paired crops)
    img, Kf = feed(rgb, depth, K)
    fh, fw = img.shape[-2:]
    t = {}
    t0 = time.perf_counter()
    raw = fm.raw(img, tokens)
    if str(fm.device) != 'cpu' and hasattr(torch, 'mps') and fm.device.type == 'mps':
        torch.mps.synchronize()
    t['forward_s'] = time.perf_counter() - t0
    f_true = D.moge_focal(Kf, fh, fw)
    idx = torch.from_numpy(pick)
    out = {'gt': depth.flatten()[pick].astype(np.float32),
           'yx': np.stack([(pick // w + 0.5) / h, (pick % w + 0.5) / w], 1).astype(np.float32)}
    ts = time.perf_counter()
    lu, mu = depth_at(fm, raw, None, Kf, None, (h, w), idx, solver)
    lk, mk = depth_at(fm, raw, None, Kf, f_true, (h, w), idx, solver)
    grid, shifts = [], []
    for d in DELTAS:
        lg, mg = depth_at(fm, raw, None, Kf, f_true * math.exp(float(d)), (h, w), idx, solver)
        grid.append(lg if lg is not None else np.full(len(pick), np.nan, np.float32))
        shifts.append(mg['shift'])
    t['solve_s'] = time.perf_counter() - ts
    if lu is None or lk is None:
        return None
    out.update(logD_u=lu, logD_k=lk, logD_grid=np.stack(grid))
    # whole-map statistics of the unknown-camera base depth (available at deployment: no ground truth involved)
    du = mu['depth']
    vu = mu['valid_model'] & torch.isfinite(du) & (du > 0)
    ld = torch.log(du[vu].clamp_min(1e-3))
    q = torch.quantile(ld[::max(1, len(ld) // 20000)], torch.tensor([.05, .25, .5, .75, .95])).numpy() if len(ld) else np.zeros(5)
    sc = {'focal_u': mu['focal'], 'shift_u': mu['shift'], 'focal_true': f_true, 'shift_k': mk['shift'], 'shift_grid': [float(x) for x in shifts],
          'metric_scale': float(raw['scale'][0]) if raw.get('scale') is not None else 1.0, 'valid_frac': float(vu.float().mean()), 'logD_q': [float(x) for x in q],
          'logD_mean': float(ld.mean()) if len(ld) else 0.0, 'logD_std': float(ld.std()) if len(ld) > 1 else 0.0,
          'mask_mean': float(raw['mask'].mean()), 'z_min': float(mu['z'].min()) if mu['z'] is not None else 0.0,
          'z_nonpos_frac': float((mu['z'] <= 0).float().mean()) if mu['z'] is not None else 0.0,
          'hw_gt': [h, w], 'hw_fed': [fh, fw], 'tokens': tokens, 'n_valid_gt': n_valid, 'K_fed': list(Kf), **t}
    out['scalars'] = sc
    for k, shape in (('enc_grid', (24, 1)), ('enc_mean', (1,)), ('enc_cls', (1,))):     # foundations without exposed tokens (Depth Pro 2): zeros
        out[k] = raw[k].cpu().numpy().astype(np.float16) if raw.get(k) is not None else np.zeros(shape, np.float16)
    return out
