"""DEPLOYMENT geometry: foundation raw output + PREDICTED focals -> metric depth maps, by re-solving the depth shift at each predicted focal.

Contract (enforced by tests/test_no_gt_leak.py, which scans this file): no ground truth, no true intrinsics, no GT-valid pixel locations, no oracle quantities.
The only focal inputs are the foundation's own solver (focal=None) and focals predicted by calibrators / consensus. In particular the true-focal-centred grid stored in
the V6 cache is NOT used: each arm is a genuine re-solve of the shift at its focal, which is what a deployed system would do.
`fm` is a V6 `Foundation` (or any object with `.metric(raw, K, solver, focal=...)` returning dict(depth, valid_raw, focal, shift)).
"""
from __future__ import annotations

import numpy as np


def to_np(x):
    if x is None:
        return None
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _solve_arm(fm, raw, f, solver):
    m = fm.metric(raw, None, solver) if f is None else fm.metric(raw, None, solver, focal=float(f))
    d = to_np(m['depth'])
    ok = d is not None and bool(np.isfinite(m['shift']))
    if ok:
        valid = to_np(m.get('valid_raw'))
        good = np.isfinite(d) & (d > 0) & (valid.astype(bool) if valid is not None else True)
        d = np.where(good, d, np.nan).astype(np.float32)              # invalid pixels must never be blended into bilinear samples or block means
    return {'depth': (d if ok else None), 'focal': float(m['focal']), 'shift': float(m['shift']), 'ok': ok}


def depth_maps(fm, raw, focals, solver='lm'):
    """focals: {arm: spec}. spec = None (the foundation's own solver focal: unknown-camera baseline) | float (a PREDICTED normalised focal) |
    ('rel', base_arm, delta) (focal of `base_arm` times exp(delta): the finite-difference arms used for measured elasticities). Relative arms whose base arm is missing or failed are
    skipped. Returns {arm: dict(depth, focal, shift, ok)}; a failed or infeasible solve is kept with ok=False (never dropped)."""
    out = {}
    absolute = {a: f for a, f in focals.items() if not (isinstance(f, tuple) and f and f[0] == 'rel')}
    for arm, f in sorted(absolute.items(), key=lambda kv: kv[1] is not None):     # the solver arm (None) first
        out[arm] = _solve_arm(fm, raw, f, solver)
    for arm, f in focals.items():
        if arm in absolute:
            continue
        _, base, delta = f
        if base in out and out[base]['ok']:
            out[arm] = _solve_arm(fm, raw, out[base]['focal'] * float(np.exp(delta)), solver)
    return out


def downsample_depth(depth, factor=2):
    """Block-mean over valid pixels (NaN where the block has no valid pixel). Used to store compact dense maps for the object-size pilot."""
    if depth is None:
        return None
    d = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    h, w = (d.shape[0] // factor) * factor, (d.shape[1] // factor) * factor
    b = d[:h, :w].reshape(h // factor, factor, w // factor, factor)
    with np.errstate(all='ignore'):
        out = np.nanmean(b, axis=(1, 3))
    return out.astype(np.float16)
