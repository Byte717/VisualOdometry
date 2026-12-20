"""EVALUATION side of a dense pass: scores deployment depth maps (common/deploy_geometry.py) at the cache's GT-valid pixels and adds the known-camera (K) arm.

This module may read ground truth and true intrinsics; deploy_geometry.py may not. The two are joined only here, after the deployment depths exist.
"""
from __future__ import annotations

import numpy as np

from . import sampling, stats
from .deploy_geometry import depth_maps, downsample_depth, to_np


def known_camera_arm(fm, raw, K_fed, solver='lm'):
    """Known-intrinsics regime (K): the focal is the dataset focal by definition of the regime (evaluation protocol, not a deployable arm)."""
    m = fm.metric(raw, K_fed, solver)
    d = to_np(m['depth'])
    ok = d is not None and bool(np.isfinite(m['shift']))
    if ok:
        valid = to_np(m.get('valid_raw'))
        d = np.where(np.isfinite(d) & (d > 0) & (valid.astype(bool) if valid is not None else True), d, np.nan).astype(np.float32)
    return {'depth': (d if ok else None), 'focal': float(m['focal']), 'shift': float(m['shift']), 'ok': ok}


def process_view(fm, raw, pred_focals, K_fed, yx, gt, solver='lm', store_factor=2, store_arms=None, requested_arms=None):
    """Returns (eval_record, dense_store).
    eval_record: per arm logD at the GT-valid pixels, absrel, oracle log scale y*, focal and shift used (all EVALUATION quantities).
    dense_store: {arm: half-res depth float16} for the deployment arms (inputs to the object-size pilot)."""
    arms = depth_maps(fm, raw, pred_focals, solver)
    fallback = [a for a in (requested_arms or []) if a not in arms and arms['solver']['ok']]
    for a in fallback:                                              # deployment behaviour when a predicted focal is unavailable (e.g. calibrator failure): the solver's own focal
        arms[a] = dict(arms['solver'])
    if K_fed is not None:
        arms['known_K'] = known_camera_arm(fm, raw, K_fed, solver)
    rec, dense = {'arms': {}, 'grid_hw': list(arms['solver']['depth'].shape) if arms['solver']['ok'] else None}, {}
    for arm, a in arms.items():
        if not a['ok']:
            rec['arms'][arm] = {'ok': False, 'focal': a['focal'], 'shift': a['shift']}
            continue
        ld = sampling.log_depth_at(a['depth'], yx)
        good = np.isfinite(ld) & np.isfinite(gt)
        rec['arms'][arm] = {'ok': True, 'fallback_to_solver_focal': arm in fallback, 'focal': a['focal'], 'shift': a['shift'], 'n_valid': int(good.sum()), 'absrel': stats.absrel(ld, gt) if good.any() else float('nan'),
                            'ystar': stats.oracle_log_scale(ld[good], gt[good]) if good.sum() > 20 else float('nan'), 'logD': ld.astype(np.float32)}
        if arm != 'known_K' and (store_arms is None or arm in store_arms):
            dense[arm] = downsample_depth(a['depth'], store_factor)
    return rec, dense
