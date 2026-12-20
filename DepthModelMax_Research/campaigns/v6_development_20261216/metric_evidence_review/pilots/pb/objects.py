"""DEPLOYMENT: measure an instance's extent on re-solved depth maps and turn it into a log-scale cue with its focal elasticity. No GT, no true intrinsics.

Inputs are three depth maps of the SAME view from the SAME network pass, re-solved at focals f*e^-h, f, f*e^+h (f = the assumed focal: the solver focal or a
predicted consensus focal; never the dataset focal), a boolean instance mask on the same grid, and the `up` direction (from a calibrator or a floor-plane fit).
a_j = -d log(extent) / d log f by central finite difference, so the elasticity of THIS object is measured, not assumed.
"""
from __future__ import annotations

import numpy as np

from ..common import geometry as GEO
from ..common.resolve import backproject


def downsample_mask(mask, factor=2):
    """Majority vote on factor x factor blocks (matches deploy_geometry.downsample_depth)."""
    h, w = (mask.shape[0] // factor) * factor, (mask.shape[1] // factor) * factor
    b = mask[:h, :w].reshape(h // factor, factor, w // factor, factor)
    return b.mean(axis=(1, 3)) >= 0.5


def measure(depths, focals, mask, up, orientation='vertical', erode_px=1, min_pixels=100, min_side_px=15, coverage=GEO.QUANTILE_COVERAGE_UNIFORM):
    """depths/focals: dicts with keys 'lo','mid','hi'. Returns dict(valid, reasons, extent, log_extent, a, area_px, floor_height)."""
    reasons = GEO.object_validity(mask, min_pixels=min_pixels, min_side_px=min_side_px)
    m = GEO.erode(mask, erode_px)
    ext = {}
    floor_h = float('nan')
    for k in ('lo', 'mid', 'hi'):
        d = depths[k]
        if d is None:
            reasons.append(f'no_depth_{k}')
            return {'valid': False, 'reasons': reasons, 'extent': float('nan'), 'a': float('nan'), 'area_px': int(mask.sum())}
        use = m & np.isfinite(d) & (d > 0)
        if use.sum() < 0.6 * max(1, m.sum()):
            reasons.append('depth_invalid_in_mask')
        X = backproject(np.where(np.isfinite(d), d, 0.0).astype(np.float64), focals[k])[use]
        if len(X) < 20:
            reasons.append('too_few_points')
            return {'valid': False, 'reasons': reasons, 'extent': float('nan'), 'a': float('nan'), 'area_px': int(mask.sum())}
        if orientation == 'vertical':
            e, fl = GEO.vertical_extent(X, up, coverage=coverage)
            if k == 'mid':
                floor_h = fl
        else:
            e = GEO.horizontal_extent(X, up, coverage=coverage)
        if np.isfinite(e):
            e += GEO.erosion_margin(np.median(d[use]), focals[k] * 0.5 * np.hypot(*d.shape), erode_px)       # undo the bias of measuring on an eroded mask
        ext[k] = e
    ok = all(np.isfinite(v) and v > 0 for v in ext.values())
    if not ok:
        reasons.append('nonfinite_extent')
        return {'valid': False, 'reasons': reasons, 'extent': float('nan'), 'a': float('nan'), 'area_px': int(mask.sum())}
    a = -(np.log(ext['hi']) - np.log(ext['lo'])) / (np.log(focals['hi']) - np.log(focals['lo']))
    return {'valid': not reasons, 'reasons': reasons, 'extent': float(ext['mid']), 'log_extent': float(np.log(ext['mid'])), 'a': float(a), 'area_px': int(mask.sum()), 'floor_height': floor_h}


def cue_from_measurement(meas, prior, instance_meas_sd=0.05):
    """Cue = log nominal(s) - log extent, with s = sqrt(prior spread^2 + measurement sd^2). `instance_meas_sd` must be fitted on TRAINING families (log-sd of measured/true)."""
    from .fuse import Cue
    s = float(np.hypot(prior.tau, instance_meas_sd))
    return Cue([float(mu - meas['log_extent']) for mu in prior.modes_log], meas['a'], s, prior.category, ident=prior.entry_id)
