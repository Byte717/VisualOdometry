"""Pilot PB per-view deployment pipeline: instances + re-solved depth maps + gravity + priors + focal evidence -> measured cues -> fused correction.

Everything here is DEPLOYMENT-valid (no GT, no true intrinsics, no GT-valid pixel locations); scoring against y* happens in pb/evaluate.py.
"""
from __future__ import annotations

import numpy as np

from . import objects as OB
from . import fuse as FU
from ..common.resolve import log_median_depth


def image_elasticity(depth_lo, depth_hi, f_lo, f_hi):
    """eps = d log(median depth) / d log f for the image (target elasticity); from the same re-solved depth maps."""
    return (log_median_depth(depth_hi) - log_median_depth(depth_lo)) / (np.log(f_hi) - np.log(f_lo))


def view_record(view_id, depths, focals, instances, up, priors, regime, y_base, sigma_base, b_f, sigma_f, focal_cues, params=None, instance_meas_sd=0.05, focal_spread=0.0):
    """depths/focals: dicts 'lo','mid','hi' (re-solved at the assumed focal * exp(-h, 0, +h)); instances: [{entry_id, mask, score, ...}] at the depth-map grid;
    priors: {entry_id: Prior}. Returns a JSON-able record with per-object diagnostics and the fused result."""
    eps = image_elasticity(depths['lo'], depths['hi'], focals['lo'], focals['hi']) if (depths['lo'] is not None and depths['hi'] is not None) else float('nan')
    objs, cues = [], []
    for inst in instances:
        pr = priors.get(inst['entry_id'])
        if pr is None:
            objs.append({'entry_id': inst['entry_id'], 'used': False, 'why': 'no_prior_in_this_variant'})
            continue
        me = OB.measure(depths, focals, inst['mask'], up, pr.orientation)
        if not me['valid']:
            objs.append({'entry_id': inst['entry_id'], 'used': False, 'why': me['reasons'], 'area_px': me['area_px']})
            continue
        c = OB.cue_from_measurement(me, pr, instance_meas_sd)
        cues.append(c)
        objs.append({'entry_id': inst['entry_id'], 'used': True, 'extent_m': me['extent'], 'a': me['a'], 'm_modes': c.m_modes, 's': c.s, 'area_px': me['area_px'], 'prior_variant': pr.variant,
                     'prior_centre_provenance': pr.provenance.get('centre'), 'prior_spread_provenance': pr.provenance.get('spread')})
    if not np.isfinite(eps):
        res = FU.fuse([], [], y_base, sigma_base, 0.0, regime, b_f, sigma_f, params)
        res.flags.append('elasticity_unavailable')
    else:
        res = FU.fuse(cues, focal_cues, y_base, sigma_base, eps, regime, b_f, sigma_f, params, focal_spread)
    return {'view_id': view_id, 'regime': regime, 'eps': float(eps), 'n_instances': len(instances), 'objects': objs, 'y_base': y_base,
            **{k: (v if not isinstance(v, np.generic) else v.item()) for k, v in vars(res).items()}}
