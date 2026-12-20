"""DIAGNOSTIC audit of physical-size variability with GROUND-TRUTH geometry, TRAINING families only (not a deployment module: it reads GT depth and true K).

Measures how big instances of each vocabulary category actually are in the data (extent from GT depth + GT K inside the instance mask, along `up`), so that
  * the external table values can be checked against reality (bias), and
  * the actual spread (including atypical instances) is MEASURED rather than assumed.
Held-out families must never be passed in; `train_only` enforces the family split. Output feeds pb/priors.py (P-phys+meas, P-emp) and the HB1 gate.
"""
from __future__ import annotations

import numpy as np

from ..common import geometry as GEO
from . import priors as PR


def points_from_gt(depth, K):
    h, w = depth.shape
    fx, fy, cx, cy = K
    jj, ii = np.meshgrid(np.arange(w), np.arange(h))
    z = depth.astype(np.float64)
    return np.stack([(jj - cx) / fx * z, (ii - cy) / fy * z, z], -1)


def measure_gt_extent(depth, K, mask, up, orientation='vertical', erode_px=2, min_valid_fraction=0.6, coverage=GEO.QUANTILE_COVERAGE_UNIFORM):
    m = GEO.erode(mask, erode_px)
    valid = m & (depth > 0)
    reasons = GEO.object_validity(mask, min_pixels=400, min_side_px=30)
    if m.sum() == 0 or valid.sum() < min_valid_fraction * m.sum():
        reasons.append('gt_depth_missing_in_mask')
    if reasons:
        return {'valid': False, 'reasons': reasons}
    X = points_from_gt(depth, K)[valid]
    e = GEO.vertical_extent(X, up, coverage=coverage)[0] if orientation == 'vertical' else GEO.horizontal_extent(X, up, coverage=coverage)
    if np.isfinite(e):
        e += GEO.erosion_margin(np.median(depth[valid]), K[0], erode_px)           # undo the bias of measuring on an eroded mask
    return {'valid': bool(np.isfinite(e) and e > 0), 'reasons': [], 'extent': float(e), 'log_extent': float(np.log(e)) if e > 0 else float('nan')}


def train_only(records, held_out_families):
    """Refuses records of held-out families (the audit must not see them)."""
    bad = [r for r in records if r['family'] in set(held_out_families)]
    if bad:
        raise PermissionError(f'{len(bad)} audit records belong to held-out families {sorted(set(r["family"] for r in bad))}')
    return records


def audit(records, table, th):
    """records: [{entry_id, family, log_extent}] from TRAINING families. Returns per-entry measured stats, the gate verdicts (HB1 thresholds from thresholds.json) and the pass count."""
    by = {}
    for r in records:
        by.setdefault(r['entry_id'], []).append(r)
    out, n_ext, n_emp = {}, 0, 0
    for e in table['entries']:
        rs = by.get(e['id'], [])
        m = PR.measure_variability([r['log_extent'] for r in rs], [r['family'] for r in rs], th['min_instances'])
        modes = e['modes_m'] if e.get('modes_m') else ([e['nominal_m']] if e.get('nominal_m') else [])
        bias = None
        if modes and m['n']:
            centre = min((float(np.log(v)) for v in modes), key=lambda c: abs(c - m['median']))
            bias = m['median'] - centre
        why_emp = []                                   # criteria that do not need an external centre
        if not m['enough']:
            why_emp.append('fewer_than_min_instances')
        if m['n'] and m['robust_sd'] > th['log_sd_max']:
            why_emp.append('spread_exceeds_limit')
        cf = m['cross_family_spread']
        if cf != cf:
            why_emp.append('cross_family_spread_not_estimable')
        elif cf > th['cross_family_bias_spread_max']:
            why_emp.append('cross_family_spread_exceeds_limit')
        why_ext = list(why_emp)
        if e['status'] == 'excluded_no_verified_source':
            why_ext.append('no_verified_external_centre')
        elif bias is None:
            why_ext.append('no_measurement')
        elif abs(bias) > th['abs_bias_max']:
            why_ext.append('bias_exceeds_limit')
        out[e['id']] = {'measured': m, 'bias_vs_external': bias, 'pass_external': not why_ext, 'why_not_external': why_ext, 'pass_measured_only': not why_emp, 'why_not_measured_only': why_emp}
        n_ext += int(not why_ext)
        n_emp += int(not why_emp)
    return {'per_entry': out, 'n_pass_external': n_ext, 'n_pass_measured_only': n_emp}


def gt_floor_up(depth, K, lower_frac=0.35, min_inlier_frac=0.5):
    """DIAGNOSTIC (reads GT): up-direction from a floor plane fitted to GT points of the lowest rows. Returns (up or None, inlier fraction)."""
    h = depth.shape[0]
    r0 = int((1 - lower_frac) * h)
    P = points_from_gt(depth, K)[r0:][depth[r0:] > 0][::7]
    n, _, frac = GEO.fit_plane_ransac(P, thresh_rel=0.015)
    return (GEO.orient_up(n), frac) if n is not None and frac >= min_inlier_frac else (None, frac)
