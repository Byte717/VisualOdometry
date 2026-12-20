"""Fold-specific (leave-one-family-out) fitted quantities for pilot PB: prior variants and the baseline constant. Every function takes the held-out family and uses ONLY records of
OTHER families' TRAIN-bucket views (the session-2 rule), so evaluation views never influence the parameters applied to them.
"""
from __future__ import annotations

import numpy as np

from . import priors as PR


def training_records(records, held_out_family):
    return [r for r in records if r.get('bucket') == 'train' and r['family'] != held_out_family]


def measured_by_entry(audit_records, held_out_family, min_instances):
    tr = [r for r in training_records(audit_records, held_out_family) if r.get('valid', True) and np.isfinite(r.get('log_extent', np.nan))]
    out = {}
    for e in {r['entry_id'] for r in tr}:
        rs = [r for r in tr if r['entry_id'] == e]
        out[e] = PR.measure_variability([r['log_extent'] for r in rs], [r['family'] for r in rs], min_instances)
    return out


def fold_priors(table, audit_records, variant, held_out_family, hb1):
    """Returns (priors, exclusions). P-phys never reads audit records (checked by test)."""
    if variant == 'P-phys':
        return PR.priors_phys(table), {}
    measured = measured_by_entry(audit_records, held_out_family, hb1['min_instances'])
    if variant == 'P-phys+meas':
        return PR.priors_phys_meas(table, measured, hb1['abs_bias_max'])
    if variant == 'P-emp':
        return PR.priors_emp(table, measured), {}
    raise ValueError(variant)


def baseline_constant(view_ystar, held_out_family):
    """view_ystar: [{family, bucket, ystar}]. Constant = median y* of the OTHER families' train views; sigma = their sd. Returns (y_base, sigma_base, n)."""
    y = np.array([r['ystar'] for r in training_records(view_ystar, held_out_family) if np.isfinite(r['ystar'])])
    if len(y) < 10:
        return 0.0, float(np.std(y)) if len(y) > 1 else 0.2, len(y)
    return float(np.median(y)), float(np.std(y)), len(y)
