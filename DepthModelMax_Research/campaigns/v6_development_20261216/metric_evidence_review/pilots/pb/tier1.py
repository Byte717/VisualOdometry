"""Tier-1 go/no-go rule of the external-size pilot (PRE-REGISTERED 2026-12-17 in metric_evidence_review/pilots/SESSION3_PREREGISTRATION.md BEFORE any detection was run).

Applied to the scene-balanced audit sample (<= 24 scene groups per family, one view per group). The expensive full detection / fusion pilot is run only if ALL hold; otherwise STOP and
report the negative result:
  S1  availability: fraction of Tier-1 views with >= 1 GT-measurable instance of an EXTERNALLY SOURCED category (those whose table status is not excluded) has Wilson 95 % upper bound >= 0.50
      (the HB2 floor must still be reachable) AND point estimate >= 0.25;
  S2  accuracy/variance: >= 2 of the externally sourced categories have >= 10 valid instances, |median log extent - nearest external centre| <= 0.10 and robust log-SD <= 0.20
      (the HB1 limits; the instance minimum is relaxed from 30 to 10 for this small tier only).
GT is used to MEASURE the audit (diagnostic); nothing here is a deployment input.
"""
from __future__ import annotations

import math

import numpy as np

from . import priors as PR

MIN_INSTANCES_TIER1 = 10
S1_POINT_MIN, S1_UPPER_MIN = 0.25, 0.50


def wilson_upper(k, n, z=1.96):
    if n == 0:
        return 1.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    return float((c + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d)


def decide(views, instances, table, th_hb1):
    """views: [{'view_id', 'family'}] in the Tier-1 sample; instances: [{'view_id','family','entry_id','valid','log_extent'}] (audit_records)."""
    ext = [e for e in table['entries'] if e['status'] != 'excluded_no_verified_source']
    ext_ids = {e['id'] for e in ext}
    have = {i['view_id'] for i in instances if i['valid'] and i['entry_id'] in ext_ids}
    n, k = len(views), len({v['view_id'] for v in views} & have)
    per_family = {}
    for f in sorted({v['family'] for v in views}):
        vf = [v['view_id'] for v in views if v['family'] == f]
        per_family[f] = {'n_views': len(vf), 'n_with_external_instance': len(set(vf) & have)}
    cats, n_pass = {}, 0
    for e in ext:
        rs = [i for i in instances if i['entry_id'] == e['id'] and i['valid'] and np.isfinite(i['log_extent'])]
        m = PR.measure_variability([r['log_extent'] for r in rs], [r['family'] for r in rs], MIN_INSTANCES_TIER1)
        modes = e['modes_m'] if e.get('modes_m') else ([e['nominal_m']] if e.get('nominal_m') else [])
        bias = None
        if modes and m['n']:
            bias = m['median'] - min((float(np.log(v)) for v in modes), key=lambda c: abs(c - m['median']))
        ok = bool(m['n'] >= MIN_INSTANCES_TIER1 and bias is not None and abs(bias) <= th_hb1['abs_bias_max'] and m['robust_sd'] <= th_hb1['log_sd_max'])
        cats[e['id']] = {'n_valid': m['n'], 'median_log_extent': m['median'], 'robust_sd': m['robust_sd'], 'bias_vs_external': bias, 'pass': ok}
        n_pass += int(ok)
    up = wilson_upper(k, n)
    s1 = bool(n and k / n >= S1_POINT_MIN and up >= S1_UPPER_MIN)
    s2 = n_pass >= 2
    return {'n_views': n, 'n_views_with_external_instance': k, 'availability_point': (k / n if n else None), 'availability_wilson_upper': up, 'S1': s1, 'S2': s2, 'n_categories_pass': n_pass,
            'categories': cats, 'per_family_availability': per_family, 'decision': 'PROCEED' if (s1 and s2) else 'STOP'}
