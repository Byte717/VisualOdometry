"""Physical-size priors in three provenance-separated variants, and measurement of actual size variability on TRAINING families.

Variants (the provenance of every number is carried on the object and written into each fusion record):
  P-phys       centres, modes and spreads from the frozen table only (external).
  P-phys+meas  centres/modes external; spread = max(published, measured on training families); entries whose measured centre disagrees with the external centre by more
               than the audit bias limit are EXCLUDED rather than corrected. The spread is dataset-fitted, the centre is not.
  P-emp        centres and spreads measured on training families (fully dataset-fitted).
Measured sizes come from GROUND-TRUTH geometry (pb/audit.py) of training families only; held-out families never enter a variability estimate.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PB = Path(__file__).resolve().parent
ACTIVE_STATUS = 'external_nominal_and_variability_frozen'


def load_table(verify=True):
    t = json.loads((PB / 'size_table.json').read_text())
    if verify:
        sha = hashlib.sha256(json.dumps(t, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        want = (PB / 'size_table.sha256').read_text().strip()
        if sha != want:
            raise RuntimeError(f'size table changed after freezing: {sha} != {want}')
    return t


@dataclass
class Prior:
    entry_id: str
    category: str
    dimension: str
    orientation: str
    modes_log: list                  # log nominal size(s) [m]
    tau: float                       # log sd of a size around its mode
    variant: str
    provenance: dict = field(default_factory=dict)
    mode_weights: list = None


def priors_phys(table):
    out = {}
    for e in table['entries']:
        if e['status'] != ACTIVE_STATUS or e['log_sd_published'] is None:
            continue
        modes = e['modes_m'] if e.get('modes_m') else [e['nominal_m']]
        out[e['id']] = Prior(e['id'], e['category'], e['dimension'], e['orientation'], [float(np.log(m)) for m in modes], float(e['log_sd_published']), 'P-phys',
                             {'centre': 'physical_table', 'spread': 'physical_table'})
    return out


def robust_sd(x):
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def measure_variability(log_sizes, families, min_instances=30):
    """Measured log-size statistics for one category from training-family instances. Returns dict with n, median, robust sd, sd, outlier fraction (|z|>3 around the
    median), per-family medians and the cross-family spread of those medians (families with >= 5 instances)."""
    x, fam = np.asarray(log_sizes, float), np.asarray(families)
    ok = np.isfinite(x)
    x, fam = x[ok], fam[ok]
    med = float(np.median(x)) if len(x) else float('nan')
    rsd = robust_sd(x) if len(x) else float('nan')
    fm = {f: float(np.median(x[fam == f])) for f in np.unique(fam) if (fam == f).sum() >= 5}
    return {'n': int(len(x)), 'median': med, 'robust_sd': rsd, 'sd': float(x.std()) if len(x) > 1 else float('nan'),
            'outlier_fraction': float(np.mean(np.abs(x - med) > 3 * rsd)) if rsd > 0 else float('nan'),
            'family_medians': fm, 'cross_family_spread': float(np.std(list(fm.values()))) if len(fm) > 1 else float('nan'), 'enough': bool(len(x) >= min_instances)}


def priors_phys_meas(table, measured, bias_limit=0.10):
    """measured: {entry_id: measure_variability(...)} from TRAINING families. Entries whose measured median differs from the external centre by > bias_limit are excluded
    (reported in the returned exclusions) - the centre is never corrected toward the data. Spread = max(published or 0, measured robust sd)."""
    out, excluded = {}, {}
    for e in table['entries']:
        if e['status'] not in (ACTIVE_STATUS, 'external_nominal_variability_must_be_measured'):
            continue
        m = measured.get(e['id'])
        if m is None or not m['enough']:
            excluded[e['id']] = 'insufficient_measured_instances'
            continue
        modes = [float(np.log(v)) for v in (e['modes_m'] if e.get('modes_m') else [e['nominal_m']])]
        centre = min(modes, key=lambda c: abs(c - m['median']))
        if abs(centre - m['median']) > bias_limit:
            excluded[e['id']] = f'measured centre differs from the external centre by {m["median"] - centre:+.3f} (limit {bias_limit})'
            continue
        tau = max(e['log_sd_published'] or 0.0, m['robust_sd'])
        out[e['id']] = Prior(e['id'], e['category'], e['dimension'], e['orientation'], modes, tau, 'P-phys+meas',
                             {'centre': 'physical_table', 'spread': 'dataset_fitted(training families)', 'measured': {k: m[k] for k in ('n', 'median', 'robust_sd', 'cross_family_spread')}})
    return out, excluded


def priors_emp(table, measured):
    out = {}
    for e in table['entries']:
        m = measured.get(e['id'])
        if m is None or not m['enough']:
            continue
        out[e['id']] = Prior(e['id'], e['category'], e['dimension'], e['orientation'], [m['median']], m['robust_sd'], 'P-emp',
                             {'centre': 'dataset_fitted(training families)', 'spread': 'dataset_fitted(training families)'})
    return out


def assert_variant_purity(priors):
    """P-phys must not contain any dataset-fitted field."""
    for p in priors.values():
        if p.variant == 'P-phys' and any('dataset' in str(v) for v in p.provenance.values()):
            raise AssertionError(f'{p.entry_id}: dataset-fitted provenance inside P-phys')
    return True
