"""Focal evidence pipeline (CPU, no models): estimator table -> HA1/HA2 diagnostics -> leave-one-family-out consensus focals per view.

Inputs are estimator OUTPUTS (solver focals from the existing cache scalars, GeoCalib records, optionally Depth Pro 2) in the MoGe normalised convention, plus the
dataset focal as EVALUATION truth. The consensus focal written for each view is computed with parameters fitted on the OTHER families only, so it is a legitimate
deployment-time quantity for that view; it is later passed to the foundation solver as a forced focal (common/deploy_geometry.py).
"""
from __future__ import annotations

import numpy as np

from ..common import stats
from ..common.focal import norm_from_px
from . import consensus as C


def estimator_table(rows, sources, names):
    """rows: view dicts with id, family, gkey, hw, K. sources: {name: {view_id: f_norm}}. Keeps views having ALL `names`.
    Returns dict(view_ids, family, gkey, logf (n,m), err (n,m), names). err = log f_hat - log f_true (EVALUATION)."""
    keep = [r for r in rows if all(r['id'] in sources[n] and np.isfinite(sources[n][r['id']]) and sources[n][r['id']] > 0 for n in names)]
    logf = np.array([[np.log(sources[n][r['id']]) for n in names] for r in keep])
    ftrue = np.array([np.log(norm_from_px(r['K'][0], *r['hw'])) for r in keep])
    return {'view_ids': [r['id'] for r in keep], 'family': np.array([r['family'] for r in keep]), 'gkey': np.array([r['gkey'] for r in keep]), 'logf': logf,
            'err': logf - ftrue[:, None], 'names': list(names), 'log_f_true': ftrue}


def pairwise_diagnostics(tab, min_groups=20, n_boot=500, seed=0):
    """HA1: per family, correlation of each calibrator's error with each other estimator's error (cluster bootstrap CI), error bias and RMSE."""
    names, fam, E = tab['names'], tab['family'], tab['err']
    rows = []
    for f in np.unique(fam):
        m = fam == f
        n_groups = len(np.unique(tab['gkey'][m]))
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                x, y = E[m, a], E[m, b]
                fn = lambda ii, x=x, y=y: float(np.corrcoef(x[ii], y[ii])[0, 1]) if x[ii].std() > 0 and y[ii].std() > 0 else float('nan')
                p, lo, hi, _ = stats.cluster_bootstrap(fn, tab['gkey'][m], n_boot, seed)
                rows.append({'family': f, 'a': names[a], 'b': names[b], 'n_views': int(m.sum()), 'n_groups': n_groups, 'adequate': n_groups >= min_groups, 'corr': p, 'ci_lo': lo, 'ci_hi': hi})
    return rows


def per_family_error(tab):
    names, fam, E = tab['names'], tab['family'], tab['err']
    rows = []
    for f in np.unique(fam):
        m = fam == f
        for k, n in enumerate(names):
            rows.append({'family': f, 'estimator': n, 'n_views': int(m.sum()), 'bias': float(E[m, k].mean()), 'rmse': float(np.sqrt((E[m, k] ** 2).mean())), 'sd': float(E[m, k].std())})
    return rows


def consensus_by_view(tab, subsets, shrink=0.1):
    """subsets: {label: [estimator names]}. Returns {label: {'focal_by_view': {view_id: f_norm}, 'per_family': {...}}}. LOFO: each view's focal comes from a fit that excluded its family."""
    out = {}
    names = tab['names']
    for label, sub in subsets.items():
        cols = [names.index(n) for n in sub]
        res = C.lofo(tab['err'][:, cols], tab['logf'][:, cols], tab['family'], sub, shrink)
        fam = tab['family']
        focal = {}
        per_family = {}
        for f, r in res.items():
            ids = [v for v, ff in zip(tab['view_ids'], fam) if ff == f]
            for v, lf in zip(ids, r['consensus_log_f']):
                focal[v] = float(np.exp(lf))
            c = r['fit']
            per_family[f] = {'estimator_sd': dict(zip(sub, np.sqrt(np.diag(c.cov)))), 'consensus_rmse': r['consensus_rmse'], 'single_rmse_raw': dict(zip(sub, r['single_rmse_raw'])),
                             'single_rmse_bias_corrected': dict(zip(sub, r['single_rmse_bias_corrected'])), 'weights': dict(zip(sub, c.weights)), 'bias': dict(zip(sub, c.bias)),
                             'predicted_var': c.predicted_var, 'train_corr': c.corr.tolist(), 'n_views': r['n_views']}
        out[label] = {'focal_by_view': focal, 'per_family': per_family}
    return out
