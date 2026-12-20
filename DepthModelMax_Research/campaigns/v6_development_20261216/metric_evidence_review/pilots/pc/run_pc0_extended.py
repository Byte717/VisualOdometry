"""PC-0 extended (stage id `pc0_ext`): per-family AbsRel of every comparison arm on the SAME dev views that carry cached Depth Pro 2 outputs (CPU, cache arrays only, no model).

Arms (all log-depth shifts are scalars per view; AbsRel on the cached GT-valid pixel set, so every arm sees identical pixels):
  vitl_raw, fg_raw, dp2_raw, ens_raw (log-mean of ViT-L and FoundationGeo = geometric mean of depths),
  ens_const   : ensemble + a TRAINING-ONLY constant (median oracle scale of the OTHER families' views, leave-one-family-out),
  ens_dp2     : ensemble + beta * (cue - mean cue) with beta, mean from other families (the PC-0 fusion; NON_DEPLOYABLE cue),
  ens_dp2_const : both of the above,
  vitl_v6_oof : ViT-L + the session-2 out-of-fold V6 head prediction (U regime, spec C, R0, seed 0), only where an OOF value exists for the view.
Also: error complementarity (corr of per-view oracle-scale errors between models, within family), oracle headroom, fraction of views where DP2 is the best single model.
Deployability label NON_DEPLOYABLE is retained (the cue uses GT-valid pixel locations). Dev views only; exploratory evidence, not confirmation.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from ..common import aggregate as AG, runtime as RT, stage as ST, stats
from ..launch import preflight as PF
from . import dp2_cached as DP


def _oof(campaign, exp='V6S2-07base_family_A.vitl_U', key='C|R0|0|'):
    p = Path(campaign) / 'session2' / 'experiments' / exp / 'per_view_predictions.npz'
    if not p.exists():
        return {}
    z = np.load(p)
    ids = z['view_id']
    out = {}
    for k in z.files:
        if k.startswith(key):
            for i, v in zip(z[k][0].astype(int), z[k][1]):
                out[str(ids[i])] = float(v)
    return out


def run(campaign, scratch, n_boot=1000):
    views, n_ids = DP.load_views(campaign, scratch)
    rows = DP.build(views)
    fam = np.array([r['view']['family'] for r in rows])
    g = np.array([r['view']['gkey'] for r in rows])
    cue = np.array([r['cue_raw'] for r in rows])
    ys = {m: np.array([r['ystar_members'][m] for r in rows]) for m in ('A.vitl', 'foundationgeo')}
    ys['dp2'] = np.array([r['ystar_cue_model'] for r in rows])
    ys['ens'] = np.array([r['ystar_ens'] for r in rows])
    oof = _oof(campaign)
    n = len(rows)

    def ar(logD, y):
        return np.array([stats.absrel(logD(r)[r['ok']], r['view']['gt'][r['ok']], float(y[i])) for i, r in enumerate(rows)])
    arms = {'vitl_raw': ar(lambda r: r['view']['A.vitl'], np.zeros(n)), 'fg_raw': ar(lambda r: r['view']['foundationgeo'], np.zeros(n)),
            'dp2_raw': ar(lambda r: r['view']['depthpro2-l'], np.zeros(n)), 'ens_raw': ar(lambda r: r['ens'], np.zeros(n)), 'ens_oracle_scale': ar(lambda r: r['ens'], ys['ens'])}
    const = np.zeros(n); beta_shift = np.zeros(n); betas = {}
    for f in np.unique(fam):
        tr, te = (fam != f) & np.isfinite(cue), fam == f
        const[te] = float(np.median(ys['ens'][tr]))
        cm = cue[tr].mean()
        b = float(((ys['ens'][tr] - np.median(ys['ens'][tr])) * (cue[tr] - cm)).sum() / ((cue[tr] - cm) ** 2).sum())
        betas[f] = b
        beta_shift[te] = np.where(np.isfinite(cue[te]), b * (cue[te] - cm), 0.0)
    arms['ens_const'] = ar(lambda r: r['ens'], const)
    arms['ens_dp2'] = ar(lambda r: r['ens'], beta_shift)
    arms['ens_dp2_const'] = ar(lambda r: r['ens'], const + beta_shift)
    have = np.array([r['view']['view_id'] in oof for r in rows])
    v6 = np.array([oof.get(r['view']['view_id'], np.nan) for r in rows])
    arms['vitl_v6_oof'] = np.where(have, ar(lambda r: r['view']['A.vitl'], np.nan_to_num(v6)), np.nan)

    def table(new_key, base_key):
        base, new = arms[base_key], arms[new_key]
        ok = np.isfinite(base) & np.isfinite(new)
        ft = AG.family_table(base[ok], new[ok], fam[ok], g[ok], n_boot)
        agg = AG.aggregate(base[ok], new[ok], fam[ok], g[ok], n_boot)
        return {'n_views': int(ok.sum()), 'families': [vars(f) | {'adequate': f.adequate} for f in ft], 'aggregate_adequate': agg}
    per_fam_abs = {f: {k: (float(np.nanmean(v[fam == f])) if np.isfinite(v[fam == f]).any() else None) for k, v in arms.items()} for f in np.unique(fam)}
    err = {}
    for a, b in (('A.vitl', 'foundationgeo'), ('A.vitl', 'dp2'), ('foundationgeo', 'dp2')):
        x, y = (stats.within_group_demean(ys[k], fam) for k in (a, b))
        err[f'{a}~{b}'] = float(np.corrcoef(x, y)[0, 1])
    best = np.argmin(np.vstack([arms['vitl_raw'], arms['fg_raw'], arms['dp2_raw']]), axis=0)
    out = {'deployability': DP.NON_DEPLOYABLE, 'n_views': n, 'n_dev_views_in_manifests': n_ids, 'families': {f: int((fam == f).sum()) for f in np.unique(fam)},
           'n_groups': {f: int(len(np.unique(g[fam == f]))) for f in np.unique(fam)}, 'per_family_mean_absrel': per_fam_abs,
           'pooled_mean_absrel': {k: float(np.nanmean(v)) for k, v in arms.items()}, 'betas_lofo': betas,
           'vs_ens_raw': {k: table(k, 'ens_raw') for k in ('ens_const', 'ens_dp2', 'ens_dp2_const', 'vitl_raw', 'fg_raw', 'dp2_raw')},
           'dp2_cue_vs_const': table('ens_dp2_const', 'ens_const'), 'v6_oof_vs_vitl_raw': table('vitl_v6_oof', 'vitl_raw'),
           'within_family_corr_of_oracle_scale_errors': err, 'frac_best_single_model': {m: float(np.mean(best == i)) for i, m in enumerate(('vitl', 'fg', 'dp2'))},
           'oracle_headroom_ens_scalar': {f: float(np.mean(arms['ens_raw'][fam == f]) - np.mean(arms['ens_oracle_scale'][fam == f])) for f in np.unique(fam)},
           'headroom_recovered_fraction': {k: {f: float((np.mean(arms['ens_raw'][fam == f]) - np.mean(arms[k][fam == f])) / max(np.mean(arms['ens_raw'][fam == f]) - np.mean(arms['ens_oracle_scale'][fam == f]), 1e-9)) for f in np.unique(fam)} for k in ('ens_const', 'ens_dp2', 'ens_dp2_const')},
           'n_v6_oof_views': int(have.sum()),
           'notes': ['dev views only (exploratory); families with < 20 scene groups are unresolved and excluded from aggregates', 'constant = median oracle scale of the other families (leave-one-family-out); no outer-family value enters',
                     'cue computed at GT-valid pixel locations: NON_DEPLOYABLE; a deployable cue needs Depth Pro 2 to be re-run at GT-independent locations (weights deleted; not authorised)']}
    return out


def main(argc, *argv):
    sys.dont_write_bytecode = True
    ap = argparse.ArgumentParser()
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(argv[1:argc])
    if not a.execute:
        print('PLAN: per-family AbsRel of ViT-L raw / FoundationGeo raw / DP2 raw / ensemble / constant / DP2-cue / V6 OOF on the dev views with cached DP2. Not executed.')
        return 0
    ok, rep = PF.preflight(['cpu_analysis'])
    if not ok:
        print(json.dumps(rep, indent=1)); print('PREFLIGHT FAILED'); return 2
    man = RT.campaign() / 'manifests'
    h = ST.begin('pc0_ext', {f'manifest_{f}': man / f'cache_{f}.jsonl' for f in ('A.vitl', 'foundationgeo', 'depthpro2-l')} | {'n_boot': a.n_boot}, force=a.force,
                 config={'kind': 'pc0_extended', 'deployability': DP.NON_DEPLOYABLE, 'mock': RT.is_mock()})
    if h.skip:
        print('pc0_ext: already complete; nothing recomputed')
        return 0
    try:
        res = run(RT.campaign(), RT.scratch(), a.n_boot)
        ST.atomic_write_text(h.path / 'results.json', json.dumps(res, indent=1, default=float))
        h.finish(n_views=res['n_views'])
    except BaseException as e:
        h.fail(f'{type(e).__name__}: {e}')
        raise
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
