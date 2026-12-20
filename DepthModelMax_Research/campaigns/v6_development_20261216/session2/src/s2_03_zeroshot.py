"""V6S2-03: ZERO-SHOT transfer of the UNCHANGED session-1 checkpoints to newly acquired domains (no training on any of these images).
Usage: s2_03_zeroshot.py datasets=arkitscenes[,tum] [buckets=train,dev] [tag=V6S2-03]
Compares: unmodified foundation, session-1 V6 head, session-1 train-constant calibration (recomputed from the session-1 train bucket), untrained ViT-L+FoundationGeo
geometric-mean ensemble. Known and unknown camera separately. Writes per-view csv + json summary."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))


def main(argc, *argv):
    import numpy as np
    import pandas as pd
    import torch
    from depthModelMax.v6 import campaign as C, cachedata as cd, s2cohort as S2, robust as R
    o = dict(a.split('=', 1) for a in argv[1:argc])
    dsets = tuple(o.get('datasets', 'arkitscenes').split(','))
    buckets = tuple(o.get('buckets', 'train,dev').split(','))
    assert 'final' not in buckets and 'confirm' not in buckets
    tag = o.get('tag', 'V6S2-03')
    out = C.CAMPAIGN / 'session2' / 'experiments' / f'{tag}_zeroshot_{"+".join(dsets)}'
    out.mkdir(parents=True, exist_ok=True)
    names = ('A.vitb', 'A.vitl', 'foundationgeo')
    cos = {f: S2.Cohort2(f, views=('orig',), buckets=buckets, datasets=dsets, load_tokens=False) for f in names}
    ref = {f: cd.Cohort(f, views=('orig',), buckets=('train',)) for f in names}
    for f in names[1:]:
        assert (cos[f].view_id == cos[names[0]].view_id).all(), 'cohort mismatch'
    summary, rows_all = {}, []
    for regime in ('U', 'K'):
        for f in names:
            co = cos[f]
            blob = torch.load(C.CAMPAIGN / 'checkpoints' / f'v6_scalehead_{f}.pt', map_location='cpu', weights_only=True)
            logD = R.logD_of(co, regime)
            ystar = cd.oracle_log_scale(logD, co.gt)
            yhat = R.apply_v6_checkpoint(co, blob, regime)
            rf = ref[f]
            lr = R.logD_of(rf, regime)
            ys_r = cd.oracle_log_scale(lr, rf.gt)
            const = R.best_constant(lr, rf.gt, np.isfinite(ys_r))
            base = cd.absrel_rows(logD, co.gt)
            ar = {'base': base, 'v6': cd.absrel_rows(logD, co.gt, yhat), 'const': cd.absrel_rows(logD, co.gt, const), 'oracle_scale': cd.absrel_rows(logD, co.gt, np.where(np.isfinite(ystar), ystar, 0))}
            if f == 'A.vitl':          # untrained ViT-L + FoundationGeo geometric-mean ensemble, same pixels
                lf = R.logD_of(cos['foundationgeo'], regime)
                ar['ens_vitl_fg'] = cd.absrel_rows(0.5 * (logD + lf), co.gt)
            G = R.geom(co, regime)
            res = ystar - yhat
            fam_stats = {}
            for name in ar:
                if name in ('base', 'oracle_scale'):
                    continue
                rows, agg = R.cluster_boot(base, ar[name], co.family, co.gkey, np.ones(len(co), bool), n=500)
                fam_stats[name] = {'per_family': rows, 'aggregate': agg}
            ok = np.isfinite(ystar)
            diag = {'const_logscale': const, 'corr_yhat_ystar': float(np.corrcoef(yhat[ok], ystar[ok])[0, 1]), 'sign_agreement': float(np.mean(np.sign(yhat[ok]) == np.sign(ystar[ok]))),
                    'mean_oracle_logscale(ystar)': float(ystar[ok].mean()), 'mean_pred_logscale': float(yhat[ok].mean()), 'residual_scale_bias(mean ystar-yhat)': float(res[ok].mean()),
                    'residual_rmse': float(np.sqrt(np.mean(res[ok] ** 2))), 'rmse_if_identity': float(np.sqrt(np.mean(ystar[ok] ** 2))),
                    'frac_images_improved_v6': float(np.mean(ar['v6'] < base)), 'feature_corr_with_residual': {n: float(np.corrcoef(G[ok, i], res[ok])[0, 1]) if G[ok, i].std() > 1e-9 else None for i, n in enumerate(R.GEO)},
                    'per_family_oracle_fraction_recovered': {fm: float((base[co.family == fm].mean() - ar['v6'][co.family == fm].mean()) / (base[co.family == fm].mean() - ar['oracle_scale'][co.family == fm].mean())) for fm in np.unique(co.family)},
                    'worst5_views_v6': [{'id': co.view_id[i], 'base': float(base[i]), 'v6': float(ar['v6'][i])} for i in np.argsort(-(ar['v6'] - base))[:5]]}
            summary[f'{f}_{regime}'] = {'n_views': len(co), 'diagnostics': diag, 'stats': fam_stats}
            for i in range(len(co)):
                rows_all.append({'foundation': f, 'regime': regime, 'view_id': co.view_id[i], 'family': co.family[i], 'group': co.gkey[i], 'bucket': co.bucket[i], 'ystar': ystar[i], 'yhat_v6': yhat[i],
                                 **{f'absrel_{k}': v[i] for k, v in ar.items()}})
            v6 = fam_stats['v6']['aggregate']['all']
            print(f, regime, 'n', len(co), 'base %.4f v6 %.4f (%.1f%% [%.1f,%.1f]) const %.1f%%' % (
                np.mean(base), np.mean(ar['v6']), 100 * v6['rel'], 100 * v6['ci_lo'], 100 * v6['ci_hi'], 100 * fam_stats['const']['aggregate']['all']['rel']),
                'corr %.2f sign %.2f' % (diag['corr_yhat_ystar'], diag['sign_agreement']), flush=True)
    pd.DataFrame(rows_all).to_csv(out / 'per_view.csv', index=False)
    C.save_json(out / 'summary.json', summary)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
