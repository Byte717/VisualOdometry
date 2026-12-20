"""R01 — read-only re-analysis of EXISTING V6 per-view outputs (no caches, no GT pixels, no models, no final partition).

Inputs (all read-only, session-1 records):
  experiments/V607_newcohort_ladder/per_view.csv      dev views: oracle log scale y* (unknown / known camera) for 4 foundations
  experiments/V603_camera_<F>/predictions.npz         log f_true ('F_true') and the foundation solver's log f ('A_geometric(solver)')
  experiments/V604[noaug]_scale_<F>_<U|K>/predictions.npz   y* and head predictions y_hat (train + dev [+ crops for ViT-B])
  manifests/cache_<F>.jsonl                            view metadata (dataset, camera, group, bucket, view, crop_frac)
Outputs: independent_theory_review/data/r01_*.csv|json

Quantities (per view v, domain d(v)):
  y*_U(v), y*_K(v)  AbsRel-optimal log scale of the base depth (unknown / known camera)     [log units]
  e_cam(v) = y*_U(v) - y*_K(v)  the part of the scale error caused by the camera solve
  dlogf(v) = log f_solver(v) - log f_true(v)
  MSE decomposition of a predictor y_hat:  mean_v (y_hat - y*)^2 = sum_d w_d (mean_d(y_hat - y*))^2 + sum_d w_d var_d(y_hat - y*)
                                            = 'offset' term + 'within-domain' term, w_d = n_d / n.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CAMP = HERE.parent
OUT = HERE / 'data'


def manifest(f):
    import pandas as pd
    rows = [json.loads(l) for l in (CAMP / 'manifests' / f'cache_{f}.jsonl').read_text().splitlines()]
    m = pd.DataFrame(rows)
    m = m[~m.get('failed', False).fillna(False).astype(bool)] if 'failed' in m else m
    m['domain'] = ['av2' if d == 'av2' else 'sun_' + c.split('/')[1] for d, c in zip(m.dataset, m.camera_id)]
    return m.set_index('view_id')


def anova(y, g):
    import numpy as np
    y, g = np.asarray(y, float), np.asarray(g)
    mu = y.mean()
    between = sum((g == k).sum() * (y[g == k].mean() - mu) ** 2 for k in np.unique(g)) / len(y)
    total = y.var()
    return float(between / total) if total > 0 else float('nan'), float(np.sqrt(total)), float(np.sqrt(total - between))


def mse_decomp(yhat, ystar, dom):
    import numpy as np
    r = yhat - ystar
    off = within = 0.0
    for d in np.unique(dom):
        k = dom == d
        w = k.mean()
        off += w * r[k].mean() ** 2
        within += w * r[k].var()
    return float(off), float(within)


def main(argc: int, *argv: str) -> int:
    import numpy as np
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    pv = pd.read_csv(CAMP / 'experiments' / 'V607_newcohort_ladder' / 'per_view.csv')
    res = {}

    # (1) variance decomposition of the oracle log scale on dev, per foundation and camera regime
    rows = []
    for (f, cam), d in pv.groupby(['foundation', 'camera']):
        y = d.log_scale_star.values
        eta, sd_tot, sd_within = anova(y, d.domain.values)
        row = {'foundation': f, 'camera': cam, 'n': len(d), 'sd_total': sd_tot, 'sd_within_domain': sd_within, 'eta2_between_domain': eta}
        for dom, dd in d.groupby('domain'):
            row[f'mean_{dom}'] = float(dd.log_scale_star.mean())
            row[f'sd_{dom}'] = float(dd.log_scale_star.std())
        # scene-group share within domain (groups nested in domains)
        gg = d.domain + '|' + d.group.astype(str)
        eta_g, _, sd_wg = anova(y, gg.values)
        row['eta2_between_scene_group'] = eta_g
        row['sd_within_scene_group'] = sd_wg
        rows.append(row)
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / 'r01_ystar_variance_decomposition_dev.csv', index=False)

    # (2) cross-foundation agreement of domain offsets (known camera) and within-domain correlation of y*
    piv = pv[pv.camera == 'known'].pivot_table(index=['view_id', 'domain'], columns='foundation', values='log_scale_star').reset_index()
    fnd = ['A.vitb', 'A.vitl', 'foundationgeo', 'depthpro2-l']
    corr_rows = []
    for i, a in enumerate(fnd):
        for b in fnd[i + 1:]:
            ok = np.isfinite(piv[a]) & np.isfinite(piv[b])
            x, y, dm = piv[a][ok].values, piv[b][ok].values, piv.domain[ok].values
            xm = np.array([x[dm == k].mean() for k in dm]); ym = np.array([y[dm == k].mean() for k in dm])
            doms = np.unique(dm)
            corr_rows.append({'a': a, 'b': b, 'pooled_corr': float(np.corrcoef(x, y)[0, 1]),
                              'within_domain_corr': float(np.corrcoef(x - xm, y - ym)[0, 1]),
                              'domain_mean_corr(5 pts)': float(np.corrcoef([x[dm == k].mean() for k in doms], [y[dm == k].mean() for k in doms])[0, 1])})
    pd.DataFrame(corr_rows).to_csv(OUT / 'r01_cross_foundation_ystar_known.csv', index=False)

    # (3) camera part of the error and empirical focal elasticity  e_cam ~ -eps * dlogf
    el_rows = []
    for f in ('A.vitb', 'A.vitl', 'foundationgeo'):
        z = np.load(CAMP / 'experiments' / f'V603_camera_{f}' / 'predictions.npz')
        cam = pd.DataFrame({'view_id': z['view_id'], 'logf_true': z['F_true'], 'logf_solver': z['A_geometric(solver)']}).set_index('view_id')
        d = pv[pv.foundation == f].pivot_table(index=['view_id', 'domain'], columns='camera', values='log_scale_star').reset_index().set_index('view_id')
        d = d.join(cam, how='inner')
        d['e_cam'] = d['unknown'] - d['known']
        d['dlogf'] = d['logf_solver'] - d['logf_true']
        ok = np.isfinite(d.e_cam) & np.isfinite(d.dlogf)
        d = d[ok]
        slope = np.polyfit(d.dlogf, d.e_cam, 1)
        dm = d.groupby('domain')[['e_cam', 'dlogf']].transform('mean')
        xs, ys = (d.dlogf - dm.dlogf).values, (d.e_cam - dm.e_cam).values
        within_slope = float((xs * ys).sum() / (xs ** 2).sum())
        row = {'foundation': f, 'n': len(d), 'pooled_slope_ecam_on_dlogf': float(slope[0]), 'pooled_intercept': float(slope[1]),
               'within_domain_slope': within_slope, 'corr': float(np.corrcoef(d.dlogf, d.e_cam)[0, 1]),
               'sd_e_cam': float(d.e_cam.std()), 'sd_ystar_known': float(d['known'].std()), 'sd_ystar_unknown': float(d['unknown'].std()),
               'cov_share_ecam_in_var_ystarU': float(np.cov(d.e_cam, d['unknown'])[0, 1] / d['unknown'].var()),
               'mean_dlogf': float(d.dlogf.mean()), 'sd_dlogf': float(d.dlogf.std())}
        for dom, dd in d.groupby('domain'):
            row[f'mean_dlogf_{dom}'] = float(dd.dlogf.mean())
            row[f'mean_ecam_{dom}'] = float(dd.e_cam.mean())
        el_rows.append(row)
        d.reset_index()[['view_id', 'domain', 'unknown', 'known', 'e_cam', 'dlogf']].to_csv(OUT / f'r01_camera_error_per_view_{f}.csv', index=False)
    pd.DataFrame(el_rows).to_csv(OUT / 'r01_focal_elasticity.csv', index=False)

    # (4) what the in-domain V6 head actually corrects: offset vs within-domain error (dev, and train in-sample)
    head_rows = []
    for f in ('A.vitb', 'A.vitl', 'foundationgeo'):
        m = manifest(f)
        for reg in ('U', 'K'):
            p = CAMP / 'experiments' / (f'V604noaug_scale_{f}_{reg}' if f == 'A.vitb' else f'V604_scale_{f}_{reg}') / 'predictions.npz'
            z = np.load(p)
            df = pd.DataFrame({'view_id': z['view_id'], 'ystar': z['ystar'], 'yhat': z['S_mlp_GP_seedmean'], 'const': z['S0_train_constant'],
                               'dprior': z['S0_domain_prior(PRIVILEGED)']}).set_index('view_id').join(m[['domain', 'bucket', 'view', 'group']], how='inner')
            for part in ('train', 'dev'):
                d = df[(df.bucket == part) & (df.view == 'orig') & np.isfinite(df.ystar)]
                ys, yh, dm = d.ystar.values, d.yhat.values, d.domain.values
                row = {'foundation': f, 'regime': reg, 'partition': part, 'n': len(d)}
                for name, pred in (('identity', np.zeros_like(ys)), ('train_constant', d.const.values), ('domain_prior_PRIV', d.dprior.values), ('V6_head', yh)):
                    o, w = mse_decomp(pred, ys, dm)
                    row[f'{name}_offset_mse'] = o
                    row[f'{name}_within_mse'] = w
                # within-domain correlation of head and oracle, and share of head variance explained by domain
                ymean = pd.Series(ys).groupby(dm).transform('mean').values
                hmean = pd.Series(yh).groupby(dm).transform('mean').values
                row['head_within_domain_corr'] = float(np.corrcoef(yh - hmean, ys - ymean)[0, 1])
                row['head_eta2_between_domain'] = anova(yh, dm)[0]
                row['ystar_eta2_between_domain'] = anova(ys, dm)[0]
                # within-domain regression slope of oracle on head (1 = calibrated, <1 = over-confident)
                xs = yh - hmean
                row['within_slope_ystar_on_head'] = float(((xs) * (ys - ymean)).sum() / (xs ** 2).sum())
                head_rows.append(row)
    pd.DataFrame(head_rows).to_csv(OUT / 'r01_head_offset_vs_within.csv', index=False)

    # (5) crop/zoom equivariance of the ViT-B heads (orig vs synthetic crop of the same view; true depth identical at shared pixels)
    eq_rows = []
    m = manifest('A.vitb')
    for tag in ('V604noaug', 'V604'):
        for reg in ('U', 'K'):
            z = np.load(CAMP / 'experiments' / f'{tag}_scale_A.vitb_{reg}' / 'predictions.npz')
            df = pd.DataFrame({'view_id': z['view_id'], 'ystar': z['ystar'], 'yhat': z['S_mlp_GP_seedmean']}).set_index('view_id').join(
                m[['domain', 'bucket', 'view', 'id', 'crop_frac']], how='inner')
            o = df[df.view == 'orig'].reset_index().set_index('id')
            c = df[df.view == 'crop'].reset_index().set_index('id')
            j = c.join(o[['ystar', 'yhat']], rsuffix='_orig', how='inner')
            j = j[np.isfinite(j.ystar) & np.isfinite(j.ystar_orig)]
            jj = j.reset_index()[['id', 'domain', 'bucket', 'crop_frac', 'ystar', 'ystar_orig', 'yhat', 'yhat_orig']]
            jj.to_csv(OUT / f'r01_crop_pairs_vitb_{tag}_{reg}.csv', index=False)
            for part in ('train', 'dev'):
                d = j[j.bucket == part]
                dys = d.ystar - d.ystar_orig            # how the oracle correction must change under the zoom
                dyh = d.yhat - d.yhat_orig              # how the head's correction changes
                lk = -np.log(d.crop_frac)               # log zoom factor k = 1/crop_frac
                eq_rows.append({'head': f'{tag}(aug={"0" if tag.endswith("noaug") else "1"})', 'regime': reg, 'partition': part, 'n_pairs': len(d),
                                'mean_dystar': float(dys.mean()), 'sd_dystar': float(dys.std()), 'corr_dystar_logzoom': float(np.corrcoef(dys, lk)[0, 1]),
                                'slope_dystar_on_logzoom': float(np.polyfit(lk, dys, 1)[0]),
                                'mean_dyhat': float(dyh.mean()), 'sd_dyhat': float(dyh.std()), 'corr_dyhat_dystar': float(np.corrcoef(dyh, dys)[0, 1]),
                                'rmse_equivariance_violation': float(np.sqrt(np.mean((dyh - dys) ** 2))), 'rmse_if_head_ignores_zoom': float(np.sqrt(np.mean(dys ** 2))),
                                'rmse_crop_resid': float(np.sqrt(np.mean((d.yhat - d.ystar) ** 2))), 'rmse_orig_resid': float(np.sqrt(np.mean((d.yhat_orig - d.ystar_orig) ** 2)))})
    pd.DataFrame(eq_rows).to_csv(OUT / 'r01_crop_equivariance_vitb.csv', index=False)

    # (6) LODO summary from V613: is the failure an offset problem? compare head vs constant on held-out units
    lo = pd.read_csv(CAMP / 'experiments' / 'V613_lodo_nn' / 'lodo_nn.csv')
    lo = lo[~lo.held_out.str.startswith('sunrgbd')]
    lo['head_minus_constant_pp'] = 100 * (lo.model - lo.train_constant) / lo.baseline
    lo['head_better_than_constant'] = lo.model < lo.train_constant
    lo.to_csv(OUT / 'r01_lodo_head_vs_constant.csv', index=False)
    res['lodo_units'] = int(len(lo))
    res['lodo_head_better_than_constant'] = int(lo.head_better_than_constant.sum())
    res['lodo_head_better_than_baseline'] = int((lo.model < lo.baseline).sum())
    res['lodo_constant_better_than_baseline'] = int((lo.train_constant < lo.baseline).sum())
    (OUT / 'r01_summary.json').write_text(json.dumps(res, indent=1))
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(t1.round(4).to_string())
    print(pd.DataFrame(corr_rows).round(3).to_string())
    print(pd.DataFrame(el_rows).round(4).T.to_string())
    print(pd.DataFrame(head_rows).round(4).T.to_string())
    print(pd.DataFrame(eq_rows).round(4).T.to_string())
    print(res)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
