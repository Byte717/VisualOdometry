"""V603 (Gate C): camera (focal) estimation from frozen foundation features, and its effect on metric depth.

Usage: v603_camera.py FOUNDATION [tag=V603]
Targets: y = log f_true (MoGe focal convention, fed grid). Estimators A..F as in RULES section 8. Train: bucket 'train' views (orig + synthetic crops).
Evaluation (development bucket only; confirm is never used here): all dev originals; held-out AV2 rear cameras; synthetic-zoom dev crops;
leave-one-dataset-out (train AV2 -> test SUN, train SUN -> test AV2). Depth effect: AbsRel of D0(f_hat) at the stored lidar/depth pixels, both raw
and after the per-view AbsRel-optimal scalar (isolates the camera effect on geometry from the scale effect).
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))


def main(argc, *argv):
    import numpy as np
    import pandas as pd
    from depthModelMax.v6 import campaign as C, cachedata as cd, heads
    fname = argv[1]
    tag = dict(a.split('=', 1) for a in argv[2:argc]).get('tag', 'V603')
    out = C.CAMPAIGN / 'experiments' / f'{tag}_camera_{fname}'
    out.mkdir(parents=True, exist_ok=True)
    co = cd.Cohort(fname, views=('orig', 'crop'), buckets=('train', 'dev'))
    dp2 = {}
    p = C.CAMPAIGN / 'manifests' / 'dp2focal.jsonl'
    if p.exists():
        for l in p.read_text().splitlines():
            r = json.loads(l); dp2[r['view_id']] = r['log_focal_moge']
    has_dp2 = all(v in dp2 for v in co.view_id)
    log_f_dp2 = np.array([dp2.get(v, np.nan) for v in co.view_id])
    y = co.log_f_true
    tr = co.bucket == 'train'
    dev = co.bucket == 'dev'
    pooled = np.concatenate([co.enc_cls, co.enc_mean], 1)
    grid = co.enc_grid.reshape(len(co), -1)
    log_f_u = co.log_f_u

    def feats(kind):
        if kind == 'pooled':
            return pooled
        if kind == 'grid':
            return grid
        if kind == 'geo+dp2':
            return np.stack([log_f_u, log_f_dp2], 1)
        if kind == 'geo+dp2+pooled':
            return np.concatenate([np.stack([log_f_u, log_f_dp2], 1), pooled], 1)
        if kind == 'geo+pooled':
            return np.concatenate([log_f_u[:, None], pooled], 1)
        raise ValueError(kind)

    def fit_predict(kind, train_mask, target, base=None):
        X = feats(kind)
        t = y - (0 if base is None else base) if target == 'residual' else y
        m = heads.Ridge().fit(X[train_mask], t[train_mask], co.group[train_mask])
        pred = m.predict(X)
        return (pred + (0 if base is None else base) if target == 'residual' else pred), m.alpha

    est = {'F_true': y.copy(), 'A_geometric(solver)': log_f_u.copy(), 'prior_constant': np.full(len(co), y[tr].mean())}
    alphas = {}
    est['B_pooled_ridge'], alphas['B'] = fit_predict('pooled', tr, 'direct')
    est['B_pooled_ridge_residual_on_A'], alphas['B_res'] = fit_predict('pooled', tr, 'residual', base=log_f_u)
    est['C_spatial_grid_ridge'], alphas['C'] = fit_predict('grid', tr, 'direct')
    est['C_spatial_grid_ridge_residual_on_A'], alphas['C_res'] = fit_predict('grid', tr, 'residual', base=log_f_u)
    if has_dp2:
        est['D_depthpro2_focal'] = log_f_dp2.copy()
        est['E_A+D_linear'], alphas['E1'] = fit_predict('geo+dp2', tr, 'direct')
        est['E_A+D+pooled'], alphas['E2'] = fit_predict('geo+dp2+pooled', tr, 'residual', base=log_f_u)
    est['E_A+pooled'], alphas['E3'] = fit_predict('geo+pooled', tr, 'residual', base=log_f_u)

    sets = {'dev_all_orig': dev & (co.view == 'orig'), 'dev_av2': dev & (co.view == 'orig') & (co.dataset == 'av2'),
            'dev_sun': dev & (co.view == 'orig') & (co.dataset == 'sunrgbd'),
            'dev_heldout_cameras(av2 rear)': dev & (co.view == 'orig') & co.heldout_camera,
            'dev_synthetic_zoom_crops': dev & (co.view == 'crop')}
    rows = []
    base_u = cd.absrel_rows(co.logD_u, co.gt)
    for name, pred in est.items():
        base = co.logD_at_focal(pred)
        ar_raw = cd.absrel_rows(base, co.gt)
        y_or = cd.oracle_log_scale(base, co.gt)
        ar_or = cd.absrel_rows(base, co.gt, y_or)
        for sname, m in sets.items():
            if not m.any():
                continue
            err = pred[m] - y[m]
            comp_raw, per = cd.per_domain_composite(ar_raw[m], co.domain[m])
            comp_or, _ = cd.per_domain_composite(ar_or[m], co.domain[m])
            rows.append({'estimator': name, 'eval_set': sname, 'n': int(m.sum()), 'rmse_logf': float(np.sqrt((err ** 2).mean())), 'bias_logf': float(err.mean()),
                         'mae_logf': float(np.abs(err).mean()), 'corr': heads.corr(pred[m], y[m]),
                         'within_domain_corr': float(np.nanmean([heads.corr(pred[m & (co.domain == d)], y[m & (co.domain == d)]) for d in np.unique(co.domain[m])])),
                         'absrel_raw_composite': comp_raw, 'absrel_after_oracle_scale_composite': comp_or,
                         **{f'absrel_raw_{d}': v for d, v in per.items()}})
    # leave-one-dataset-out (train on one dataset's train views, test on the other's dev originals)
    for src, dst in (('av2', 'sunrgbd'), ('sunrgbd', 'av2')):
        trm = tr & (co.dataset == src)
        tem = dev & (co.view == 'orig') & (co.dataset == dst)
        for kind, tgt, nm in (('pooled', 'direct', 'B_pooled'), ('pooled', 'residual', 'B_pooled_res'), ('grid', 'residual', 'C_grid_res'), ('geo+pooled', 'residual', 'E_A+pooled')):
            pred, _ = fit_predict(kind, trm, tgt, base=log_f_u if tgt == 'residual' else None)
            err = pred[tem] - y[tem]
            base = co.logD_at_focal(pred)
            comp_raw, _ = cd.per_domain_composite(cd.absrel_rows(base, co.gt)[tem], co.domain[tem])
            rows.append({'estimator': nm, 'eval_set': f'LODO train {src} -> dev {dst}', 'n': int(tem.sum()), 'rmse_logf': float(np.sqrt((err ** 2).mean())),
                         'bias_logf': float(err.mean()), 'mae_logf': float(np.abs(err).mean()), 'corr': heads.corr(pred[tem], y[tem]), 'absrel_raw_composite': comp_raw})
        pr = np.full(len(co), y[trm].mean())
        err = pr[tem] - y[tem]
        rows.append({'estimator': 'prior_constant', 'eval_set': f'LODO train {src} -> dev {dst}', 'n': int(tem.sum()), 'rmse_logf': float(np.sqrt((err ** 2).mean())), 'bias_logf': float(err.mean())})
        err = log_f_u[tem] - y[tem]
        rows.append({'estimator': 'A_geometric(solver)', 'eval_set': f'LODO train {src} -> dev {dst}', 'n': int(tem.sum()), 'rmse_logf': float(np.sqrt((err ** 2).mean())), 'bias_logf': float(err.mean())})
    df = pd.DataFrame(rows)
    df.to_csv(out / 'camera_results.csv', index=False)
    np.savez_compressed(out / 'predictions.npz', view_id=co.view_id, y=y, **{k: v for k, v in est.items()})
    C.save_json(out / 'config.json', {'foundation': fname, 'alphas': alphas, 'n_train_views': int(tr.sum()), 'n_dev_views': int(dev.sum()), 'has_dp2': bool(has_dp2),
                                      'solver': 'lm', 'cv': 'grouped 5-fold on scene groups', 'seed': 0})
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(df[df.eval_set == 'dev_all_orig'][['estimator', 'n', 'rmse_logf', 'bias_logf', 'corr', 'within_domain_corr', 'absrel_raw_composite', 'absrel_after_oracle_scale_composite']].round(4).to_string())
    print(df[df.eval_set.str.startswith('LODO')][['estimator', 'eval_set', 'rmse_logf', 'bias_logf', 'corr', 'absrel_raw_composite']].round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
