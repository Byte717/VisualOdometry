"""Render every table of V6_DEVELOPMENT_REPORT.md from experiment CSVs (no hand-typed numbers) -> report_tables/*.md and report_tables/numbers.json."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
FOUND = ['A.vitb', 'A.vitl', 'foundationgeo']
DOM5 = ['av2', 'sun_kv1', 'sun_kv2', 'sun_realsense', 'sun_xtion']


def md(df, floats=4):
    import pandas as pd
    cols = list(df.columns)
    out = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append('' if v != v else f'{v:.{floats}f}')
            else:
                cells.append(str(v))
        out.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


def pct(x):
    return f'{x * 100:+.1f}%'


def main(argc, *argv):
    import numpy as np
    import pandas as pd
    from depthModelMax.v6 import campaign as C
    E, T = C.CAMPAIGN / 'experiments', C.CAMPAIGN / 'report_tables'
    T.mkdir(exist_ok=True)
    nums = {}

    def first(*names):
        for n in names:
            if (E / n).exists():
                return E / n
        raise FileNotFoundError(names)

    # T1 exposed benchmark
    t = pd.read_csv(E / 'V601_gateA' / 'composite_table.csv')
    cols = ['protocol', 'model', 'camera', 'n_images', 'composite_raw', 'composite_median_aligned', 'composite_scale', 'composite_scale_shift', 'composite_inv_affine', 'composite_sp_global', 'composite_sp_spatial', 'invalid_gt_px_frac', 'forward_s_mean']
    (T / 't1_exposed_ladder.md').write_text(md(t[cols].rename(columns=lambda c: c.replace('composite_', '')).round(4)))
    (T / 't1b_exposed_per_domain_raw.md').write_text(md(t[['protocol', 'model', 'camera'] + [f'{d}_raw' for d in ['nyu', 'diode_indoor', 'diode_outdoor', 'kitti', 'eth3d']]].round(4)))
    (T / 't1c_exposed_other_metrics.md').write_text(md(t[['protocol', 'model', 'camera', 'composite_sq_rel', 'composite_rmse', 'composite_mae', 'composite_d1', 'median_log_scale']].round(4)))
    p = pd.read_csv(E / 'V601_gateA' / 'paired_vs_Avitl.csv')
    p['rel_change'] = p.rel_change.map(pct); p['CI95'] = [f'[{a * 100:+.1f}, {b * 100:+.1f}]' for a, b in zip(p.ci_lo, p.ci_hi)]
    (T / 't2_exposed_paired.md').write_text(md(p[['protocol', 'camera', 'model', 'metric', 'rel_change', 'CI95']]))
    (T / 't3_solver.md').write_text(md(pd.read_csv(E / 'V601_gateA' / 'solver_lm_vs_robust.csv').round(5)))
    # native
    npath = E / 'V601_gateA' / 'native'
    # T4 new-cohort ladder
    L = pd.read_csv(E / 'V607_newcohort_ladder' / 'composite.csv')
    keep = ['foundation', 'camera', 'n_views', 'composite_raw', 'composite_median_aligned', 'composite_scale', 'composite_scale_shift', 'composite_inv_affine', 'composite_sp_global', 'composite_sp_spatial']
    (T / 't4_newcohort_ladder.md').write_text(md(L[keep].rename(columns=lambda c: c.replace('composite_', '')).round(4)))
    (T / 't4b_newcohort_per_domain.md').write_text(md(L[['foundation', 'camera'] + [f'{d}_raw' for d in DOM5]].round(4)))
    U = L[L.camera == 'unknown'].set_index('foundation')
    R = []
    for x in FOUND:
        for comp in FOUND + ['depthpro2-l']:
            if comp == x:
                continue
            e0, ef, eo = U.loc[x, 'composite_raw'], U.loc[comp, 'composite_raw'], U.loc[x, 'composite_scale']
            R.append({'baseline X': x, 'competitor (unmodified, unknown cam)': comp, 'E0': e0, 'Ef': ef, 'Eo (best scalar of X)': eo, 'R=(E0-Ef)/(E0-Eo)': (e0 - ef) / (e0 - eo)})
    (T / 't5_R_metric.md').write_text(md(pd.DataFrame(R).round(4)))
    # T6 camera
    parts = []
    for f in FOUND:
        c = pd.read_csv(first(f'V603_camera_{f}') / 'camera_results.csv')
        c['foundation'] = f
        parts.append(c)
    C3 = pd.concat(parts)
    sel = C3[C3.eval_set.isin(['dev_all_orig', 'dev_heldout_cameras(av2 rear)', 'dev_synthetic_zoom_crops'])][['foundation', 'eval_set', 'estimator', 'n', 'rmse_logf', 'bias_logf', 'absrel_raw_composite', 'absrel_after_oracle_scale_composite']]
    (T / 't6_camera.md').write_text(md(sel.round(4)))
    lod = C3[C3.eval_set.str.startswith('LODO')][['foundation', 'eval_set', 'estimator', 'rmse_logf', 'bias_logf', 'absrel_raw_composite']]
    (T / 't6b_camera_lodo.md').write_text(md(lod.round(4)))
    # T7 scale heads
    for regime in ('U', 'K'):
        rows = []
        for f in FOUND:
            d = first(f'V604noaug_scale_{f}_{regime}', f'V604_scale_{f}_{regime}')
            s = pd.read_csv(d / 'scale_results.csv')
            s = s[~s.model.str.contains('seed[0-9]$', regex=True)]
            s['foundation'] = f
            rows.append(s)
        S = pd.concat(rows)
        S['CI95 vs baseline'] = [str([round(x * 100, 1) for x in eval(c)[1:]]) for c in S.ci_vs_baseline]
        S['CI95 vs constant'] = [str([round(x * 100, 1) for x in eval(c)[1:]]) for c in S.ci_vs_constant]
        out = S[['foundation', 'model', 'composite_absrel', 'baseline_composite', 'rel_change_vs_baseline', 'CI95 vs baseline', 'CI95 vs constant', 'oracle_fraction_recovered', 'corr_with_oracle', 'resid_rmse_logscale',
                 'sign_agreement', 'frac_images_improved', 'worst_domain_rel_change', 'mean_abs_correction']]
        (T / f't7_scale_{regime}.md').write_text(md(out.round(4)))
        S.to_csv(T / f't7_scale_{regime}.csv', index=False)
        lo = []
        for f in FOUND:
            d = first(f'V604noaug_scale_{f}_{regime}', f'V604_scale_{f}_{regime}')
            l = pd.read_csv(d / 'lodo_results.csv'); l['foundation'] = f; lo.append(l)
        lo = pd.concat(lo)
        (T / f't7b_lodo_{regime}.md').write_text(md(lo[lo.model.isin(['ridge_GP'])][['foundation', 'held_out', 'model', 'n', 'absrel_baseline', 'absrel_model', 'absrel_train_constant', 'absrel_oracle', 'rel_change_vs_baseline']].round(4)))
    # T8 pipeline
    pr = []
    for f in FOUND:
        d = first(f'V608b_pipeline_{f}')
        s = pd.read_csv(d / 'pipeline_results.csv'); s['foundation'] = f; pr.append(s)
    P = pd.concat(pr)
    P['CI95'] = [str([round(x * 100, 1) for x in eval(c)[1:]]) for c in P.ci_vs_unknown_baseline]
    (T / 't8_pipeline.md').write_text(md(P[['foundation', 'camera', 'scale', 'composite_absrel', 'composite_unknown_baseline', 'composite_known_baseline', 'rel_vs_unknown_baseline', 'CI95', 'worst_domain_rel_vs_unknown', 'heldout_camera_rel', 'rmse_logf']].round(4)))
    # T9 distribution
    dr = []
    for f in FOUND:
        d = first(f'V605b_dist_{f}_U')
        s = pd.read_csv(d / 'dist_results.csv'); s['foundation'] = f; dr.append(s)
    D = pd.concat(dr)
    keep_models = ['prior_hist/tilted_median', 'det_mlp_GP', 'gauss_GP/mu', 'gauss_GP/tilted_median', 'cat_GP/mean_log', 'cat_GP/tilted_median', 'cat_GP/pixel_risk', 'cat_attn_GR/tilted_median', 'mix_rel_GR/tilted_median']
    (T / 't9_distribution.md').write_text(md(D[D.model.isin(keep_models)][['foundation', 'model', 'composite_absrel', 'rel_vs_baseline', 'ci_lo', 'ci_hi', 'worst_domain_rel', 'corr_with_oracle', 'nll_binned', 'cal_coverage_50', 'cal_coverage_80']].round(4)))
    (T / 't9b_risk.md').write_text(md(D[D.model.str.startswith(('alpha=', 'conf_', 'spread_', 'predicted_'))][['foundation', 'model', 'composite_absrel', 'rel_vs_baseline', 'ci_lo', 'ci_hi', 'worst_domain_rel']].round(4)))
    rc = []
    for f in FOUND:
        r = pd.read_csv(first(f'V605b_dist_{f}_U') / 'risk_coverage.csv'); r['foundation'] = f; rc.append(r)
    (T / 't9c_risk_coverage.md').write_text(md(pd.concat(rc).pivot(index='coverage', columns='foundation', values='composite_absrel').reset_index().round(4)))
    cfg = []
    for f in FOUND:
        j = json.loads((first(f'V605b_dist_{f}_U') / 'config.json').read_text()); j['foundation'] = f; cfg.append(j)
    (T / 't9d_bins.md').write_text(md(pd.DataFrame(cfg)[['foundation', 'K_bins', 'bin_support', 'prior_hist_entropy_nats', 'n_train', 'n_val', 'n_dev']].astype(str)))
    # T10 spatial, finetune
    sp = []
    for f in FOUND:
        s = pd.read_csv(first(f'V609_spatial_{f}_U') / 'spatial_results.csv'); s['foundation'] = f; sp.append(s)
    SP = pd.concat(sp)
    (T / 't10_spatial.md').write_text(md(SP[SP.model.str.contains('seedmean')][['foundation', 'model', 'composite_absrel', 'rel_vs_baseline', 'ci_lo', 'ci_hi', 'shape_rel_change', 'mean_abs_pixel_offset', 'spatial_vs_global_only_seedmean']].round(4)))
    ft = []
    for f in ('A.vitb', 'A.vitl'):
        p_ = E / f'V611_ft_scalehead_{f}_U' / 'ft_results.csv'
        if p_.exists():
            s = pd.read_csv(p_); s['foundation'] = f; ft.append(s)
    if ft:
        (T / 't10b_finetune.md').write_text(md(pd.concat(ft)[['foundation', 'model', 'composite_absrel', 'rel_vs_baseline', 'ci', 'worst_domain_rel', 'trainable_params']].round(4)))
    # T11 scaling
    sc = pd.read_csv(first('V610_scaling_A.vitb_U') / 'scaling_results.csv')
    g = sc.groupby(['axis', 'level']).agg(n_train_views=('n_train_views', 'mean'), n_train_groups=('n_train_groups', 'mean'), n_cameras=('n_train_cameras', 'mean'), params=('params', 'mean'),
                                          rel=('rel_vs_baseline', 'mean'), rel_sd=('rel_vs_baseline', 'std'), oracle_frac=('oracle_fraction_recovered', 'mean'), worst_domain=('worst_domain_rel', 'mean'),
                                          heldout_cam=('heldout_camera_rel', 'mean')).reset_index()
    (T / 't11_scaling.md').write_text(md(g.round(4)))
    # T12 confirm gate
    cg = E / 'V612_confirm_gate' / 'confirm_gate.csv'
    if cg.exists():
        c = pd.read_csv(cg)
        c['CI95 vs baseline'] = [str([round(x * 100, 1) for x in eval(v)[1:]]) for v in c.ci_vs_baseline]
        c['CI95 vs constant'] = [str([round(x * 100, 1) for x in eval(v)[1:]]) for v in c.ci_vs_constant]
        (T / 't12_confirm_gate.md').write_text(md(c[['foundation', 'regime', 'n_confirm_views', 'n_confirm_groups', 'baseline', 'model', 'train_constant', 'oracle_scalar', 'rel_vs_baseline', 'CI95 vs baseline', 'rel_vs_constant', 'CI95 vs constant', 'worst_domain_rel', 'corr_with_oracle']].round(4)))
    # T13 dataset
    summ = json.loads((C.CAMPAIGN / 'manifests' / 'cohort_v6_summary.json').read_text())
    (T / 't13_dataset.json').write_text(json.dumps(summ, indent=1))
    led = C.ledger()
    (T / 't14_ledger.md').write_text(md(pd.DataFrame([{'what': e.get('what'), 'bytes': e.get('actual_bytes'), 'license': e.get('license'), 'cleanup': e.get('cleanup')} for e in led['entries']])) +
                                      f"\n\nCarried over from V5: {led['carried_over_bytes']:,} B. Total counted: {led['downloaded_bytes_total']:,} B of {led['limit_bytes']:,} B.")
    rows13 = []
    for ds, d in summ['datasets'].items():
        rows13.append({'dataset': ds, 'views': d['n'], 'train/dev/confirm views': '/'.join(str(d['buckets'].get(b, 0)) for b in ('train', 'dev', 'confirm')), 'groups train/dev/confirm': '/'.join(str(d['groups'][b]) for b in ('train', 'dev', 'confirm')),
                       'camera ids': d['camera_ids'], 'effective intrinsics': d['distinct_effective_intrinsics(camera,round(fx/W,3),hw)'], 'HFOV deg (min/med/max)': str(d['hfov_deg_range']), 'median scene depth m (p5/p50/p95)': str(d['depth_median_m_p5_p50_p95']), 'GT px/view (p5/p50/p95)': str(d['n_gt_px_p5_p50_p95'])})
    rows13.append({'dataset': 'TOTAL', 'views': summ['n_samples'], 'camera ids': summ['distinct_camera_ids_total'], 'effective intrinsics': summ['distinct_effective_intrinsics_total'], 'train/dev/confirm views': '', 'groups train/dev/confirm': '', 'HFOV deg (min/med/max)': '', 'median scene depth m (p5/p50/p95)': '', 'GT px/view (p5/p50/p95)': ''})
    (T / 't13_dataset_inline.md').write_text(md(pd.DataFrame(rows13)))
    # T15-17
    (T / 't15_complementarity.md').write_text(md(pd.read_csv(E / 'V615_complementarity' / 'complementarity.csv').round(4)))
    c16 = pd.read_csv(E / 'V616_complement_head' / 'complement_A.vitl_foundationgeo.csv')
    (T / 't16_complement_head.md').write_text(md(c16[['variant', 'composite_absrel', 'own_unmodified_base', 'unmodified_ensemble', 'corr_with_oracle', 'rel_vs_unmodified_own', 'rel_vs_unmodified_other_own', 'rel_vs_unmodified_ens']].round(4)))
    ln = pd.read_csv(E / 'V613_lodo_nn' / 'lodo_nn.csv')
    (T / 't17_lodo_nn.md').write_text(md(ln.round(4)))
    cm = json.loads((C.CAMPAIGN / 'checkpoints' / 'checkpoints_manifest.json').read_text())
    (T / 't18_checkpoints.md').write_text(md(pd.DataFrame([{'foundation': k, 'sha256_head_checkpoint': v['sha256'], 'bytes': v['bytes'], 'head_params': v['head_params'], 'foundation_params': v['foundation_params'],
                                                              'foundation_sha256': v['foundation_sha256'][:16] + '...', 'wrapper_vs_cache_max_abs_diff(log scale)': v['parity_max_abs_diff_log_scale_wrapper_vs_cache']} for k, v in cm.items()])))
    print('tables:', sorted(p.name for p in T.glob('*')))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
