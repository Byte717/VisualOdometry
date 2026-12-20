"""Render markdown tables from campaign CSV/JSON artefacts into report_tables/ (read by build_report.py)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import camp
import numpy as np, pandas as pd

E = camp.CAMPAIGN / 'experiments'
OUT = camp.CAMPAIGN / 'report_tables'
DOM = ['nyu', 'diode_indoor', 'diode_outdoor', 'kitti', 'eth3d']
MODELS = ['A.vitl', 'vitl.scale.s1', 'vitl.decoder.w0411', 'A.vitb', 'V4-A1']

def md(df, fmt='{:.4f}', index=True):
    df = df.copy()
    cols = ([df.index.name or ''] if index else []) + [str(c).replace('|o-dg|', 'abs(o-dg)').replace('|o|', 'abs(o)') for c in df.columns]
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for i, r in df.iterrows():
        vals = [fmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v) else ('' if (isinstance(v, float) and pd.isna(v)) else str(v)) for v in r.values]
        lines.append('| ' + ' | '.join(([str(i).replace('|', '/')] if index else []) + [v.replace('|', '/') if '|' in v and ' | ' not in v else v for v in vals]) + ' |')
    return '\n'.join(l if i < 2 else l for i, l in enumerate(lines)).replace('|o-dg|', 'abs(o-dg)').replace('|o|', 'abs(o)')

def geo(x): return float(np.exp(np.mean(np.log(x))))

def main(argc, *argv):
    OUT.mkdir(exist_ok=True)
    T = {}
    s = pd.read_csv(E / 'D001_main' / 'summary_model_domain_camera.csv')
    for cam in ('unknown', 'known'):
        for metric, name in (('abs_rel', 'raw'), ('aligned_abs_rel', 'aligned'), ('oracle_absrel', 'oraclescalar')):
            p = s[s.cam == cam].pivot(index='model', columns='domain', values=metric)[DOM].reindex(MODELS)
            p['geo5'] = p.apply(lambda r: geo(r.values), axis=1)
            T[f'{name}_{cam}'] = md(p)
    p = s[s.cam == 'unknown'].pivot(index='model', columns='domain', values='scale_bias')[DOM].reindex(MODELS)
    T['scalebias_unknown'] = md(p)
    p = s[s.cam == 'known'].pivot(index='model', columns='domain', values='scale_bias')[DOM].reindex(MODELS)
    T['scalebias_known'] = md(p)
    full = s[s.cam == 'unknown'].set_index(['model', 'domain'])[['sq_rel', 'rmse', 'mae', 'd1', 'd2', 'd3']]
    T['other_metrics_unknown'] = md(full.round(4).loc[[(m, d) for m in MODELS for d in DOM]], '{:.4f}')
    full = s[s.cam == 'known'].set_index(['model', 'domain'])[['abs_rel', 'sq_rel', 'rmse', 'mae', 'd1', 'd2', 'd3']]
    T['other_metrics_known'] = md(full.loc[[(m, d) for m in MODELS for d in DOM]], '{:.4f}')
    c = pd.read_csv(E / 'D002_decomposition' / 'composite_five_domain.csv').set_index(['model', 'cam'])
    T['composite'] = md(c.round(4))
    dec = pd.read_csv(E / 'D002_decomposition' / 'error_decomposition.csv')
    d = dec[(dec.cam == 'unknown') & dec.model.isin(['A.vitl', 'A.vitb'])].set_index(['model', 'domain'])[['raw', 'median_aligned', 'best_scalar_absrel', 'best_scalar_log_l2', 'best_scalar_rmse', 'scale_share_of_raw_error(1-oracle/raw)', 'median_log_scale_err', 'scale_err_std_across_images', 'oracle_scalar_absrel_vs_median_tilt']]
    d.columns = ['raw', 'median-aligned', 'best scalar (AbsRel)', 'best scalar (log L2)', 'best scalar (RMSE)', 'scale share of raw', 'mean log(pred/gt) of medians', 'sd across images', 'AbsRel-opt vs median log tilt']
    T['decomposition'] = md(d)
    r = json.load(open(E / 'D002_decomposition' / 'd002_results.json'))
    rows = []
    for k, v in r['paired_relative_change_geo_over_domains'].items():
        rows.append({'comparison': k, 'raw change': f"{100*v['raw_abs_rel']['point']:+.1f}% [{100*v['raw_abs_rel']['ci95'][0]:+.1f}, {100*v['raw_abs_rel']['ci95'][1]:+.1f}]",
                     'aligned change': f"{100*v['aligned_abs_rel']['point']:+.3f}% [{100*v['aligned_abs_rel']['ci95'][0]:+.3f}, {100*v['aligned_abs_rel']['ci95'][1]:+.3f}]"})
    T['paired'] = md(pd.DataFrame(rows).set_index('comparison'))
    g = pd.read_csv(E / 'D002_decomposition' / 'global_head_effect.csv')
    g = g[g.cam == 'unknown'].set_index(['model', 'domain'])[['mean_delta_g', 'mean_oracle_base_correction', 'corr_dg_oracle', 'abs_rel_head_removed', 'abs_rel_with_head', 'images_where_head_helps']]
    T['head_effect'] = md(g)
    sw = pd.read_csv(E / 'D002_decomposition' / 'component_swaps.csv')
    sw = sw[sw.cam == 'unknown'].set_index(['model', 'variant'])[DOM + ['geo']]
    ref = pd.read_csv(E / 'D002_decomposition' / 'reference_final_models.csv')
    ref = ref[ref.cam == 'unknown'].set_index('model')[DOM + ['geo']]
    T['swaps'] = md(sw) + '\n\nReference (final models, unknown camera, raw AbsRel):\n\n' + md(ref)
    fp = pd.read_csv(E / 'D002_decomposition' / 'focal_vs_scalehead_partition.csv')
    fp = fp[fp.model == 'A.vitl'].set_index('domain')[['mean_lr_unknown', 'mean_lr_known', 'mean_focal_term(lr_unk-lr_known)', 'rms_lr_unknown', 'rms_lr_known', 'rms_focal_term', 'absrel_unknown', 'absrel_known', 'aligned_unknown', 'aligned_known']]
    T['focal_partition'] = md(fp)
    fa = r['focal_attribution_A.vitl']
    T['focal_est'] = md(pd.DataFrame(fa).T[['focal_log_err_mean', 'focal_log_err_std', 'corr(focal_log_err, known-minus-unknown scale)', 'slope(known-minus-unk scale ~ focal_log_err)']])
    b = pd.read_csv(E / 'D002_decomposition' / 'boundary_raw_vs_aligned.csv')
    b = b[(b.cam == 'unknown') & b.domain.isin(['kitti', 'eth3d'])].set_index(['domain', 'model'])[['n_with_edges', 'edge_abs_rel', 'edge_abs_rel_aligned', 'edge_f1', 'normal_err_deg']].reindex([(d, m) for d in ('kitti', 'eth3d') for m in MODELS])
    T['boundary'] = md(b)
    a = pd.read_csv(E / 'D001_main' / 'archive_crosscheck_per_image.csv')
    ag = a.groupby(['model', 'domain']).agg(n=('abs_diff', 'size'), local_mean_absrel=('abs_rel_local', 'mean'), archive_same_images=('abs_rel_archive', 'mean'), median_abs_diff=('abs_diff', 'median'), max_abs_diff=('abs_diff', 'max'))
    T['archive_check'] = md(ag, '{:.5f}')
    inv = pd.read_csv(E / 'D002_decomposition' / 'invalid_counts.csv').set_index(['model', 'cam'])
    T['invalid'] = md(inv.round(3))
    rt = pd.read_csv(E / 'D001_main' / 'per_image.csv')
    rt = rt[rt.cam == 'unknown'].groupby('model').agg(forward_s_mean=('forward_s', 'mean'), forward_s_median=('forward_s', 'median'), solve_s_mean=('solve_s', 'mean'), process_max_rss_gb=('rss_gb', 'max'), mps_driver_alloc_gb_max=('mps_driver_gb', 'max'))
    T['runtime'] = md(rt.round(3))
    syn = pd.DataFrame(json.load(open(E / 'D003_solver' / 'synthetic_summary.json')))
    syn = syn.rename(columns={'success_rate(|df/f|<5%,|dt|<.05,no z<=0)': 'success', 'median_depth_ratio(z+t/z_true)': 'median depth ratio'}).set_index(['test', 'solver'])[['n', 'errors', 'success', 'median_abs_t_err', 'p95_abs_t_err', 'negative_focal', 'runs_with_nonpositive_depth']]
    T['synthetic_solver'] = md(syn)
    d3 = json.load(open(E / 'D003_solver' / 'd003_real_summary.json'))
    el = pd.DataFrame({m: {k: v['elasticity_dlogdepth_dlogfx'] for k, v in vs.items()} for m, vs in d3['solver_focal_elasticity'].items()})
    T['elasticity'] = md(el, '{:.3f}')
    cm = pd.DataFrame(d3['camera_mode_matrix']).T
    T['camera_mode'] = md(cm)
    cs = {m: {k: v['delta_g_change_vs_reference'] for k, v in vs.items()} for m, vs in d3['camera_feature_sensitivity_of_delta_g'].items()}
    T['cam_feature_sens'] = md(pd.DataFrame(cs), '{:.4f}')
    l = json.load(open(E / 'D006_loss' / 'd006_results.json'))
    T['loss_sym'] = md(pd.DataFrame(l['symmetric_errors'])[['k', 'absrel:under', 'absrel:over', 'absrel_over/under', 'smoothl1_rel:under', 'smoothl1_rel:over', 'log_l1:under', 'log_l1:over']].set_index('k'), '{:.4f}')
    T['loss_opt_sigma'] = md(pd.DataFrame(l['optimal_delta_vs_sigma_gaussian']).set_index('sigma')[['theory_absrel', 'absrel', 'smoothl1_rel', 'sq_rel_err', 'theory_sq_rel_err', 'log_l1', 'log_huber', 'log_l2', 'absrel_at_0', 'absrel_at_opt']], '{:.4f}')
    T['loss_nongauss'] = md(pd.DataFrame(l['optimal_delta_nongaussian']).T, '{:.4f}')
    T['loss_recovered'] = md(pd.DataFrame(l['recovered_per_domain']).T[['n', 'mean_delta_logl1(median-aligned)', 'mean_delta_absrel', 'mean_delta_smoothl1', 'within_image_tilt(absrel-logl1)', 'across_image_sigma_of_oracle_logscale', 'minus_sigma2_prediction', 'mean_pixel_std_logratio']], '{:.4f}')
    T['loss_share'] = md(pd.DataFrame(l['supervision_share_pixel_weighted']).T, '{:.3f}')
    T['centering'] = md(pd.read_csv(E / 'D006_loss' / 'centering_leak_summary.csv').set_index('domain'), '{:.3f}')
    q = json.load(open(E / 'D007_D008' / 'd007_d008_results.json'))
    pr = pd.DataFrame({k: {m: v[m] for m in ('rmse_logscale', 'mean_absrel_after', 'corr_pred_y')} for k, v in q['d007_probes'].items()}).T
    T['probes'] = md(pr)
    hv = pd.DataFrame(q['d007_existing_head_vs_oracle']).T[['n', 'corr(delta_g, oracle)', 'sign_agreement', 'mean_delta_g', 'std_delta_g', 'mean_oracle', 'std_oracle', 'fraction_images_improved_by_delta_g(|o-dg|<|o|)', 'mean_abs_err_before(|o|)', 'mean_abs_err_after(|o-dg|)']]
    T['head_vs_oracle'] = md(hv)
    cor = pd.DataFrame({k: {c: v['pearson'] for c, v in d_.items()} for k, d_ in q['d007_feature_correlations_with_oracle_logscale'].items()})
    T['feature_corr'] = md(cor, '{:.2f}')
    ds = pd.DataFrame(q['d008_oracle_distribution']).T.drop(columns=['gmm_bic', 'gmm2_means_stds_weights', 'p5_p25_p50_p75_p95'], errors='ignore')
    T['oracle_dist'] = md(ds, '{:.3f}')
    est = q['d008_prior_only_estimator_comparison_leave_scene_out']
    for k, v in est.items():
        t = pd.DataFrame({n: (vv['per_domain'] | {'mean': vv['mean_absrel']}) for n, vv in v.items() if isinstance(vv, dict)}).T
        T[f'estimators_{k}'] = md(t)
    T['abstention'] = md(pd.DataFrame(q['d008_abstention_probe_pca32']['curve']).set_index('tau'))
    syn = q['d008_synthetic_readouts']
    T['synthetic_readouts'] = md(pd.DataFrame({k: {f'{m} (delta ; E AbsRel)': f"{v[m]['delta']:+.3f} ; {v[m]['expected_absrel']:.4f}" for m in v} for k, v in syn.items()}), '{}')
    tk = E / 'D004_tokens_summary.csv'
    if tk.exists():
        t = pd.read_csv(tk)
        t = t[t.cam == 'unknown'].set_index(['model', 'tokens'])[['n', 'raw_geo', 'aligned_geo', 'mean_log_scale_ratio', 'mean_metric_scale', 'mean_focal', 'mean_shift', 'mean_delta_g', 'edge_abs_rel_aligned', 'forward_s', 'mps_driver_gb_max', 'paired_dlogscale_vs_1800_mean', 'paired_dlogscale_vs_1800_sd', 'paired_rel_change_aligned_vs_1800', 'paired_rel_change_raw_vs_1800']]
        T['tokens_unknown'] = md(t)
        t2 = pd.read_csv(tk)
        t2 = t2[t2.cam == 'known'].set_index(['model', 'tokens'])[['n', 'raw_geo', 'aligned_geo', 'mean_log_scale_ratio', 'paired_dlogscale_vs_1800_mean', 'paired_rel_change_aligned_vs_1800']]
        T['tokens_known'] = md(t2)
    sel = json.load(open(E / 'D009_selection_audit' / 'd009_results.json'))
    T['selection_audit'] = '```\n' + json.dumps({k: sel[k] for k in sel if k not in ('simulated_selection_gain_from_pure_noise_at_observed_std_and_r(pp)',)}, indent=1) + '\n```'
    for k, v in T.items():
        (OUT / f'{k}.md').write_text(v + '\n')
    print(len(T), 'tables')
    return 0

if __name__ == '__main__':
    argv = sys.argv; exit(main(len(argv), *argv))
