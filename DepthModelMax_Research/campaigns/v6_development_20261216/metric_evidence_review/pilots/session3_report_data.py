"""Builds the tables (CSV/JSON) and figures behind V6_PHYSICAL_EVIDENCE_REPORT.md from the run outputs under pilots/runs (read-only; CPU).
Outputs: <campaign>/report_tables/session3/*.csv|json and <campaign>/figures/session3/*.png (+ the CSV each figure was drawn from)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

from .common import records, runtime as RT

CAMP = RT.campaign()
RUNS = RT.runs_dir()
TAB = CAMP / 'report_tables' / 'session3'
FIG = CAMP / 'figures' / 'session3'


def J(*p):
    return json.loads((RUNS / Path(*p)).read_text())


def W(name, rows, header):
    TAB.mkdir(parents=True, exist_ok=True)
    with open(TAB / name, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main(argc, *argv):
    sys.dont_write_bytecode = True
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    summary = {}
    # ---- focal estimators
    pf = J('pa_analysis', 'per_family_error.json')
    W('focal_estimators_per_family.csv', [[r['family'], r['estimator'], r['n_views'], r['bias'], r['rmse'], r['sd']] for r in pf], ['family', 'estimator', 'n_views', 'bias_log_f', 'rmse_log_f', 'sd_log_f'])
    pw = J('pa_analysis', 'pairwise_diagnostics.json')
    W('focal_pairwise_error_correlation.csv', [[r['family'], r['a'], r['b'], r['n_groups'], r['corr'], r['ci_lo'], r['ci_hi'], r['adequate']] for r in pw], ['family', 'a', 'b', 'n_groups', 'corr', 'ci_lo', 'ci_hi', 'adequate'])
    cons = J('pa_analysis', 'consensus_params.json')
    rows = []
    for k, v in cons.items():
        for f, i in v.items():
            rows.append([k, f, i['n_views'], i['consensus_rmse'], json.dumps(i['single_rmse_raw']), json.dumps(i['single_rmse_bias_corrected']), json.dumps(i['weights']), json.dumps(i['bias'])])
    W('focal_consensus_lofo.csv', rows, ['set', 'held_out_family', 'n_views', 'consensus_rmse', 'single_rmse_raw', 'single_rmse_bias_corrected', 'weights', 'bias'])
    lo = J('pa_lodo_focal', 'lodo_focal.json')
    rows = [[k, d, i['n_views'], i['consensus_rmse'], json.dumps(i['single_rmse_raw']), json.dumps(i['single_rmse_bias_corrected'])] for k, v in lo['sets'].items() for d, i in v.items()]
    W('focal_lodo_dataset.csv', rows, ['set', 'held_out_dataset', 'n_views', 'consensus_rmse', 'single_rmse_raw', 'single_rmse_bias_corrected'])
    summary['ha1_ha2'] = J('pa_analysis', 'ha1_ha2.json')
    # ---- gravity
    g = J('pa_gravity', 'gravity_summary.json')
    W('gravity_vs_gt_floor.csv', [[f, v['n_views'], v['n_plausible_floor'], v['plausible']['median_deg'], v['plausible']['p90_deg'], v['plausible']['frac_le_5'], v['plausible']['frac_le_10'], v['plausible']['frac_le_15'], v['unfiltered']['frac_le_15']]
                                  for f, v in g.items() if isinstance(v, dict) and 'plausible' in v], ['family', 'n_views', 'n_plausible_floor', 'median_deg', 'p90_deg', 'frac_le_5', 'frac_le_10', 'frac_le_15', 'unfiltered_frac_le_15'])
    summary['gravity_pooled'] = g['__pooled__']
    # ---- ensemble evaluation
    e = J('pa_eval_ensemble', 'evaluation.json')
    names = list(e['per_family']); fams = list(e['per_family'][names[0]])
    W('absrel_per_family_by_variant.csv', [[n, f, e['per_family'][n][f]['n_views'], e['per_family'][n][f]['n_groups'], e['per_family'][n][f]['absrel'], e['per_family'][n][f]['sqrel'], e['per_family'][n][f]['rmse'],
                                              e['per_family'][n][f]['mae'], e['per_family'][n][f]['delta1'], e['per_family'][n][f]['catastrophic_rate'], e['per_family'][n][f]['ystar_mean'], e['per_family'][n][f]['ystar_sd']]
                                             for n in names for f in fams], ['variant', 'family', 'n_views', 'n_groups', 'absrel', 'sqrel', 'rmse_m', 'mae_m', 'delta1', 'catastrophic_rate', 'ystar_mean', 'ystar_sd'])
    W('composite_absrel.csv', [[k, v] for k, v in e['composite_absrel_adequate_families'].items()], ['variant', 'composite_absrel_adequate_families'])
    comp = []
    for grp in ('comparisons_vs_E0_solver', 'comparisons_vs_matched_constant', 'single_foundation_comparisons', 'control_comparisons', 'ensemble_vs_best_member'):
        for k, c in (e.get(grp) or {}).items():
            comp.append([grp, c['new'], c['base'], c['n_views'], c['aggregate'], c['agg_lo'], c['agg_hi'], c['n_adequate'], c['frac_improved'], c['worst_family'], c['session2_gate_partial']['verdict'],
                         ';'.join(f"{f['family']}:{f['rel_change']:+.3f}[{f['ci_lo']:+.3f},{f['ci_hi']:+.3f}]{'' if f['adequate'] else '(unresolved)'}" for f in c['families'])])
    W('comparisons.csv', comp, ['group', 'new', 'base', 'n_views', 'aggregate_rel_change', 'ci_lo', 'ci_hi', 'n_adequate_families', 'frac_families_improved', 'worst_family_rel', 'gate_G_verdict', 'per_family'])
    for foundation in ('A.vitl', 'foundationgeo'):
        pe = J(f'pa_eval_{foundation}', 'evaluation.json')
        W(f'single_foundation_{foundation}.csv', [[a, v['aggregate'], v['agg_lo'], v['agg_hi'], v['frac_improved'], v['session2_gate']['verdict'], v['clipped_or_infeasible_views']] for a, v in pe['arms'].items()],
          ['arm', 'aggregate_vs_solver', 'ci_lo', 'ci_hi', 'frac_improved', 'gate_G', 'infeasible_views'])
    summary['n_views_scored'], summary['fallbacks_total'] = e['n_views_scored'], int(sum(e['fallback_counts'].values()))
    # ---- full map
    fm = J('pa_fullmap', 'fullmap_summary.json')
    W('fullmap_dev_per_family.csv', [[f, n, m['n_views'], m['n_groups'], m['absrel'], m['sqrel'], m['rmse'], m['mae'], m['delta1'], m['invalid_frac'], m['catastrophic_rate']] for f, d in fm['per_family'].items() for n, m in d.items()],
      ['family', 'candidate', 'n_views', 'n_groups', 'absrel', 'sqrel', 'rmse_m', 'mae_m', 'delta1', 'invalid_frac', 'catastrophic_rate'])
    W('fullmap_dev_vs_E0.csv', [[n, *c['aggregate_vs_E0']] for n, c in fm['vs_E0'].items()], ['candidate', 'aggregate_rel_change_vs_E0', 'ci_lo', 'ci_hi', 'n_adequate_families'])
    # ---- PC-0
    p0, p1 = J('pc0', 'results.json'), J('pc0_ext', 'results.json')
    W('pc0_ext_per_family_absrel.csv', [[f, k, v] for f, d in p1['per_family_mean_absrel'].items() for k, v in d.items()], ['family', 'arm', 'mean_absrel'])
    rows = []
    for grp, c in list(p1['vs_ens_raw'].items()) + [('dp2_cue_vs_const', p1['dp2_cue_vs_const']), ('v6_oof_vs_vitl_raw', p1['v6_oof_vs_vitl_raw'])]:
        rows.append([grp, c['n_views'], *c['aggregate_adequate'], ';'.join(f"{f['family']}:{f['rel_change']:+.3f}{'' if f['adequate'] else '(unresolved)'}" for f in c['families'])])
    W('pc0_ext_comparisons.csv', rows, ['comparison', 'n_views', 'aggregate', 'ci_lo', 'ci_hi', 'n_adequate', 'per_family'])
    summary['pc0'] = {'error_structure': p0['error_structure'], 'split_half': p0['cue_split_half_corr'], 'complementarity': p1['within_family_corr_of_oracle_scale_errors'], 'best_single': p1['frac_best_single_model']}
    # ---- Tier 1
    d = J('pb_audit_bal24', 'tier1_decision.json')
    W('tier1_availability_per_family.csv', [[f, v['n_views'], v['n_with_external_instance']] for f, v in d['per_family_availability'].items()], ['family', 'n_views', 'n_views_with_gt_measurable_external_instance'])
    td = J('pb_tier1_diag', 'summary.json')
    W('tier1_category_extents.csv', [[c, v['external_source'], v['n_detected'], v['n_gt_valid'], v['n_pred_valid'], v['n_both_valid'], v['reconstruction_error_oracle_scale']['median'], v['reconstruction_error_oracle_scale']['robust_sd'],
                                      v['raw_extent_error_model_scale']['median'], v['raw_extent_error_model_scale']['robust_sd'], json.dumps(v['invalid_reason_counts'])] for c, v in td['categories'].items()],
      ['entry', 'external_source', 'n_detected', 'n_gt_valid', 'n_pred_valid', 'n_both_valid', 'recon_err_oracle_median', 'recon_err_oracle_robust_sd', 'raw_err_median', 'raw_err_robust_sd', 'invalid_reasons'])
    sc = [json.loads(l) for l in (RUNS / 'pb_tier1_diag' / 'detections_scored.jsonl').read_text().splitlines()]
    ext_views = {r['view_id'] for r in sc if r['external'] and r['pred_valid']}
    dl = records.read_latest(RUNS / 'pb_detect_bal24' / 'detect_log.jsonl')
    summary['tier1'] = {**{k: v for k, v in d.items() if k not in ('categories', 'per_family_availability')}, 'deployment_side_views_with_pred_valid_external_instance': len(ext_views), 'n_views': len(dl),
                        'icc': td['within_view_icc_aligned_error']}
    # ---- paired labels (derived from stored summary statistics; LiDAR arrays not retained)
    ver = json.loads((CAMP / 'session2' / 'experiments' / 'V6S2-02_data_verification' / 'arkit_verification.json').read_text())
    pv = {r['view_id']: r for r in map(json.loads, (RUNS / 'pa_eval_ensemble' / 'per_view.jsonl').read_text().splitlines()) if not r.get('failed')}
    prow = []
    from .common import stats
    for fr in ver['per_frame']:
        r = pv.get(fr['id'])
        if r is None:
            continue
        lr = fr['log_ratio_intercept']
        z = np.load(RUNS / 'dense_A.vitl' / 'arms_logD' / f"{fr['id']}.npz")
        zf = np.load(RUNS / 'dense_foundationgeo' / 'arms_logD' / f"{fr['id']}.npz")
        ens = 0.5 * (z['solver'] + zf['solver'])
        gt = z['gt']
        ok = np.isfinite(ens) & np.isfinite(gt) & (gt > 0)
        y_faro = stats.oracle_log_scale(ens[ok], gt[ok])
        prow.append([fr['id'], lr, fr['slope_vs_log_range_factor'], y_faro, y_faro - lr, stats.absrel(ens[ok], gt[ok], 0.0), stats.absrel(ens[ok], gt[ok], lr), stats.absrel(ens[ok], gt[ok], y_faro), stats.absrel(ens[ok], gt[ok], y_faro - lr)])
    W('paired_label_arkit_derived.csv', prow, ['frame', 'log_ratio_faro_over_lidar', 'range_slope', 'ystar_E0_faro', 'ystar_E0_lidar_derived', 'absrel_raw_faro', 'absrel_raw_lidar_derived', 'absrel_oracle_scale_faro', 'absrel_oracle_scale_lidar_derived'])
    if prow:
        a = np.array([r[1:] for r in prow], float)
        ark = [r for r in pv.values() if r['family'] == 'arkit_ipad']
        summary['paired_label'] = {'n_frames': len(prow), 'median_log_ratio': float(np.median(a[:, 0])), 'median_abs_dy_between_labels': float(np.median(np.abs(a[:, 3] - a[:, 2]))), 'mean_ystar_E0_faro_on_frames': float(a[:, 2].mean()),
                                   'mean_ystar_E0_all_arkit': float(np.mean([r['ystar']['E0_solver'] for r in ark])), 'mean_absrel_raw_faro': float(a[:, 4].mean()), 'mean_absrel_raw_lidar_derived': float(a[:, 5].mean()),
                                   'mean_absrel_oracle_faro': float(a[:, 6].mean()), 'mean_absrel_oracle_lidar_derived': float(a[:, 7].mean())}
    # ---- downloads
    from .launch import accounting as AC
    b = AC.breakdown()
    W('download_accounting.csv', [[k, v] for k, v in b.items()], ['quantity', 'value'])
    summary['downloads'] = b
    (TAB / 'summary.json').write_text(json.dumps(summary, indent=1, default=float))
    # ---- figures
    fe = [r for r in pf]
    fams9 = sorted({r['family'] for r in fe})
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, est in enumerate(('A.vitl', 'foundationgeo', 'geocalib')):
        ax.bar(np.arange(len(fams9)) + 0.27 * (i - 1), [next(r['rmse'] for r in fe if r['family'] == f and r['estimator'] == est) for f in fams9], 0.27, label=est)
    ax.set_xticks(range(len(fams9))); ax.set_xticklabels(fams9, rotation=30, ha='right'); ax.set_ylabel('focal RMSE (log f_norm)'); ax.legend(); ax.set_title('Focal-length error per family (raw estimators)')
    fig.tight_layout(); fig.savefig(FIG / 'fig1_focal_rmse.png', dpi=130); plt.close(fig)
    show = [('E_geocalib', 'E0_solver'), ('E_biascorr', 'E0_solver'), ('E1_ownset', 'E0_solver'), ('E2_cons3', 'E0_solver'), ('E0_solver+const', 'E0_solver'), ('E_known_ORACLE', 'E0_solver')]
    adq = ['arkit_ipad', 'av2_ring', 'sun_kv1', 'sun_kv2', 'sun_realsense']
    M = np.array([[e['per_family'][n][f]['absrel'] / e['per_family'][b][f]['absrel'] - 1 for f in adq] for n, b in show])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    im = ax.imshow(np.clip(M, -0.3, 0.5), cmap='RdBu_r', vmin=-0.3, vmax=0.3, aspect='auto')
    ax.set_xticks(range(len(adq))); ax.set_xticklabels(adq, rotation=20); ax.set_yticks(range(len(show))); ax.set_yticklabels([s[0] for s in show])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f'{M[i, j]:+.2f}', ha='center', va='center', fontsize=8)
    fig.colorbar(im, label='AbsRel relative change vs untrained ensemble (E0)'); ax.set_title('Camera-assisted ensemble variants vs E0 (adequate families)')
    fig.tight_layout(); fig.savefig(FIG / 'fig2_arm_heatmap.png', dpi=130); plt.close(fig)
    np.savetxt(FIG / 'fig2_arm_heatmap_data.csv', M, delimiter=',', header=','.join(adq), comments='')
    fig, ax = plt.subplots(figsize=(7, 3.6))
    cats = list(td['categories'])
    ax.bar(np.arange(len(cats)) - 0.2, [td['categories'][c]['n_detected'] for c in cats], 0.4, label='detected')
    ax.bar(np.arange(len(cats)) + 0.2, [td['categories'][c]['n_gt_valid'] for c in cats], 0.4, label='GT-measurable')
    ax.set_xticks(range(len(cats))); ax.set_xticklabels([c.replace('_', '\n', 1) for c in cats], fontsize=7, rotation=0); ax.legend(); ax.set_title('Tier-1 sample (134 views): detections by size-table entry')
    fig.tight_layout(); fig.savefig(FIG / 'fig3_tier1_categories.png', dpi=130); plt.close(fig)
    print('tables:', sorted(p.name for p in TAB.iterdir()))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
