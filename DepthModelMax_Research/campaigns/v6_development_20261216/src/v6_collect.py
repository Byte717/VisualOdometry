"""Collect the V603-V611 experiment CSVs into the campaign results.csv (long format, one row per model x metric) and a consolidated summary JSON.
Rows are labelled with protocol/status; V601 rows were written when that experiment finished. Re-running replaces earlier V603+ rows (idempotent)."""
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))


def main(argc, *argv):
    import pandas as pd
    from depthModelMax.v6 import campaign as C
    path = C.CAMPAIGN / 'results.csv'
    keep = [r for r in csv.DictReader(open(path))] if path.exists() else []
    keep = [r for r in keep if r['id'] == 'V601']
    rows = []
    E = C.CAMPAIGN / 'experiments'

    def add(i, exp, model, domain, protocol, camera, metric, value, n, note):
        if value is None or (isinstance(value, float) and value != value):
            return
        rows.append({'id': i, 'timestamp': C.now(), 'experiment': exp, 'model': model, 'domain': domain, 'protocol': protocol, 'camera': camera,
                     'device': 'cpu(heads)/mps(features)', 'metric': metric, 'value': value, 'n_images': n, 'status': 'ok', 'note': note})

    for d in sorted(x for x in E.glob('V604*_scale_*') if 'pre' not in x.name):
        f = d / 'scale_results.csv'
        if not f.exists():
            continue
        found, regime = d.name.split('_scale_')[1].rsplit('_', 1)
        for _, r in pd.read_csv(f).iterrows():
            for m in ('composite_absrel', 'baseline_composite', 'rel_change_vs_baseline', 'oracle_fraction_recovered', 'corr_with_oracle', 'worst_domain_rel_change'):
                add('V604', d.name, f'{found}+{r.model}', '5-domain dev composite', 'dev originals; short384; fp32', 'unknown' if regime == 'U' else 'known', m, float(r[m]), int(r.n),
                    'NEW cohort (AV2+SUN RGB-D), scene-disjoint dev; head trained on train bucket')
    for d in sorted(x for x in E.glob('V608*_pipeline_*') if 'pre' not in x.name):
        f = d / 'pipeline_results.csv'
        found = d.name.split('_pipeline_')[1]
        for _, r in pd.read_csv(f).iterrows():
            for m in ('composite_absrel', 'rel_vs_unknown_baseline', 'worst_domain_rel_vs_unknown', 'rmse_logf'):
                add('V608', d.name, f'{found}+cam:{r.camera}+scale:{r.scale}', '5-domain dev composite', 'dev originals', 'estimated', m, float(r[m]), None, 'full pipeline on cached evidence')
    for d in sorted(x for x in E.glob('V603*_camera_*') if 'pre' not in x.name):
        f = d / 'camera_results.csv'
        found = d.name.split('_camera_')[1]
        for _, r in pd.read_csv(f).iterrows():
            for m in ('rmse_logf', 'bias_logf', 'absrel_raw_composite'):
                add('V603', d.name, f'{found}+{r.estimator}', r.eval_set, 'dev', 'estimated', m, float(r[m]) if pd.notna(r[m]) else None, int(r.n), 'camera estimation, target log focal (MoGe convention)')
    for d in sorted(x for x in E.glob('V605*_dist_*') if 'pre' not in x.name):
        f = d / 'dist_results.csv'
        found = d.name.split('_dist_')[1]
        for _, r in pd.read_csv(f).iterrows():
            for m in ('composite_absrel', 'rel_vs_baseline', 'nll_binned', 'cal_coverage_50', 'cal_coverage_80', 'worst_domain_rel'):
                add('V605' if 'alpha' not in r.model and 'conf' not in r.model and 'gate' not in r.model and 'shrink' not in r.model else 'V606', d.name, f'{found}+{r.model}', '5-domain dev composite', 'dev originals', 'unknown', m,
                    float(r[m]) if m in r and pd.notna(r[m]) else None, None, 'distributional / risk-aware readouts')
    for d in sorted(x for x in E.glob('V609*_spatial_*') if 'pre' not in x.name):
        found = d.name.split('_spatial_')[1]
        for _, r in pd.read_csv(d / 'spatial_results.csv').iterrows():
            for m in ('composite_absrel', 'rel_vs_baseline', 'shape_rel_change', 'mean_abs_pixel_offset'):
                add('V609', d.name, f'{found}+{r.model}', '5-domain dev composite', 'dev originals', 'unknown', m, float(r[m]), None, 'regional spatial residual')
    for d in sorted(x for x in E.glob('V611*_ft_scalehead_*') if 'pre' not in x.name):
        found = d.name.split('_ft_scalehead_')[1]
        for _, r in pd.read_csv(d / 'ft_results.csv').iterrows():
            for m in ('composite_absrel', 'rel_vs_baseline'):
                add('V611', d.name, f'{found}+{r.model}', '5-domain dev composite', 'dev originals', 'unknown', m, float(r[m]), None, 'fine-tuned foundation scale head, geometry frozen')
    for d in sorted(x for x in E.glob('V610*_scaling_*') if 'pre' not in x.name):
        found = d.name.split('_scaling_')[1]
        for _, r in pd.read_csv(d / 'scaling_results.csv').iterrows():
            for m in ('rel_vs_baseline', 'oracle_fraction_recovered', 'worst_domain_rel'):
                add('V610', d.name, f'{found}+{r.axis}={r.level}/seed{r.seed}', '5-domain dev composite', 'dev originals', 'unknown', m, float(r[m]), int(r.n_train_views), 'scaling diagnostics (n_train_views in n_images)')
    for f in sorted((E / 'V607_newcohort_ladder').glob('composite.csv')):
        for _, r in pd.read_csv(f).iterrows():
            for m in [c for c in r.index if c.startswith('composite_')]:
                add('V607', 'newcohort_ladder', r.foundation, '5-domain dev composite', 'dev originals; pixel samples', r.camera, m, float(r[m]), int(r.n_views), 'oracle ladder on NEW cohort (diagnostic)')
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, C.RESULT_FIELDS if hasattr(C, 'RESULT_FIELDS') else list(keep[0].keys()))
        w.writeheader()
        for r in keep + rows:
            w.writerow({k: r.get(k, '') for k in w.fieldnames})
    print('results.csv rows', len(keep) + len(rows))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
