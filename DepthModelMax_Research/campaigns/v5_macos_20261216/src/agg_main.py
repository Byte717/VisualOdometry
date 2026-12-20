"""Aggregate D001 records into tidy tables (per-image CSV, model x domain summaries, oracle tables, swaps, archive cross-check)."""
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camp  # noqa: E402

ARCHIVE_PER_IMAGE = {
    # (model, camera) -> {domain: path to an archived result json holding per_image rows indexed by archive row id}
}


def tidy(rec_path, models_ok=None):
    import pandas as pd
    rows, swaps = [], []
    for line in Path(rec_path).read_text().splitlines():
        r = json.loads(line)
        if r.get('excluded'):
            continue
        for model, m in r['models'].items():
            for cam in ('unknown', 'known'):
                if cam not in m:
                    continue
                c = m[cam]
                fm = c.get('final_metrics') or {}
                bm = c.get('base_metrics') or {}
                row = {'domain': r['domain'], 'index': r['index'], 'source': r['source'], 'scene': r['scene'], 'model': model,
                       'cam': cam, 'tokens': r.get('tokens', 1800), 'gt_pixels': r['gt_pixels'], 'gt_median': r['gt_median'],
                       'metric_scale': m['metric_scale'], 'focal': c['focal'], 'shift': c['shift'], 'delta_global': c['delta_global'],
                       'z_median': c['z_median'], 'z_nonpositive_px': c['z_nonpositive_px'], 'raw_invalid_px': c['raw_invalid_px'],
                       'n_invalid_gt': c['n_invalid_gt_final'], 'model_valid_frac': c['model_valid_frac'],
                       'forward_s': m['forward_s'], 'solve_s': c['solve_s'], 'rss_gb': m['memory']['process_max_rss_bytes'] / 1e9,
                       'mps_driver_gb': m['memory'].get('mps_driver_allocated_bytes', 0) / 1e9,
                       'base_abs_rel': bm.get('abs_rel')}
                for k in ('abs_rel', 'sq_rel', 'rmse', 'mae', 'log_rmse', 'd1', 'd2', 'd3', 'aligned_abs_rel', 'edge_abs_rel',
                          'edge_f1', 'edge_abs_rel_aligned', 'normal_err_deg', 'log_scale', 'n_scored'):
                    row[k] = fm.get(k)
                for k in ('log_ratio_median_of_medians', 'log_ratio_mean', 'log_ratio_median_px', 'log_ratio_std_px',
                          'absrel_at_median_scale', 'absrel_at_one', 'rmse_at_oracle_rmse'):
                    row[k] = c.get(k)
                for k, v in (c.get('oracle_scalar') or {}).items():
                    row[f'oracle_s_{k}'] = v
                for k, v in (c.get('absrel_at_oracle') or {}).items():
                    row[f'absrel_at_oracle_{k}'] = v
                rows.append(row)
        for key, met in (r.get('swaps') or {}).items():
            x, cam, kind = key.split('|')
            swaps.append({'domain': r['domain'], 'index': r['index'], 'model': x, 'cam': cam, 'variant': kind,
                          'abs_rel': None if met is None else met['abs_rel'], 'aligned_abs_rel': None if met is None else met.get('aligned_abs_rel')})
    return pd.DataFrame(rows), pd.DataFrame(swaps)


def archive_rowmap():
    path = camp.CAMPAIGN / 'manifests' / 'cohort_v1_rowmap.json'
    if path.exists():
        return json.loads(path.read_text())
    import cohort
    man = cohort.manifest()
    out = {}
    for domain, spec in man['domains'].items():
        zf = zipfile.ZipFile(camp.SCRATCH / 'archives' / f"{spec['archive']}.zip")
        full = [r['source'] for r in cohort.archive_rows(zf, None)]
        pos = {s: k for k, s in enumerate(full)}
        out[domain] = {str(e['index']): pos[e['source']] for e in spec['entries']}
    camp.save_json(path, out)
    return out


def summarize(df):
    import numpy as np
    g = df.groupby(['model', 'cam', 'domain'])
    s = g.agg(n=('abs_rel', 'size'), abs_rel=('abs_rel', 'mean'), sq_rel=('sq_rel', 'mean'), rmse=('rmse', 'mean'), mae=('mae', 'mean'),
              d1=('d1', 'mean'), d2=('d2', 'mean'), d3=('d3', 'mean'), aligned_abs_rel=('aligned_abs_rel', 'mean'),
              oracle_absrel=('absrel_at_oracle_absrel', 'mean'), edge_abs_rel=('edge_abs_rel', 'mean'),
              edge_abs_rel_aligned=('edge_abs_rel_aligned', 'mean'), edge_f1=('edge_f1', 'mean'),
              normal_err_deg=('normal_err_deg', 'mean'), log_ratio_mean=('log_ratio_median_of_medians', 'mean'),
              log_ratio_std=('log_ratio_median_of_medians', 'std'), failures=('n_invalid_gt', lambda x: int((x > 0).sum())),
              z_nonpositive_images=('z_nonpositive_px', lambda x: int((x > 0).sum())), forward_s=('forward_s', 'mean'),
              solve_s=('solve_s', 'mean'), focal=('focal', 'mean'), shift=('shift', 'mean'), metric_scale=('metric_scale', 'mean'),
              delta_global=('delta_global', 'mean')).reset_index()
    s['scale_bias'] = np.exp(s['log_ratio_mean']) - 1
    return s


def main(argc, *argv):
    import numpy as np
    import pandas as pd
    d = camp.CAMPAIGN / 'experiments' / (argv[1] if argc > 1 else 'D001_main')
    df, sw = tidy(d / 'records.jsonl')
    df.to_csv(d / 'per_image.csv', index=False)
    sw.to_csv(d / 'swaps_per_image.csv', index=False)
    s = summarize(df)
    s.to_csv(d / 'summary_model_domain_camera.csv', index=False)
    swm = sw.groupby(['model', 'cam', 'variant', 'domain'])['abs_rel'].mean().reset_index()
    swm.to_csv(d / 'swaps_summary.csv', index=False)
    print(s[s.cam == 'unknown'][['model', 'domain', 'n', 'abs_rel', 'aligned_abs_rel', 'oracle_absrel', 'scale_bias', 'failures']].to_string())
    # archive cross-check (A.vitl / A.vitb etc. on kitti and eth3d, unknown camera, common protocol) at image level
    root = camp.RESEARCH / 'benchmarks' / 'raw'
    rowmap = archive_rowmap()
    cmp_rows = []
    sources = {('A.vitl', 'kitti'): root / '_v5_followup_vitl_fullwindow/final/A.vitl/unknown/kitti_reserved.json',
               ('vitl.decoder.w0411', 'kitti'): root / '_v5_followup_vitl_fullwindow/final/vitl.decoder.w0411/unknown/kitti_reserved.json',
               ('A.vitb', 'kitti'): root / '_v5_followup_vitl_fullwindow/final/A.vitb/unknown/kitti_reserved.json',
               ('V4-A1', 'kitti'): root / '_v5_followup_vitl_fullwindow/final/V4-A1/unknown/kitti_reserved.json'}
    for (model, domain), path in sources.items():
        if not path.exists():
            continue
        arch = {r['id']: r for r in json.loads(path.read_text())['cell']['per_image']}
        for _, r in df[(df.model == model) & (df.domain == domain) & (df.cam == 'unknown')].iterrows():
            a = arch.get(rowmap[domain][str(int(r['index']))])
            if a:
                cmp_rows.append({'model': model, 'domain': domain, 'index': int(r['index']), 'archive_row': rowmap[domain][str(int(r['index']))],
                                 'abs_rel_local': r['abs_rel'], 'abs_rel_archive': a['abs_rel'], 'aligned_local': r['aligned_abs_rel'],
                                 'aligned_archive': a['aligned_abs_rel'], 'log_scale_local': r['log_scale'], 'log_scale_archive': a['log_scale']})
    ar = pd.DataFrame(cmp_rows)
    if len(ar):
        ar['abs_diff'] = (ar.abs_rel_local - ar.abs_rel_archive).abs()
        ar.to_csv(d / 'archive_crosscheck_per_image.csv', index=False)
        print(ar.groupby(['model', 'domain']).agg(n=('abs_diff', 'size'), mean_local=('abs_rel_local', 'mean'), mean_archive=('abs_rel_archive', 'mean'),
                                                  max_abs_diff=('abs_diff', 'max'), median_abs_diff=('abs_diff', 'median')).to_string())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
