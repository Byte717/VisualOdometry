"""V601 aggregation: tables + bootstrap CIs from experiments/V601_gateA/{matched,native}/records.jsonl -> experiments/V601_gateA/*.csv, results.csv rows.

Aggregation (identical for every term): per-image value -> mean over images within a domain -> geometric mean over the five domains (composite)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
DOMS = ['nyu', 'diode_indoor', 'diode_outdoor', 'kitti', 'eth3d']
RUNGS = [('raw', 'absrel_raw'), ('scale', 'absrel_scale'), ('scale_shift', 'absrel_scale_shift'), ('inv_affine', 'absrel_inv_affine'),
         ('median_aligned', 'absrel_median_aligned')]


def load(exp):
    rows = []
    for protocol in ('matched', 'native'):
        p = exp / protocol / 'records.jsonl'
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            r = json.loads(line)
            for name, m in r['models'].items():
                for cam in ('unknown', 'known'):
                    if cam not in m:
                        continue
                    for solver, c in m[cam].items():
                        if c.get('failed') or 'metrics' not in c:
                            rows.append({'protocol': protocol, 'domain': r['domain'], 'index': r['index'], 'scene': r['scene'], 'model': name,
                                         'camera': cam, 'solver': solver, 'failed': True})
                            continue
                        met = c['metrics']
                        d = {'protocol': protocol, 'domain': r['domain'], 'index': r['index'], 'scene': r['scene'], 'model': name, 'camera': cam,
                             'solver': solver, 'failed': False, 'forward_s': m['forward_s'], 'focal': c['focal'], 'shift': c['shift'],
                             'invalid_gt_px': c['invalid_gt_px'], 'gt_pixels': r['gt_pixels'], 'abs_rel': met['abs_rel'], 'sq_rel': met.get('sq_rel'),
                             'rmse': met.get('rmse'), 'mae': met.get('mae'), 'd1': met.get('d1'), 'd2': met.get('d2'), 'd3': met.get('d3'),
                             'aligned_abs_rel': met.get('aligned_abs_rel'), 'log_scale': met.get('log_scale'),
                             'edge_abs_rel_aligned': c.get('edge_abs_rel_aligned'), 'edge_f1': met.get('edge_f1')}
                        L = c.get('ladder')
                        if L:
                            for k in ('absrel_raw', 'absrel_scale', 'absrel_scale_shift', 'absrel_inv_affine', 'absrel_median_aligned', 'scale_s'):
                                d[k] = L[k]
                            sp = L.get('spatial')
                            if sp:
                                d['sp_raw'], d['sp_global'], d['sp_spatial'] = sp['raw'], sp['global_support'], sp['spatial_support']
                        rows.append(d)
    return pd.DataFrame(rows)


def composite(df, col):
    per = df.groupby('domain')[col].mean()
    per = per.reindex(DOMS)
    return float(np.exp(np.log(per).mean())) if per.notna().all() else float('nan')


def boot(df_a, df_b, col, n=2000, seed=0):
    """Scene-cluster paired bootstrap of relative change of the composite: (comp_b - comp_a) / comp_a."""
    a = df_a.set_index(['domain', 'index'])[col]
    b = df_b.set_index(['domain', 'index'])[col]
    idx = a.index.intersection(b.index)
    a, b = a.loc[idx], b.loc[idx]
    scene = df_a.drop_duplicates(['domain', 'index']).set_index(['domain', 'index']).loc[idx, 'scene']
    rng = np.random.default_rng(seed)
    cl = {d: [list(g.index) for _, g in scene[scene.index.get_level_values(0) == d].groupby(scene[scene.index.get_level_values(0) == d])] for d in DOMS}
    out = []
    for _ in range(n):
        ca, cb = [], []
        for d in DOMS:
            groups = cl[d]
            pick = rng.integers(0, len(groups), len(groups))
            ids = [i for k in pick for i in groups[k]]
            ca.append(np.log(a.loc[ids].mean())); cb.append(np.log(b.loc[ids].mean()))
        out.append(np.exp(np.mean(cb) - np.mean(ca)) - 1)
    pt = np.exp(np.mean([np.log(b.loc[[i for i in idx if i[0] == d]].mean()) - np.log(a.loc[[i for i in idx if i[0] == d]].mean()) for d in DOMS])) - 1
    return float(pt), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main(argc, *argv):
    from depthModelMax.v6 import campaign as C
    exp = C.CAMPAIGN / 'experiments' / 'V601_gateA'
    df = load(exp)
    df.to_csv(exp / 'per_image.csv', index=False)
    head = df[(~df.failed) & (df.solver.isin(['lm', 'None']))].copy()
    tables = []
    for (proto, model, cam), g in head.groupby(['protocol', 'model', 'camera']):
        row = {'protocol': proto, 'model': model, 'camera': cam, 'n_images': len(g)}
        for name, col in RUNGS:
            row[f'composite_{name}'] = composite(g, col)
        for col in ('abs_rel', 'sq_rel', 'rmse', 'mae', 'd1', 'aligned_abs_rel', 'edge_abs_rel_aligned'):
            row[f'composite_{col}'] = composite(g, col) if g[col].notna().any() else float('nan')
        for dm in DOMS:
            gd = g[g.domain == dm]
            for name, col in RUNGS:
                row[f'{dm}_{name}'] = gd[col].mean()
        row['invalid_gt_px_frac'] = g.invalid_gt_px.sum() / g.gt_pixels.sum()
        row['forward_s_mean'] = g.forward_s.mean()
        row['median_log_scale'] = g.log_scale.median()
        for c in ('sp_raw', 'sp_global', 'sp_spatial'):
            row[f'composite_{c}'] = composite(g.dropna(subset=[c]), c) if g[c].notna().sum() > 150 else float('nan')
        tables.append(row)
    T = pd.DataFrame(tables)
    T.to_csv(exp / 'composite_table.csv', index=False)
    fails = df[df.failed].groupby(['protocol', 'model', 'camera', 'solver']).size()
    fails.to_csv(exp / 'failures.csv')
    # solver comparison (MoGe family): lm vs robust, same images
    sv = []
    for (proto, model, cam), g in df[(~df.failed) & df.solver.isin(['lm', 'robust'])].groupby(['protocol', 'model', 'camera']):
        a, b = g[g.solver == 'lm'].set_index(['domain', 'index']), g[g.solver == 'robust'].set_index(['domain', 'index'])
        idx = a.index.intersection(b.index)
        if len(idx):
            sv.append({'protocol': proto, 'model': model, 'camera': cam, 'n': len(idx), 'max_abs_diff_absrel': float((a.loc[idx].abs_rel - b.loc[idx].abs_rel).abs().max()),
                       'mean_abs_diff_absrel': float((a.loc[idx].abs_rel - b.loc[idx].abs_rel).abs().mean()), 'max_abs_diff_shift': float((a.loc[idx]['shift'] - b.loc[idx]['shift']).abs().max()),
                       'lm_failed': int(df[(df.protocol == proto) & (df.model == model) & (df.camera == cam) & (df.solver == 'lm') & df.failed].shape[0]),
                       'robust_failed': int(df[(df.protocol == proto) & (df.model == model) & (df.camera == cam) & (df.solver == 'robust') & df.failed].shape[0])})
    pd.DataFrame(sv).to_csv(exp / 'solver_lm_vs_robust.csv', index=False)
    # paired comparisons vs A.vitl
    cmp = []
    for proto in head.protocol.unique():
        for cam in ('unknown', 'known'):
            ref = head[(head.protocol == proto) & (head.model == 'A.vitl') & (head.camera == cam)]
            for model in head.model.unique():
                if model == 'A.vitl':
                    continue
                g = head[(head.protocol == proto) & (head.model == model) & (head.camera == cam)]
                if len(g) < 100 or len(ref) < 100:
                    continue
                for col in ('abs_rel', 'aligned_abs_rel', 'absrel_scale'):
                    pt, lo, hi = boot(ref, g, col)
                    cmp.append({'protocol': proto, 'camera': cam, 'model': model, 'ref': 'A.vitl', 'metric': col, 'rel_change': pt, 'ci_lo': lo, 'ci_hi': hi})
    pd.DataFrame(cmp).to_csv(exp / 'paired_vs_Avitl.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(T[['protocol', 'model', 'camera', 'n_images', 'composite_raw', 'composite_median_aligned', 'composite_scale', 'composite_scale_shift', 'composite_inv_affine', 'composite_sp_raw', 'composite_sp_global', 'composite_sp_spatial', 'invalid_gt_px_frac', 'forward_s_mean']].round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
