"""Summarise D003 real-image camera attribution (reads real_camera_variants.csv)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import camp
import numpy as np, pandas as pd

def main(argc, *argv):
    d = camp.CAMPAIGN / 'experiments' / 'D003_solver'
    df = pd.read_csv(d / 'real_camera_variants.csv')
    lm = df[df.solver == 'moge_lm']
    out = {'rows': int(len(df)), 'images_per_domain': 8}
    key = ['domain', 'index', 'model']
    ref = lm[lm.tag == 'solver=known cam=known'].set_index(key)
    el = {}
    for m in lm.model.unique():
        r = ref.xs(m, level='model')
        for e in (0.8, 0.9, 0.95, 1.05, 1.1, 1.2):
            t = lm[(lm.tag == f'solver fx*{e:.2f} (cam true)') & (lm.model == m)].set_index(['domain', 'index'])
            slope = (t.log_ratio_median - r.log_ratio_median.reindex(t.index)) / np.log(e)
            el.setdefault(m, {})[f'fx*{e}'] = {'elasticity_dlogdepth_dlogfx': float(slope.mean()), 'sd': float(slope.std()),
                                               'abs_rel': float(t.abs_rel.mean()), 'abs_rel_true_K': float(r.xs(m, level='model').abs_rel.mean()) if False else float(r.abs_rel.mean())}
    out['solver_focal_elasticity'] = el
    base = lm[lm.tag == 'solver=unk cam=unk'].set_index(key)
    cam = {}
    for m in ('vitl.scale.s1', 'vitl.decoder.w0411', 'V4-A1'):
        entry = {}
        for tag in lm.tag.unique():
            if tag.startswith('solver true (cam') or tag.startswith('cam cx') or tag in ('solver=known cam=zeros', 'solver=unk cam=known', 'solver=known cam=known'):
                t = lm[(lm.tag == tag) & (lm.model == m)].set_index(['domain', 'index'])
                if len(t):
                    b = lm[(lm.tag == 'solver=known cam=known') & (lm.model == m)].set_index(['domain', 'index']) if tag.startswith('solver true') or tag.startswith('cam cx') else base.xs(m, level='model')
                    entry[tag] = {'mean_delta_g': float(t.delta_global.mean()), 'delta_g_change_vs_reference': float((t.delta_global - b.delta_global.reindex(t.index)).abs().mean()),
                                  'max_abs_delta_g_change': float((t.delta_global - b.delta_global.reindex(t.index)).abs().max())}
        cam[m] = entry
    out['camera_feature_sensitivity_of_delta_g'] = cam
    camera_mode = {}
    for m in lm.model.unique():
        for tag in ('solver=unk cam=unk', 'solver=known cam=known', 'solver=known cam=zeros', 'solver=unk cam=known', 'solver uses fy as fx'):
            t = lm[(lm.tag == tag) & (lm.model == m)]
            if len(t):
                camera_mode[f'{m}|{tag}'] = {'abs_rel': float(t.abs_rel.mean()), 'median_log_scale_ratio': float(t.log_ratio_median.mean()), 'delta_g': float(t.delta_global.mean())}
    out['camera_mode_matrix'] = camera_mode
    k = key + ['tag']
    a, b = lm.set_index(k), df[df.solver == 'robust'].set_index(k)
    j = a.join(b, rsuffix='_r', how='inner')
    out['robust_vs_lm_on_real'] = {'n_cases': int(len(j)), 'max_abs_focal_diff': float((j['focal_r'] - j['focal']).abs().max()), 'max_abs_shift_diff': float((j['shift_r'] - j['shift']).abs().max()),
                                   'max_abs_absrel_diff': float((j['abs_rel_r'] - j['abs_rel']).abs().max()), 'cases_shift_diff_gt_1e-3': int(((j['shift_r'] - j['shift']).abs() > 1e-3).sum()),
                                   'invalid_gt_px_total_lm': int(lm.invalid_gt_px.sum()), 'nonpositive_z_px_total_lm': int(lm.nonpositive_z_px.sum())}
    camp.save_json(d / 'd003_real_summary.json', out)
    print(json.dumps(out['robust_vs_lm_on_real'])); print(json.dumps(out['solver_focal_elasticity']['A.vitl'], indent=0)[:900])
    print(json.dumps(out['camera_feature_sensitivity_of_delta_g']['V4-A1'], indent=0)[:900])
    return 0

if __name__ == '__main__':
    argv = sys.argv; exit(main(len(argv), *argv))
