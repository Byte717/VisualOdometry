"""R02 — read-only re-analysis of EXISTING per-view outputs: are the foundations' focal errors and scale errors independent enough
for label-free fusion?  (No caches, no models, dev views only.)

Per view v and foundation F (ViT-B, ViT-L, FoundationGeo):
  dlogf_F(v) = log f_solver,F(v) - log f_true(v)       (V603 predictions)
  y*_U,F(v), y*_K,F(v)                                 (V607 per-view oracle log scale, unknown / known camera)
  e_cam,F = y*_U,F - y*_K,F
Approximations (labelled as such in the review): the geometric-mean depth ensemble of two foundations needs a correction close to the
average of their y* (exact for the log-mean if both are evaluated on the same pixels with an L1-in-log optimal scalar; AbsRel's weighted
median is not linear, so this is an approximation). Focal consensus: log f_c = mean of the solvers' log f; the camera part of each model's
error at the consensus focal is predicted with the measured per-model linear slope e_cam ~ b_F * dlogf (R01) -- a MODEL-BASED estimate.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CAMP = HERE.parent


def main(argc: int, *argv: str) -> int:
    import numpy as np
    import pandas as pd
    pv = pd.read_csv(CAMP / 'experiments' / 'V607_newcohort_ladder' / 'per_view.csv')
    fs = ['A.vitb', 'A.vitl', 'foundationgeo']
    df = None
    for f in fs:
        z = np.load(CAMP / 'experiments' / f'V603_camera_{f}' / 'predictions.npz')
        cam = pd.DataFrame({'view_id': z['view_id'], f'dlogf_{f}': z['A_geometric(solver)'] - z['F_true']}).set_index('view_id')
        y = pv[pv.foundation == f].pivot_table(index=['view_id', 'domain'], columns='camera', values='log_scale_star').reset_index().set_index('view_id')
        y = y.rename(columns={'unknown': f'yU_{f}', 'known': f'yK_{f}'})
        t = y.join(cam, how='inner')
        df = t if df is None else df.join(t.drop(columns=['domain']), how='inner')
    df = df.dropna()
    rows = {}
    rows['n_views'] = len(df)
    rows['corr_dlogf'] = {f'{a}|{b}': float(np.corrcoef(df[f'dlogf_{a}'], df[f'dlogf_{b}'])[0, 1]) for i, a in enumerate(fs) for b in fs[i + 1:]}
    rows['rms_dlogf'] = {f: float(np.sqrt(np.mean(df[f'dlogf_{f}'] ** 2))) for f in fs}
    lc = (df['dlogf_A.vitl'] + df['dlogf_foundationgeo']) / 2
    lc3 = (df['dlogf_A.vitb'] + df['dlogf_A.vitl'] + df['dlogf_foundationgeo']) / 3
    rows['rms_dlogf_consensus_L_FG'] = float(np.sqrt(np.mean(lc ** 2)))
    rows['rms_dlogf_consensus_all3'] = float(np.sqrt(np.mean(lc3 ** 2)))
    rows['rms_dlogf_consensus_L_FG_debiased_by_train_mean'] = None    # bias removal would need train views; not done here
    slopes = {'A.vitb': -0.5342, 'A.vitl': -0.448, 'foundationgeo': -0.6048}   # R01 pooled slopes
    est = {}
    for f in ('A.vitl', 'foundationgeo'):
        ecam = df[f'yU_{f}'] - df[f'yK_{f}']
        resid = ecam - slopes[f] * df[f'dlogf_{f}']
        yU_cons = df[f'yK_{f}'] + slopes[f] * lc + resid
        est[f] = {'rms_yU_own_solver': float(np.sqrt(np.mean(df[f'yU_{f}'] ** 2))), 'rms_yK_true_focal': float(np.sqrt(np.mean(df[f'yK_{f}'] ** 2))),
                  'rms_yU_consensus_focal_MODEL_ESTIMATE': float(np.sqrt(np.mean(yU_cons ** 2))),
                  'sd_yU_own': float(df[f'yU_{f}'].std()), 'sd_yU_consensus_MODEL_ESTIMATE': float(yU_cons.std())}
    rows['consensus_focal_effect'] = est
    # y* complementarity, decomposed into camera and physical-scale parts
    a, b = 'A.vitl', 'foundationgeo'
    for reg in ('U', 'K'):
        ya, yb = df[f'y{reg}_{a}'], df[f'y{reg}_{b}']
        rows[f'y{reg}_corr_L_FG'] = float(np.corrcoef(ya, yb)[0, 1])
        rows[f'y{reg}_rms_L'] = float(np.sqrt(np.mean(ya ** 2))); rows[f'y{reg}_rms_FG'] = float(np.sqrt(np.mean(yb ** 2)))
        rows[f'y{reg}_rms_avg_L_FG(approx ensemble)'] = float(np.sqrt(np.mean(((ya + yb) / 2) ** 2)))
        rows[f'y{reg}_sd_avg_L_FG'] = float(((ya + yb) / 2).std())
    ea = df[f'yU_{a}'] - df[f'yK_{a}']; eb = df[f'yU_{b}'] - df[f'yK_{b}']
    rows['e_cam_corr_L_FG'] = float(np.corrcoef(ea, eb)[0, 1])
    # per-domain bias of the approximate ensemble vs the members
    per = []
    for d, g in df.groupby('domain'):
        per.append({'domain': d, 'n': len(g), 'mean_yU_L': g[f'yU_{a}'].mean(), 'mean_yU_FG': g[f'yU_{b}'].mean(), 'mean_yU_avg': ((g[f'yU_{a}'] + g[f'yU_{b}']) / 2).mean(),
                    'sd_yU_L': g[f'yU_{a}'].std(), 'sd_yU_FG': g[f'yU_{b}'].std(), 'sd_yU_avg': ((g[f'yU_{a}'] + g[f'yU_{b}']) / 2).std(),
                    'mean_dlogf_L': g[f'dlogf_{a}'].mean(), 'mean_dlogf_FG': g[f'dlogf_{b}'].mean(), 'corr_dlogf_L_FG': float(np.corrcoef(g[f'dlogf_{a}'], g[f'dlogf_{b}'])[0, 1])})
    pd.DataFrame(per).to_csv(HERE / 'data' / 'r02_ensemble_per_domain.csv', index=False)
    (HERE / 'data' / 'r02_summary.json').write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1)); print(pd.DataFrame(per).round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
