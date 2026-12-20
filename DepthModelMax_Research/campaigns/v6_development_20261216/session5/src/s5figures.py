import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
S5 = Path(__file__).resolve().parents[1]
(S5 / 'figures').mkdir(exist_ok=True)
# Fig 1: Phase-1 validation
av = json.loads((S5 / 'tables' / 'av2_geometry_validation.json').read_text())['summary']
et = json.loads((S5 / 'tables' / 'eth3d_geometry_validation_meadow_office_courtyard_kicker.json').read_text())
keys = ['true', 'scale_t_0.9', 'scale_t_1.1', 'scale_t_0.8', 'scale_t_1.25', 'rot_1deg', 'rot_3deg', 'timeshift_+100ms', 'timeshift_-100ms', 'zero_translation', 'other_pair_pose']
vals = [av[k]['mean_median_abs_diff'] for k in keys]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
ax[0].bar(range(len(keys)), vals); ax[0].set_xticks(range(len(keys))); ax[0].set_xticklabels(keys, rotation=60, ha='right', fontsize=8)
ax[0].set_ylabel('median |I_A - I_B| (grey levels), mean over 988 pairs'); ax[0].set_title('AV2: photometric agreement is best at the TRUE metric pose')
rows = []
for scene, d in et.items():
    s = d['summary']
    rows.append({'scene': scene, 'z_median_resid': s['z']['median_of_median_abs_logratio'], 'ray_median_resid': s['ray']['median_of_median_abs_logratio'], **{f'perturb_{k}': v['median_of_median_abs_logratio'] for k, v in s['perturbation_z'].items()}})
df = pd.DataFrame(rows); df.to_csv(S5 / 'figures' / 'fig_phase1_eth3d.csv', index=False)
x = np.arange(len(df)); w = 0.14
for i, c in enumerate(['z_median_resid', 'ray_median_resid', 'perturb_scale_t_1.05', 'perturb_rot_0.5deg', 'perturb_rot_2deg', 'perturb_focal_1.01']):
    ax[1].bar(x + (i - 2.5) * w, df[c], w, label=c)
ax[1].set_yscale('log'); ax[1].set_xticks(x); ax[1].set_xticklabels(df.scene); ax[1].legend(fontsize=7); ax[1].set_title('ETH3D GT-GT reprojection residual (median |log ratio|)')
fig.tight_layout(); fig.savefig(S5 / 'figures' / 'fig_phase1_validation.png', dpi=110)
pd.DataFrame({'perturbation': keys, 'av2_mean_median_abs_diff': vals}).to_csv(S5 / 'figures' / 'fig_phase1_av2.csv', index=False)
# Fig 2: estimator scatter
d = pd.DataFrame([json.loads(l) for l in (S5 / 'experiments' / 'diag_A.vitb_all.jsonl').read_text().splitlines()])
fig, ax = plt.subplots(2, 2, figsize=(11, 9))
out = []
for i, ds in enumerate(('av2', 'eth3d')):
    g = d[(d.dataset == ds) & (d.regime == 'U') & np.isfinite(d.y_hat2_A) & np.isfinite(d.y_hat2_B) & np.isfinite(d.y_star_B)]
    ax[0, i].scatter(g.y_star_A, g.y_hat2_A, s=4, alpha=.4); ax[0, i].plot([-.6, .6], [-.6, .6], 'k--', lw=.6)
    ax[0, i].set_xlim(-.6, .6); ax[0, i].set_ylim(-.8, .8); ax[0, i].set_xlabel('oracle y*_A'); ax[0, i].set_ylabel('label-free estimate (two-scale)'); ax[0, i].set_title(f'{ds} U: absolute scale (corr {np.corrcoef(g.y_star_A, g.y_hat2_A)[0, 1]:.2f})')
    dt, dh = (g.y_star_B - g.y_star_A).values, (g.y_hat2_B - g.y_hat2_A).values
    ax[1, i].scatter(dt, dh, s=4, alpha=.4); ax[1, i].plot([-1, 1], [-1, 1], 'k--', lw=.6)
    ax[1, i].set_xlim(-1, 1); ax[1, i].set_ylim(-1, 1); ax[1, i].set_xlabel('oracle relative scale y*_B - y*_A'); ax[1, i].set_ylabel('estimated relative scale'); ax[1, i].set_title(f'{ds} U: RELATIVE scale (corr {np.corrcoef(dt, dh)[0, 1]:.2f})')
    out.append(pd.DataFrame({'dataset': ds, 'y_star_A': g.y_star_A.values, 'y_hat2_A': g.y_hat2_A.values, 'rel_true': dt, 'rel_est': dh}))
pd.concat(out).to_csv(S5 / 'figures' / 'fig_phase2_scatter_vitb_U.csv', index=False)
fig.tight_layout(); fig.savefig(S5 / 'figures' / 'fig_phase2_scatter_vitb_U.png', dpi=110)
print('ok')
