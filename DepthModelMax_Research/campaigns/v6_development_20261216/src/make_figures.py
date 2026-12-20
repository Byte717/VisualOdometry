"""Scientific figures for V6_DEVELOPMENT_REPORT.md; the data behind each figure is written next to it (figures/*.csv)."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))


def main(argc, *argv):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from depthModelMax.v6 import campaign as C
    E, F = C.CAMPAIGN / 'experiments', C.CAMPAIGN / 'figures'
    F.mkdir(exist_ok=True)
    found = ['A.vitb', 'A.vitl', 'foundationgeo']
    # 1 ladder
    L = pd.read_csv(E / 'V607_newcohort_ladder' / 'composite.csv')
    L = L[(L.camera == 'unknown')]
    cols = ['composite_raw', 'composite_median_aligned', 'composite_scale', 'composite_scale_shift', 'composite_inv_affine', 'composite_sp_global', 'composite_sp_spatial']
    labs = ['raw', 'median-\naligned', 'best\nscalar', 'scale+\nshift', 'inverse\naffine', 'scalar fit\n(support) ->\neval blocks', '4x4 spatial\n(support) ->\neval blocks']
    fig, ax = plt.subplots(figsize=(11, 4))
    w = 0.2
    for i, (_, r) in enumerate(L.iterrows()):
        ax.bar(np.arange(len(cols)) + i * w, [r[c] for c in cols], w, label=r.foundation)
    ax.set_xticks(np.arange(len(cols)) + 1.5 * w); ax.set_xticklabels(labs, fontsize=8); ax.set_ylabel('composite AbsRel (5-domain geo-mean)')
    ax.set_title('Oracle ladder, unknown camera, NEW dev cohort (diagnostic upper bounds, not deployable)'); ax.legend(); plt.tight_layout()
    plt.savefig(F / 'fig1_oracle_ladder_dev.png', dpi=140); plt.close()
    L.to_csv(F / 'fig1_oracle_ladder_dev.csv', index=False)
    # 2 per-domain gains
    rows = []
    for f in found:
        d = E / f'V604noaug_scale_{f}_U' / 'scale_results.csv'          # final recipe: no crop augmentation for the scale head
        if not d.exists():
            d = E / f'V604_scale_{f}_U' / 'scale_results.csv'
        r = pd.read_csv(d)
        r = r[r.model == 'S_mlp_GP_seedmean'].iloc[0]
        for c in r.index:
            if c.startswith('rel_') and c != 'rel_change_vs_baseline':
                rows.append({'foundation': f, 'domain': c[4:], 'rel_change': r[c]})
        rows.append({'foundation': f, 'domain': 'composite', 'rel_change': r['rel_change_vs_baseline']})
    D = pd.DataFrame(rows)
    D.to_csv(F / 'fig2_domain_gains.csv', index=False)
    fig, ax = plt.subplots(figsize=(9, 4))
    doms = list(D.domain.unique())
    for i, f in enumerate(found):
        ax.bar(np.arange(len(doms)) + i * 0.27, [D[(D.foundation == f) & (D.domain == d)].rel_change.values[0] * 100 for d in doms], 0.27, label=f)
    ax.axhline(-10, ls='--', c='gray', lw=0.8); ax.axhline(0, c='k', lw=0.8)
    ax.set_xticks(np.arange(len(doms)) + 0.27); ax.set_xticklabels(doms, fontsize=8); ax.set_ylabel('relative AbsRel change vs own foundation (%)')
    ax.set_title('V6 scale head (MLP, geometry + pooled tokens, 3 seeds), unknown camera, dev originals'); ax.legend(); plt.tight_layout()
    plt.savefig(F / 'fig2_domain_gains.png', dpi=140); plt.close()
    # 3 scatter
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    for ax, f in zip(axs, found):
        d = E / f'V604noaug_scale_{f}_U'
        d = (d if d.exists() else E / f'V604_scale_{f}_U') / 'predictions.npz'
        z = np.load(d, allow_pickle=True)
        co_dom = None
        from depthModelMax.v6 import cachedata as cd
        co = cd.Cohort(f, views=('orig', 'crop'), buckets=('train', 'dev'))
        assert (co.view_id == z['view_id']).all()
        m = (co.bucket == 'dev') & (co.view == 'orig') & np.isfinite(z['ystar'])
        for dm in np.unique(co.domain[m]):
            k = m & (co.domain == dm)
            ax.scatter(z['ystar'][k], z['S_mlp_GP_seedmean'][k], s=6, label=dm)
        ax.plot([-0.5, 0.8], [-0.5, 0.8], 'k--', lw=0.7); ax.set_xlabel('oracle log scale y*'); ax.set_ylabel('predicted'); ax.set_title(f)
    axs[0].legend(fontsize=6); plt.tight_layout(); plt.savefig(F / 'fig3_pred_vs_oracle.png', dpi=140); plt.close()
    # 4 scaling
    S = pd.read_csv(E / 'V610_scaling_A.vitb_U' / 'scaling_results.csv')
    S.to_csv(F / 'fig4_scaling.csv', index=False)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    a = S[S.axis == 'n_scenes'].groupby('n_train_groups').rel_vs_baseline.agg(['mean', 'std', 'count']).reset_index()
    axs[0].errorbar(a.n_train_groups, a['mean'] * 100, a['std'].fillna(0) * 100, marker='o'); axs[0].set_xlabel('# training scene groups'); axs[0].set_ylabel('rel. AbsRel change (%)'); axs[0].set_title('Scenes (A.vitb)')
    a = S[S.axis == 'train_domains'].groupby('level').rel_vs_baseline.mean() * 100
    axs[1].bar(range(len(a)), a.values); axs[1].set_xticks(range(len(a))); axs[1].set_xticklabels([str(l.count('+') + 1) + ' dom.' for l in a.index]); axs[1].set_title('# training domains (camera families)')
    a = S[S.axis == 'head_width'].groupby('params').rel_vs_baseline.mean() * 100
    axs[2].semilogx(a.index, a.values, marker='o'); axs[2].set_xlabel('trainable parameters'); axs[2].set_title('Head capacity')
    plt.tight_layout(); plt.savefig(F / 'fig4_scaling.png', dpi=140); plt.close()
    # 5 camera
    Cm = []
    for f in found:
        p = next(E.glob(f'V603*_camera_{f}')) / 'camera_results.csv'
        c = pd.read_csv(p); c['foundation'] = f; Cm.append(c)
    Cm = pd.concat(Cm)
    Cm.to_csv(F / 'fig5_camera.csv', index=False)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, f in zip(axs, found):
        c = Cm[(Cm.foundation == f) & Cm.eval_set.isin(['dev_all_orig', 'dev_synthetic_zoom_crops'])]
        piv = c.pivot(index='estimator', columns='eval_set', values='rmse_logf')
        piv.plot.barh(ax=ax); ax.set_title(f'{f}: RMSE of log focal'); ax.tick_params(labelsize=6)
    plt.tight_layout(); plt.savefig(F / 'fig5_camera.png', dpi=140); plt.close()
    # 6 risk
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    out = []
    for f in found:
        d = next(E.glob(f'V605b_dist_{f}_U'))
        rc = pd.read_csv(d / 'risk_coverage.csv'); rc['foundation'] = f; out.append(rc)
        axs[0].plot(rc.coverage, rc.composite_absrel / rc.composite_absrel.iloc[-1], marker='o', label=f)
        r = pd.read_csv(d / 'dist_results.csv')
        al = r[r.model.str.startswith('alpha=') & r.model.str.contains('det_mlp_GP')]
        axs[1].plot([float(m.split('=')[1].split('/')[0]) for m in al.model], al.rel_vs_baseline * 100, marker='o', label=f)
    axs[0].set_xlabel('fraction of images corrected (lowest predictive spread first)'); axs[0].set_ylabel('AbsRel / AbsRel(full coverage)'); axs[0].set_title('Risk-coverage'); axs[0].legend()
    axs[1].set_xlabel('alpha'); axs[1].set_ylabel('rel. change vs baseline (%)'); axs[1].set_title('Shrinkage D = D0 exp(alpha * y_hat)')
    pd.concat(out).to_csv(F / 'fig6_risk_coverage.csv', index=False)
    plt.tight_layout(); plt.savefig(F / 'fig6_risk.png', dpi=140); plt.close()
    print('figures written', sorted(p.name for p in F.glob('*.png')))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
