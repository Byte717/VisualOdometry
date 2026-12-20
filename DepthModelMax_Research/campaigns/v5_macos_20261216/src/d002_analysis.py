"""D001/D002/D005 analysis from D001_main records: baselines, raw-vs-aligned, oracle scalars, component interventions, error vs depth,
focal attribution, paired scene-cluster bootstrap, figures (+ their data)."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camp  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = camp.CAMPAIGN / 'experiments' / 'D001_main'
FIG = camp.CAMPAIGN / 'figures'
DOMAINS = ['nyu', 'diode_indoor', 'diode_outdoor', 'kitti', 'eth3d']
MODELS = ['A.vitl', 'vitl.scale.s1', 'vitl.decoder.w0411', 'A.vitb', 'V4-A1']
PAIRS = [('vitl.scale.s1', 'A.vitl'), ('vitl.decoder.w0411', 'A.vitl'), ('V4-A1', 'A.vitb')]


def geo(v):
    v = np.asarray(v, float)
    return float(np.exp(np.mean(np.log(v))))


def paired_boot(df, a, b, metric, cam, n=2000, seed=0):
    """Domain-balanced cluster bootstrap (scenes resampled within domain) of the geometric-mean ratio mean_a/mean_b over domains."""
    rng = np.random.default_rng(seed)
    A = df[(df.model == a) & (df.cam == cam)].set_index(['domain', 'index'])[metric]
    B = df[(df.model == b) & (df.cam == cam)].set_index(['domain', 'index'])[metric]
    meta = df[(df.model == a) & (df.cam == cam)].set_index(['domain', 'index'])['scene']
    idx = A.index.intersection(B.index)
    A, B, meta = A[idx], B[idx], meta[idx]
    dom_idx = {d: np.array([k for k, i in enumerate(idx) if i[0] == d]) for d in DOMAINS}
    scenes = {d: pd.Series(meta.values[dom_idx[d]]) for d in DOMAINS}
    groups = {d: [dom_idx[d][np.flatnonzero(scenes[d].values == s)] for s in scenes[d].unique()] for d in DOMAINS}

    def stat(members):
        r = []
        for d in DOMAINS:
            ids = np.concatenate([groups[d][j] for j in members[d]])
            r.append(A.values[ids].mean() / B.values[ids].mean())
        return float(np.exp(np.mean(np.log(r)))) - 1
    point = stat({d: range(len(groups[d])) for d in DOMAINS})
    boots = [stat({d: rng.integers(0, len(groups[d]), len(groups[d])) for d in DOMAINS}) for _ in range(n)]
    return {'point': point, 'ci95': [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


def main(argc, *argv):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df = pd.read_csv(D / 'per_image.csv')
    sw = pd.read_csv(D / 'swaps_per_image.csv')
    summ = pd.read_csv(D / 'summary_model_domain_camera.csv')
    man = json.loads((camp.CAMPAIGN / 'manifests' / 'cohort_v1.json').read_text())
    res = {}
    out = camp.CAMPAIGN / 'experiments' / 'D002_decomposition'
    out.mkdir(exist_ok=True, parents=True)

    # --- composites (geometric mean over the five domains of per-domain mean metrics)
    comp = []
    for cam in ('unknown', 'known'):
        for m in MODELS:
            s = summ[(summ.model == m) & (summ.cam == cam)]
            if len(s) == 5:
                comp.append({'model': m, 'cam': cam, 'raw_geo': geo(s.abs_rel), 'aligned_geo': geo(s.aligned_abs_rel), 'oracle_absrel_geo': geo(s.oracle_absrel),
                             'mean_abs_scale_bias': float(s.scale_bias.abs().mean()), 'forward_s_mean': float(s.forward_s.mean())})
    comp = pd.DataFrame(comp)
    comp.to_csv(out / 'composite_five_domain.csv', index=False)
    res['composite'] = comp.to_dict('records')

    # --- paired comparisons
    pc = {}
    for a, b in PAIRS:
        for cam in ('unknown', 'known'):
            pc[f'{a} vs {b} | {cam}'] = {'raw_abs_rel': paired_boot(df, a, b, 'abs_rel', cam), 'aligned_abs_rel': paired_boot(df, a, b, 'aligned_abs_rel', cam)}
    res['paired_relative_change_geo_over_domains'] = pc

    # --- error decomposition: how much of raw AbsRel is metric scale
    dec = []
    for (m, cam, d), g in df.groupby(['model', 'cam', 'domain']):
        raw = g.abs_rel.mean()
        dec.append({'model': m, 'cam': cam, 'domain': d, 'raw': raw, 'median_aligned': g.aligned_abs_rel.mean(), 'best_scalar_absrel': g.absrel_at_oracle_absrel.mean(),
                    'best_scalar_log_l2': g.absrel_at_oracle_log_l2.mean(), 'best_scalar_rmse': g.absrel_at_oracle_rmse.mean(),
                    'scale_share_of_raw_error(1-oracle/raw)': 1 - g.absrel_at_oracle_absrel.mean() / raw,
                    'scale_share_median_aligned(1-aligned/raw)': 1 - g.aligned_abs_rel.mean() / raw,
                    'median_log_scale_err': g.log_ratio_median_of_medians.mean(), 'abs_median_log_scale_err': g.log_ratio_median_of_medians.abs().mean(),
                    'scale_err_std_across_images': g.log_ratio_median_of_medians.std(),
                    'oracle_scalar_absrel_vs_median_tilt': (np.log(g.oracle_s_absrel) - np.log(g.oracle_s_log_l1)).mean()})
    dec = pd.DataFrame(dec)
    dec.to_csv(out / 'error_decomposition.csv', index=False)
    print(dec[(dec.cam == 'unknown') & dec.model.isin(['A.vitl', 'A.vitb'])].round(4).to_string())

    # --- effect of the learned global correction (paired, per image), per domain, and analytic share
    gl = []
    for m in ('vitl.scale.s1', 'vitl.decoder.w0411', 'V4-A1'):
        for cam in ('unknown', 'known'):
            h = df[(df.model == m) & (df.cam == cam)]
            for d, g in h.groupby('domain'):
                o_base = -(g.log_ratio_median_of_medians - g.delta_global)
                gl.append({'model': m, 'cam': cam, 'domain': d, 'mean_delta_g': g.delta_global.mean(), 'mean_oracle_base_correction': o_base.mean(),
                           'corr_dg_oracle': float(np.corrcoef(g.delta_global, o_base)[0, 1]) if g.delta_global.std() > 0 else np.nan,
                           'abs_rel_with_head': g.abs_rel.mean(), 'abs_rel_head_removed': g.base_abs_rel.mean(),
                           'head_effect_on_abs_rel': (g.abs_rel - g.base_abs_rel).mean(), 'images_where_head_helps': float((g.abs_rel < g.base_abs_rel).mean())})
    gl = pd.DataFrame(gl)
    gl.to_csv(out / 'global_head_effect.csv', index=False)
    print(gl[gl.cam == 'unknown'].round(4).to_string())

    # --- component swaps (decoder / scale / A1 versus their reference)
    swm = sw.groupby(['model', 'cam', 'variant', 'domain'])['abs_rel'].mean().unstack('domain')
    swm = swm[DOMAINS]
    swm['geo'] = np.exp(np.log(swm).mean(1))
    swm.to_csv(out / 'component_swaps.csv')
    ref = summ.pivot_table(index=['model', 'cam'], columns='domain', values='abs_rel')[DOMAINS]
    ref['geo'] = np.exp(np.log(ref).mean(1))
    ref.to_csv(out / 'reference_final_models.csv')
    print(swm[swm.index.get_level_values('cam') == 'unknown'].round(4).to_string())

    # --- focal attribution: solver focal (unknown) versus the dataset's true focal (MoGe convention)
    foc = []
    for domain, spec in man['domains'].items():
        for e in spec['entries']:
            if e['K_pixels'] is None:
                continue
            h, w = e['hw']
            fx = e['K_pixels'][0]
            aspect = w / h
            ft = aspect / (1 + aspect ** 2) ** 0.5 / math.tan(math.atan(w / (2 * fx)))
            foc.append({'domain': domain, 'index': e['index'], 'focal_true': ft})
    foc = pd.DataFrame(foc)
    a = df[(df.model == 'A.vitl') & (df.cam == 'unknown')][['domain', 'index', 'focal', 'shift', 'log_ratio_median_of_medians', 'abs_rel', 'aligned_abs_rel']].rename(
        columns={'focal': 'focal_est', 'shift': 'shift_unk', 'log_ratio_median_of_medians': 'lr_unk', 'abs_rel': 'abs_rel_unk', 'aligned_abs_rel': 'al_unk'})
    b = df[(df.model == 'A.vitl') & (df.cam == 'known')][['domain', 'index', 'shift', 'log_ratio_median_of_medians', 'abs_rel', 'aligned_abs_rel']].rename(
        columns={'shift': 'shift_known', 'log_ratio_median_of_medians': 'lr_known', 'abs_rel': 'abs_rel_known', 'aligned_abs_rel': 'al_known'})
    f = foc.merge(a, on=['domain', 'index']).merge(b, on=['domain', 'index'])
    f['focal_log_err'] = np.log(f.focal_est / f.focal_true)
    f['scale_diff_known_minus_unk'] = f.lr_known - f.lr_unk
    f.to_csv(out / 'focal_attribution_A.vitl.csv', index=False)
    fa = {}
    for d, g in f.groupby('domain'):
        fa[d] = {'n': int(len(g)), 'focal_log_err_mean': float(g.focal_log_err.mean()), 'focal_log_err_std': float(g.focal_log_err.std()),
                 'focal_log_err_abs_mean': float(g.focal_log_err.abs().mean()),
                 'corr(focal_log_err, lr_unk)': float(np.corrcoef(g.focal_log_err, g.lr_unk)[0, 1]),
                 'corr(focal_log_err, known-minus-unknown scale)': float(np.corrcoef(g.focal_log_err, g.scale_diff_known_minus_unk)[0, 1]),
                 'abs_rel_unk': float(g.abs_rel_unk.mean()), 'abs_rel_known': float(g.abs_rel_known.mean()), 'aligned_unk': float(g.al_unk.mean()), 'aligned_known': float(g.al_known.mean()),
                 'abs_scale_err_unk': float(g.lr_unk.abs().mean()), 'abs_scale_err_known': float(g.lr_known.abs().mean()),
                 'slope(known-minus-unk scale ~ focal_log_err)': float(np.polyfit(g.focal_log_err, g.scale_diff_known_minus_unk, 1)[0])}
    res['focal_attribution_A.vitl'] = fa

    # --- invalid prediction counts
    inv = df.groupby(['model', 'cam']).agg(images=('abs_rel', 'size'), images_with_invalid_gt_px=('n_invalid_gt', lambda x: int((x > 0).sum())),
                                           images_with_z_le_0=('z_nonpositive_px', lambda x: int((x > 0).sum())), max_z_nonpositive_px=('z_nonpositive_px', 'max'),
                                           min_focal=('focal', 'min'), max_focal=('focal', 'max'), min_shift=('shift', 'min'), max_shift=('shift', 'max')).reset_index()
    inv.to_csv(out / 'invalid_counts.csv', index=False)
    res['invalid_counts'] = inv.to_dict('records')

    # --- error vs depth from records (bins) + figure
    rows = []
    for line in (D / 'records.jsonl').read_text().splitlines():
        r = json.loads(line)
        if r.get('excluded'):
            continue
        for m, mm in r['models'].items():
            for cam in ('unknown', 'known'):
                if cam in mm and mm[cam].get('depth_bins_n_absrelsum_logsum'):
                    for b, (n, s, l) in mm[cam]['depth_bins_n_absrelsum_logsum'].items():
                        rows.append({'model': m, 'cam': cam, 'domain': r['domain'], 'bin': b, 'n': n, 'absrel_sum': s, 'log_sum': l})
    bins = pd.DataFrame(rows).groupby(['model', 'cam', 'domain', 'bin']).sum().reset_index()
    bins['abs_rel'] = bins.absrel_sum / bins.n
    bins['mean_log_ratio'] = bins.log_sum / bins.n
    bins.to_csv(out / 'error_vs_depth.csv', index=False)
    order = ['0-2', '2-5', '5-10', '10-20', '20-40', '40-80', '80-1000000000.0']
    fig, axes = plt.subplots(2, 5, figsize=(18, 6.5))
    for j, d in enumerate(DOMAINS):
        for m in ('A.vitl', 'vitl.decoder.w0411', 'A.vitb', 'V4-A1'):
            g = bins[(bins.model == m) & (bins.cam == 'unknown') & (bins.domain == d)].set_index('bin').reindex(order)
            g = g[g.n > 200]
            axes[0, j].plot(range(len(g)), g.abs_rel.values, marker='o', ms=3, label=m)
            axes[1, j].plot(range(len(g)), g.mean_log_ratio.values, marker='o', ms=3, label=m)
            axes[0, j].set_xticks(range(len(g))), axes[0, j].set_xticklabels(g.index, fontsize=6, rotation=30)
            axes[1, j].set_xticks(range(len(g))), axes[1, j].set_xticklabels(g.index, fontsize=6, rotation=30)
        axes[0, j].set_title(d), axes[1, j].axhline(0, c='k', lw=.5)
    axes[0, 0].set_ylabel('AbsRel by GT depth bin (m)'), axes[1, 0].set_ylabel('mean log(pred/gt)')
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout(), fig.savefig(FIG / 'd002_error_vs_depth.png', dpi=110), plt.close(fig)

    # --- figure: raw vs aligned vs oracle per model/domain; scale distributions
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    s = summ[summ.cam == 'unknown']
    for m, mk in zip(MODELS, 'osd^v'):
        g = s[s.model == m]
        ax[0].scatter(g.aligned_abs_rel, g.abs_rel, marker=mk, label=m)
    lim = [0, 0.32]
    ax[0].plot(lim, lim, 'k--', lw=.5), ax[0].set_xlabel('median-aligned AbsRel'), ax[0].set_ylabel('raw AbsRel'), ax[0].legend(fontsize=7)
    ax[0].set_title('model x domain means (unknown camera)')
    data = []
    for j, m in enumerate(('A.vitl', 'vitl.decoder.w0411', 'V4-A1')):
        for k, d in enumerate(DOMAINS):
            v = df[(df.model == m) & (df.cam == 'unknown') & (df.domain == d)].log_ratio_median_of_medians.values
            ax[1].boxplot(v, positions=[k * 4 + j], widths=0.8, showfliers=False)
            data += [{'model': m, 'domain': d, 'index': i, 'log_scale_ratio': x} for i, x in enumerate(v)]
    ax[1].set_xticks([k * 4 + 1 for k in range(5)]), ax[1].set_xticklabels(DOMAINS, fontsize=8), ax[1].axhline(0, c='k', lw=.5)
    ax[1].set_title('log(median pred / median gt): A.vitl | decoder | V4-A1'), ax[1].set_ylabel('log scale ratio')
    pd.DataFrame(data).to_csv(FIG / 'd002_scale_distributions.csv', index=False)
    for k, d in enumerate(DOMAINS):
        g = dec[(dec.cam == 'unknown') & (dec.domain == d)].set_index('model').reindex(MODELS)
        ax[2].bar(np.arange(5) + k * 6, g.raw, width=0.28, color='tab:red', label='raw' if k == 0 else None)
        ax[2].bar(np.arange(5) + k * 6 + .3, g.best_scalar_absrel, width=0.28, color='tab:blue', label='best scalar (oracle)' if k == 0 else None)
        ax[2].bar(np.arange(5) + k * 6 + .6, g.median_aligned, width=0.28, color='tab:green', label='median-aligned' if k == 0 else None)
    ax[2].set_xticks([k * 6 + 2 for k in range(5)]), ax[2].set_xticklabels(DOMAINS, fontsize=8), ax[2].legend(fontsize=7), ax[2].set_title('AbsRel; 5 models per domain in order ' + ','.join(m[:6] for m in MODELS), fontsize=7)
    fig.tight_layout(), fig.savefig(FIG / 'd002_raw_vs_aligned.png', dpi=110), plt.close(fig)
    dec[dec.cam == 'unknown'].to_csv(FIG / 'd002_raw_vs_aligned.csv', index=False)

    # --- D005: raw vs aligned boundary metrics
    bd = df.groupby(['model', 'cam', 'domain']).agg(edge_abs_rel=('edge_abs_rel', 'mean'), edge_abs_rel_aligned=('edge_abs_rel_aligned', 'mean'), edge_f1=('edge_f1', 'mean'),
                                                  n_with_edges=('edge_f1', lambda x: int(x.notna().sum())), normal_err_deg=('normal_err_deg', 'mean')).reset_index()
    bd.to_csv(out / 'boundary_raw_vs_aligned.csv', index=False)
    print(bd[bd.cam == 'unknown'].round(4).to_string())
    camp.save_json(out / 'd002_results.json', res)
    print(comp.round(4).to_string())
    print(json.dumps(pc, indent=0)[:2500])
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
