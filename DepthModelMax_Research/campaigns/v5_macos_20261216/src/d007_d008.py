"""D007 (is metric scale predictable from cheap observable evidence?) and D008 (distributional scale feasibility).

EXPLORATORY: the cohort is exposed benchmark data; probes use scene-grouped cross-validation and are never deployable results.
Target y = oracle log correction of the unmodified base on one image (ORACLE, uses GT): y = -log(median(pred) / median(gt)).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camp  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = camp.CAMPAIGN / 'experiments' / 'D001_main'
OUT = camp.CAMPAIGN / 'experiments' / 'D007_D008'
FIG = camp.CAMPAIGN / 'figures'
DOMAINS = ['nyu', 'diode_indoor', 'diode_outdoor', 'kitti', 'eth3d']


# ------------------------------------------------------------------------------------------------------------------
def ridge_fit(X, y, alpha):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = (X - mu) / sd
    ym = y.mean()
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return lambda Xn: ((Xn - mu) / sd) @ w + ym


def group_folds(groups, k, seed=0):
    uniq = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    assign = {g: i % k for i, g in enumerate(uniq)}
    f = np.array([assign[g] for g in groups])
    return [(np.flatnonzero(f != i), np.flatnonzero(f == i)) for i in range(k) if (f == i).any()]


def cv_predict(X, y, groups, alphas=(1, 10, 100, 1000, 10000), k=5, pca=None):
    pred = np.full(len(y), np.nan)
    for tr, te in group_folds(groups, k):
        Xtr, Xte = X[tr], X[te]
        if pca:
            mu = Xtr.mean(0)
            _, _, vt = np.linalg.svd(Xtr - mu, full_matrices=False)
            P = vt[:pca].T
            Xtr, Xte = (Xtr - mu) @ P, (Xte - mu) @ P
        best, best_err = alphas[0], np.inf
        for a in alphas:                           # inner scene-grouped selection on the training part only
            inner = []
            for itr, ite in group_folds(groups[tr], 4, seed=1):
                if len(itr) < 5:
                    continue
                m = ridge_fit(Xtr[itr], y[tr][itr], a)
                inner.append(np.mean((m(Xtr[ite]) - y[tr][ite]) ** 2))
            e = np.mean(inner) if inner else np.inf
            if e < best_err:
                best, best_err = a, e
        pred[te] = ridge_fit(Xtr, y[tr], best)(Xte)
    return pred


def realized_absrel(samples, name, delta):
    p, g = samples
    return float(np.mean(np.abs(np.exp(delta) * p - g) / g))


def load_samples(df, model, cam):
    out = []
    for _, r in df.iterrows():
        z = np.load(D / 'samples' / f"{r['domain']}_{int(r['index']):03d}.npz")
        key = f'{model}|{cam}|base' if f'{model}|{cam}|base' in z.files else f'{model}|{cam}|final'
        out.append((z[key].astype(np.float64), z['gt'].astype(np.float64)))
    return out


def kde_mode(y, grid=np.linspace(-0.9, 0.9, 1801)):
    h = 1.06 * (np.std(y) + 1e-3) * len(y) ** (-0.2)
    dens = np.exp(-0.5 * ((grid[:, None] - y[None]) / h) ** 2).sum(1)
    return float(grid[np.argmax(dens)])


def gmm_bic(y, k, iters=200, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    mu = np.sort(rng.choice(y, k, replace=False)) if k > 1 else np.array([y.mean()])
    var = np.full(k, y.var() + 1e-4)
    pi = np.full(k, 1 / k)
    for _ in range(iters):
        ll = -0.5 * (y[:, None] - mu) ** 2 / var - 0.5 * np.log(2 * np.pi * var) + np.log(pi)
        m = ll.max(1, keepdims=True)
        resp = np.exp(ll - m)
        s = resp.sum(1, keepdims=True)
        resp /= s
        nk = resp.sum(0) + 1e-9
        mu = (resp * y[:, None]).sum(0) / nk
        var = np.maximum((resp * (y[:, None] - mu) ** 2).sum(0) / nk, 1e-5)
        pi = nk / n
    loglik = float((m[:, 0] + np.log(s[:, 0])).sum())
    return -2 * loglik + (3 * k - 1) * np.log(n), mu.tolist(), np.sqrt(var).tolist(), pi.tolist()


def main(argc, *argv):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(D / 'per_image.csv')
    res = {}
    # ---------------- build the per-image table for the unmodified ViT-L base -------------------------------------
    cam = 'unknown'
    base = df[(df.model == 'A.vitl') & (df.cam == cam)].reset_index(drop=True)
    base['y'] = -base['log_ratio_median_of_medians']
    base['y_absrel'] = np.log(base['oracle_s_absrel'])
    base['group'] = base['domain'] + '|' + base['scene'].astype(str)
    man = json.loads((camp.CAMPAIGN / 'manifests' / 'cohort_v1.json').read_text())
    hw = {(d, e['index']): e['hw'] for d, s in man['domains'].items() for e in s['entries']}
    base['aspect'] = [hw[(r.domain, r['index'])][1] / hw[(r.domain, r['index'])][0] for _, r in base.iterrows()]
    base['log_base_median_depth'] = np.log(base['metric_scale'] * base['z_median'])
    base['log_scale_head'] = np.log(base['metric_scale'])
    feats = {}
    for d in DOMAINS:
        z = np.load(D / f'features_A.vitl_{d}.npz')
        feats.update({k: (c, n) for k, c, n in zip(z['keys'], z['cls'], z['neck0'])})
    keys = [f"{r.domain}_{int(r['index']):03d}" for _, r in base.iterrows()]
    CLS = np.stack([feats[k][0] for k in keys])
    NECK = np.stack([feats[k][1] for k in keys])
    y, groups, domains = base['y'].values, base['group'].values, base['domain'].values
    base[['domain', 'index', 'scene', 'y', 'y_absrel', 'log_scale_head', 'focal', 'shift', 'log_base_median_depth']].to_csv(OUT / 'oracle_targets_A.vitl_unknown.csv', index=False)

    # ---------------- D007 correlations ---------------------------------------------------------------------------
    scalar_cols = ['log_scale_head', 'focal', 'shift', 'z_median', 'log_base_median_depth', 'model_valid_frac', 'aspect']
    corr = {}
    for scope in ['all'] + DOMAINS:
        sub = base if scope == 'all' else base[base.domain == scope]
        corr[scope] = {c: {'pearson': float(np.corrcoef(sub[c], sub['y'])[0, 1]) if sub[c].std() > 0 else None,
                           'spearman': float(sub[c].rank().corr(sub['y'].rank())) if sub[c].std() > 0 else None} for c in scalar_cols}
    res['d007_feature_correlations_with_oracle_logscale'] = corr
    res['d007_target_summary'] = {s: {'n': int(len(g)), 'mean': float(g.y.mean()), 'std': float(g.y.std()), 'median': float(g.y.median()),
                                      'mad': float((g.y - g.y.median()).abs().median()), 'min': float(g.y.min()), 'max': float(g.y.max())}
                                  for s, g in [('all', base)] + [(d, base[base.domain == d]) for d in DOMAINS]}
    # ---------------- cross-validated probes ------------------------------------------------------------------------
    Xs = base[scalar_cols].values.astype(float)
    Xp = np.concatenate([CLS, NECK], 1)
    onehot = np.stack([(domains == d).astype(float) for d in DOMAINS], 1)
    samples = load_samples(base, 'A.vitl', cam)
    raw_abs = np.array([realized_absrel(s, 'A.vitl', 0.0) for s in samples])
    orc_abs = np.array([realized_absrel(s, 'A.vitl', yy) for s, yy in zip(samples, y)])
    probes = {}

    def report(name, pred, note=''):
        ok = ~np.isnan(pred)
        rm = float(np.sqrt(np.mean((pred[ok] - y[ok]) ** 2)))
        corrected = np.array([realized_absrel(s, 'A.vitl', p) for s, p in zip(samples, pred)])
        probes[name] = {'rmse_logscale': rm, 'r2_vs_global_mean': float(1 - np.mean((pred[ok] - y[ok]) ** 2) / np.mean((y[ok] - y[ok].mean()) ** 2)),
                        'mean_absrel_after': float(corrected[ok].mean()), 'mean_absrel_raw': float(raw_abs[ok].mean()),
                        'per_domain_absrel_after': {d: float(corrected[domains == d].mean()) for d in DOMAINS},
                        'corr_pred_y': float(np.corrcoef(pred[ok], y[ok])[0, 1]) if np.std(pred[ok]) > 0 else None, 'note': note}
        return pred

    report('zero_correction(raw)', np.zeros(len(y)))
    report('global_mean_cv', cv_predict(np.zeros((len(y), 1)), y, groups, alphas=(1,)))
    report('domain_label_mean_cv(oracle-domain)', cv_predict(onehot, y, groups, alphas=(1,)), 'uses the dataset label, not observable at deployment')
    report('scalar_features_ridge_cv', cv_predict(Xs, y, groups))
    report('pooled_cls+neck0_ridge_cv', cv_predict(Xp, y, groups, pca=None))
    p_pca = report('pooled_cls+neck0_pca32_ridge_cv', cv_predict(Xp, y, groups, pca=32))
    report('scalar+pooled_pca32_ridge_cv', cv_predict(np.concatenate([Xs, Xp], 1), y, groups, pca=32))
    report('oracle_median_alignment(per-image, upper bound)', y)
    # leave-one-domain-out transfer
    lodo = np.full(len(y), np.nan)
    for d in DOMAINS:
        tr, te = np.flatnonzero(domains != d), np.flatnonzero(domains == d)
        mu = Xp[tr].mean(0)
        _, _, vt = np.linalg.svd(Xp[tr] - mu, full_matrices=False)
        P = vt[:32].T
        m = ridge_fit((Xp[tr] - mu) @ P, y[tr], 1000)
        lodo[te] = m((Xp[te] - mu) @ P)
    report('pooled_pca32_ridge_leave_one_DOMAIN_out', lodo, 'cross-domain transfer')
    # does the existing head carry usable information? (heads models; the base here is the head model's own base)
    heads = {}
    for model in ('vitl.scale.s1', 'vitl.decoder.w0411', 'V4-A1'):
        for c in ('unknown', 'known'):
            h = df[(df.model == model) & (df.cam == c)].copy()
            if h.empty:
                continue
            o = -(h['log_ratio_median_of_medians'] - h['delta_global'])        # oracle correction of this model's own base
            dg = h['delta_global']
            heads[f'{model}|{c}'] = {
                'n': int(len(h)), 'corr(delta_g, oracle)': float(np.corrcoef(dg, o)[0, 1]) if dg.std() > 0 else None,
                'sign_agreement': float((np.sign(dg) == np.sign(o)).mean()), 'mean_delta_g': float(dg.mean()), 'std_delta_g': float(dg.std()),
                'std_oracle': float(o.std()), 'mean_oracle': float(o.mean()),
                'fraction_images_improved_by_delta_g(|o-dg|<|o|)': float((np.abs(o - dg) < np.abs(o)).mean()),
                'mean_abs_err_before(|o|)': float(np.abs(o).mean()), 'mean_abs_err_after(|o-dg|)': float(np.abs(o - dg).mean()),
                'per_domain_corr': {d: (float(np.corrcoef(dg[h.domain == d], o[h.domain == d])[0, 1]) if dg[h.domain == d].std() > 0 else None) for d in DOMAINS},
                'per_domain_mean_delta_g': {d: float(dg[h.domain == d].mean()) for d in DOMAINS},
                'per_domain_mean_oracle': {d: float(o[h.domain == d].mean()) for d in DOMAINS}}
    res['d007_existing_head_vs_oracle'] = heads
    res['d007_probes'] = probes
    # figure: global correction vs oracle correction
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    figdata = []
    for a, model in zip(ax, ('vitl.scale.s1', 'vitl.decoder.w0411', 'V4-A1')):
        h = df[(df.model == model) & (df.cam == 'unknown')]
        o = -(h['log_ratio_median_of_medians'] - h['delta_global'])
        for d in DOMAINS:
            s = h.domain == d
            a.scatter(o[s], h['delta_global'][s], s=12, label=d)
        lim = max(0.5, float(np.abs(o).max()))
        a.plot([-lim, lim], [-lim, lim], 'k--', lw=.6)
        a.axhline(0, c='gray', lw=.4), a.axvline(0, c='gray', lw=.4)
        a.set_xlabel('oracle log correction of the model\'s own base'), a.set_ylabel('learned delta_g'), a.set_title(model)
        figdata += [{'model': model, 'domain': dm, 'index': int(i_), 'oracle': float(oo), 'delta_g': float(dd)}
                    for dm, i_, oo, dd in zip(h.domain, h['index'], o, h['delta_global'])]
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / 'd002_global_vs_oracle_correction.png', dpi=110)
    pd.DataFrame(figdata).to_csv(FIG / 'd002_global_vs_oracle_correction.csv', index=False)
    plt.close(fig)

    # ---------------- D008 ------------------------------------------------------------------------------------------
    dist = {}
    for scope in ['all'] + DOMAINS:
        yy = y if scope == 'all' else y[domains == scope]
        q = np.percentile(yy, [5, 25, 50, 75, 95])
        skew = float(((yy - yy.mean()) ** 3).mean() / (yy.std() ** 3 + 1e-12))
        kurt = float(((yy - yy.mean()) ** 4).mean() / (yy.var() ** 2 + 1e-12) - 3)
        entry = {'n': int(len(yy)), 'mean': float(yy.mean()), 'std': float(yy.std()), 'p5_p25_p50_p75_p95': q.tolist(), 'iqr': float(q[3] - q[1]),
                 'skew': skew, 'excess_kurtosis': kurt, 'frac_abs_gt_0.25(follow-up bound)': float((np.abs(yy) > 0.25).mean()),
                 'frac_abs_gt_0.7(A1/V5-default bound)': float((np.abs(yy) > 0.7).mean()), 'frac_abs_gt_0.10': float((np.abs(yy) > 0.10).mean())}
        if len(yy) >= 12:
            b = {k: gmm_bic(yy, k) for k in (1, 2, 3)}
            entry['gmm_bic'] = {k: v[0] for k, v in b.items()}
            entry['gmm_best_k'] = int(min(b, key=lambda k: b[k][0]))
            entry['gmm2_means_stds_weights'] = [b[2][1], b[2][2], b[2][3]]
        dist[scope] = entry
    res['d008_oracle_distribution'] = dist
    # bins
    bins = {}
    for K, span in ((32, 0.5), (32, 0.7), (64, 0.7)):
        edges = np.linspace(-span, span, K + 1)
        idx = np.digitize(y, edges) - 1
        out = float(((y < -span) | (y > span)).mean())
        counts = np.bincount(np.clip(idx, 0, K - 1), minlength=K)
        pr = counts / counts.sum()
        bins[f'K{K}_span{span}'] = {'bin_width': float(2 * span / K), 'out_of_support_fraction': out,
                                    'occupied_bins': int((counts > 0).sum()), 'entropy_nats': float(-(pr[pr > 0] * np.log(pr[pr > 0])).sum()),
                                    'max_discretisation_error_log': float(span / K)}
    res['d008_bin_support'] = bins
    # estimator comparison, leave-one-scene-out predictive distribution (prior-only, within domain and pooled)
    est_names = ['zero', 'mean_scale(log E exp y)', 'exp_mean_log(E y)', 'median', 'mode(kde)', 'absrel_optimal(min mean AbsRel)']
    grid = np.linspace(-0.8, 0.8, 321)
    scen = {}
    for scope in ['domain_known', 'pooled_domain_unknown']:
        recs = {n: np.full(len(y), np.nan) for n in est_names}
        for tr, te in group_folds(groups, 20, seed=2):
            if scope == 'domain_known':
                for d in DOMAINS:
                    trd = tr[domains[tr] == d]
                    ted = te[domains[te] == d]
                    if len(ted) == 0 or len(trd) < 5:
                        continue
                    ys = y[trd]
                    curve = np.array([np.mean([realized_absrel(samples[j], 'A.vitl', g) for j in trd]) for g in grid[::4]])
                    deltas = {'zero': 0.0, 'mean_scale(log E exp y)': float(np.log(np.mean(np.exp(ys)))), 'exp_mean_log(E y)': float(ys.mean()),
                              'median': float(np.median(ys)), 'mode(kde)': kde_mode(ys), 'absrel_optimal(min mean AbsRel)': float(grid[::4][np.argmin(curve)])}
                    for n, dl in deltas.items():
                        recs[n][ted] = [realized_absrel(samples[j], 'A.vitl', dl) for j in ted]
            else:
                ys = y[tr]
                curve = np.array([np.mean([realized_absrel(samples[j], 'A.vitl', g) for j in tr[::2]]) for g in grid[::4]])
                deltas = {'zero': 0.0, 'mean_scale(log E exp y)': float(np.log(np.mean(np.exp(ys)))), 'exp_mean_log(E y)': float(ys.mean()),
                          'median': float(np.median(ys)), 'mode(kde)': kde_mode(ys), 'absrel_optimal(min mean AbsRel)': float(grid[::4][np.argmin(curve)])}
                for n, dl in deltas.items():
                    recs[n][te] = [realized_absrel(samples[j], 'A.vitl', dl) for j in te]
        scen[scope] = {n: {'mean_absrel': float(np.nanmean(v)), 'per_domain': {d: float(np.nanmean(v[domains == d])) for d in DOMAINS}} for n, v in recs.items()}
        scen[scope]['per_image_oracle_median_scale_absrel'] = float(orc_abs.mean())
        scen[scope]['raw_absrel_no_correction'] = float(raw_abs.mean())
    res['d008_prior_only_estimator_comparison_leave_scene_out'] = scen
    # abstention using the CV pooled-PCA32 probe: correct only when the predicted |correction| exceeds tau * residual std
    resid_std = float(np.nanstd(p_pca - y))
    ab = []
    for tau in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        use = np.abs(p_pca) > tau * resid_std
        after = np.where(use, [realized_absrel(s, 'A.vitl', p) for s, p in zip(samples, p_pca)], raw_abs)
        ab.append({'tau': tau, 'fraction_corrected': float(use.mean()), 'mean_absrel': float(after.mean()), 'mean_absrel_raw': float(raw_abs.mean())})
    res['d008_abstention_probe_pca32'] = {'residual_std': resid_std, 'curve': ab}
    # synthetic distributions: estimator readouts and expected AbsRel
    rng = np.random.default_rng(0)
    syn = {}
    for name, ys in {'gaussian_s0.15': rng.normal(0, 0.15, 50000),
                     'bimodal_60/40(-0.15,+0.25)': np.concatenate([rng.normal(-0.15, 0.03, 30000), rng.normal(0.25, 0.03, 20000)]),
                     'skewed_exp(0.15)': rng.exponential(0.15, 50000) - 0.15}.items():
        g = np.linspace(-0.8, 0.8, 641)
        exp_abs = np.array([np.mean(np.abs(np.exp(d - ys) - 1)) for d in g])       # E_y |exp(delta - y) - 1| (scale-only AbsRel)
        reads = {'mean_scale': float(np.log(np.mean(np.exp(ys)))), 'exp_mean_log': float(ys.mean()), 'median': float(np.median(ys)),
                 'mode': kde_mode(ys[:5000]), 'absrel_optimal': float(g[np.argmin(exp_abs)])}
        syn[name] = {k: {'delta': v, 'expected_absrel': float(np.mean(np.abs(np.exp(v - ys) - 1)))} for k, v in reads.items()}
    res['d008_synthetic_readouts'] = syn
    camp.save_json(OUT / 'd007_d008_results.json', res)
    # figures
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for d in DOMAINS:
        ax[0].hist(y[domains == d], bins=np.linspace(-0.6, 0.6, 25), alpha=.5, label=d)
    ax[0].axvline(0.25, c='k', ls=':'), ax[0].axvline(-0.25, c='k', ls=':')
    ax[0].set_xlabel('oracle log correction y (A.vitl, unknown camera)'), ax[0].legend(fontsize=7)
    ax[1].bar(range(len(probes)), [v['mean_absrel_after'] for v in probes.values()])
    ax[1].set_xticks(range(len(probes))), ax[1].set_xticklabels(list(probes), rotation=70, ha='right', fontsize=6)
    ax[1].set_ylabel('mean AbsRel after correction (8192-px samples)')
    fig.tight_layout()
    fig.savefig(FIG / 'd007_d008_oracle_distribution_and_probes.png', dpi=110)
    pd.DataFrame({'domain': domains, 'y': y}).to_csv(FIG / 'd007_d008_oracle_distribution_and_probes.csv', index=False)
    pd.DataFrame([{'probe': k, **{kk: vv for kk, vv in v.items() if not isinstance(vv, dict)}} for k, v in probes.items()]).to_csv(FIG / 'd007_probe_table.csv', index=False)
    # feature correlation heatmap data
    cm = pd.DataFrame({k: {c: corr[k][c]['pearson'] for c in scalar_cols} for k in corr})
    cm.to_csv(FIG / 'd007_feature_correlations.csv')
    fig, a = plt.subplots(figsize=(6, 4))
    im = a.imshow(cm.values.astype(float), vmin=-1, vmax=1, cmap='coolwarm')
    a.set_xticks(range(len(cm.columns))), a.set_xticklabels(cm.columns, rotation=45, fontsize=7), a.set_yticks(range(len(cm.index))), a.set_yticklabels(cm.index, fontsize=7)
    fig.colorbar(im), fig.tight_layout(), fig.savefig(FIG / 'd007_feature_correlations.png', dpi=110)
    plt.close('all')
    print(json.dumps({k: res[k] for k in ('d007_probes',)}, indent=0)[:3500])
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
