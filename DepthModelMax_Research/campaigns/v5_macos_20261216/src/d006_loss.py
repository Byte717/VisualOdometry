"""D006: mathematics of the scale objective. Pure numpy; synthetic distributions + per-image data recovered by D001.

Notation. For one image, pixel i has prediction p_i, ground truth g_i, log-ratio r_i = log(p_i / g_i). A log-scale correction
delta multiplies every prediction by exp(delta), so the relative error is e_i(delta) = exp(r_i + delta) - 1 and the log error is
l_i(delta) = r_i + delta. Losses (means over pixels):
  AbsRel      L(d) = mean |e|                   dL/dd = mean sign(e) exp(r+d)
  SmoothL1    L(d) = mean rho_beta(e), beta=.05 dL/dd = mean clip(e/beta,-1,1) exp(r+d)   (the follow-up objective)
  SqRel-ish   L(d) = mean e^2                   dL/dd = 2 mean e exp(r+d)
  LogL1       L(d) = mean |l|                   dL/dd = mean sign(l)
  LogHuber    L(d) = mean huber_beta(l)         dL/dd = mean clip(l/beta,-1,1)
  LogL2       L(d) = mean l^2                   dL/dd = 2 mean l
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camp  # noqa: E402

BETA = 0.05


def rho(e, beta=BETA):
    a = np.abs(e)
    return np.where(a < beta, 0.5 * e * e / beta, a - 0.5 * beta)


def losses(r, d, only=None):
    """dict name -> (value, gradient wrt d) at correction d, for a vector r of log ratios."""
    z = r + d
    w = np.exp(z)
    e = w - 1
    huber = lambda: np.where(np.abs(z) < BETA, 0.5 * z * z / BETA, np.abs(z) - 0.5 * BETA)
    table = {
        'absrel': lambda: (np.mean(np.abs(e)), np.mean(np.sign(e) * w)),
        'smoothl1_rel': lambda: (np.mean(rho(e)), np.mean(np.clip(e / BETA, -1, 1) * w)),
        'sq_rel_err': lambda: (np.mean(e * e), 2 * np.mean(e * w)),
        'log_l1': lambda: (np.mean(np.abs(z)), np.mean(np.sign(z))),
        'log_huber': lambda: (np.mean(huber()), np.mean(np.clip(z / BETA, -1, 1))),
        'log_l2': lambda: (np.mean(z * z), 2 * np.mean(z)),
    }
    return {only: table[only]()} if only else {k: v() for k, v in table.items()}


def argmin_delta(r, name, grid=None):
    from scipy.optimize import minimize_scalar
    lo, hi = (-1.0, 1.0) if grid is None else (float(grid[0]), float(grid[-1]))
    res = minimize_scalar(lambda d: losses(r, d, name)[name][0], bounds=(lo, hi), method='bounded', options={'xatol': 1e-6})
    return float(res.x)


def main(argc, *argv):
    global np, plt
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = camp.CAMPAIGN / 'experiments' / 'D006_loss'
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = camp.CAMPAIGN / 'figures'
    names = list(losses(np.zeros(3), 0.0))
    rng = np.random.default_rng(0)
    result = {'beta': BETA}

    # 1. symmetric multiplicative errors: factor k over or under
    sym = []
    for k in (1.05, 1.1, 1.25, 1.5, 2.0):
        row = {'k': k}
        for tag, r in (('under', -np.log(k)), ('over', np.log(k))):
            for n, (v, g) in losses(np.array([r]), 0.0).items():
                row[f'{n}:{tag}'] = float(v)
        row['absrel_over/under'] = row['absrel:over'] / row['absrel:under']
        sym.append(row)
    result['symmetric_errors'] = sym

    # 2. optimal delta vs spread for r ~ N(0, sigma^2): theory AbsRel -sigma^2, squared relative -1.5 sigma^2, log 0
    sigmas = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
    opt = []
    N = 100_000
    base = rng.standard_normal(N)
    for s in sigmas:
        r = s * base
        row = {'sigma': s, 'theory_absrel': -s * s, 'theory_sq_rel_err': -1.5 * s * s}
        for n in names:
            row[n] = argmin_delta(r, n, np.linspace(-0.6, 0.3, 1801))
        # relative AbsRel excess at delta = 0 and at the optimum
        row['absrel_at_0'] = float(losses(r, 0.0)['absrel'][0])
        row['absrel_at_opt'] = float(losses(r, row['absrel'])['absrel'][0])
        opt.append(row)
    result['optimal_delta_vs_sigma_gaussian'] = opt

    # 3. skewed / bimodal target distributions
    cases = {'bimodal_pm0.2': np.concatenate([rng.normal(-0.2, 0.03, N // 2), rng.normal(0.2, 0.03, N // 2)]),
             'right_skew_logexp': rng.exponential(0.15, N) - 0.15, 'heavy_tail_t3': 0.08 * rng.standard_t(3, N),
             'ambiguity_0.6/0.4': np.concatenate([rng.normal(-0.15, 0.03, int(.6 * N)), rng.normal(0.25, 0.03, int(.4 * N))])}
    dist = {}
    for c, r in cases.items():
        dist[c] = {n: argmin_delta(r, n, np.linspace(-0.6, 0.6, 2401)) for n in names}
        dist[c]['median_logratio_neg'] = float(-np.median(r))
        dist[c]['mean_logratio_neg'] = float(-np.mean(r))
    result['optimal_delta_nongaussian'] = dist

    # 4. loss and gradient curves (figure + data)
    ds = np.linspace(-0.5, 0.5, 201)
    curves = {}
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for j, s in enumerate((0.05, 0.15, 0.3)):
        r = s * base[:100000]
        for n in names:
            v = np.array([losses(r, d)[n][0] for d in ds])
            g = np.array([losses(r, d)[n][1] for d in ds])
            ax[0, j].plot(ds, v / v.max(), label=n)
            ax[1, j].plot(ds, g, label=n)
            curves[f'sigma{s}|{n}'] = {'delta': ds.tolist(), 'loss': v.tolist(), 'grad': g.tolist()}
        ax[0, j].set_title(f'loss/max, r~N(0,{s}^2)')
        ax[1, j].set_title('d loss / d delta')
        ax[1, j].axhline(0, c='k', lw=.5)
        ax[1, j].set_ylim(-1.5, 1.5)
        ax[1, j].set_xlabel('log-scale correction delta')
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / 'd006_loss_gradient_curves.png', dpi=110)
    camp.save_json(fig_dir / 'd006_loss_gradient_curves.json', curves)
    plt.close(fig)

    # 5. optimal delta vs sigma figure
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for n in names:
        ax.plot(sigmas, [r[n] for r in opt], marker='o', ms=3, label=n)
    ax.plot(sigmas, [-s * s for s in sigmas], 'k--', label='-sigma^2 (theory AbsRel)')
    ax.set_xlabel('sigma of log-ratio'), ax.set_ylabel('argmin delta'), ax.legend(fontsize=7), ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(fig_dir / 'd006_optimal_delta_vs_sigma.png', dpi=110)
    camp.save_json(fig_dir / 'd006_optimal_delta_vs_sigma.json', opt)
    plt.close(fig)

    # 6. recovered data: per-image pixel-level optimal corrections from D001 samples
    d001 = camp.CAMPAIGN / 'experiments' / (argv[1] if argc > 1 else 'D001_main')
    rows = []
    for rec_line in (d001 / 'records.jsonl').read_text().splitlines():
        rec = json.loads(rec_line)
        if rec.get('excluded'):
            continue
        z = np.load(d001 / 'samples' / f"{rec['domain']}_{rec['index']:03d}.npz")
        g = z['gt']
        for model in ('A.vitl', 'A.vitb'):
            key = f'{model}|unknown|base'
            key = key if key in z.files else f'{model}|unknown|final'
            if key not in z.files:
                continue
            r = np.log(z[key] / g).astype(np.float64)
            row = {'domain': rec['domain'], 'index': rec['index'], 'scene': rec['scene'], 'model': model,
                   'gt_pixels': rec['gt_pixels'], 'r_median': float(np.median(r)), 'r_mean': float(r.mean()), 'r_std': float(r.std())}
            for n in ('absrel', 'smoothl1_rel', 'log_l1', 'log_huber', 'log_l2', 'sq_rel_err'):
                row[f'delta_{n}'] = argmin_delta(r, n, np.linspace(-1.0, 1.0, 801))
            rows.append(row)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(out / 'per_image_optimal_delta.csv', index=False)
    summ = {}
    for (model, domain), g in df.groupby(['model', 'domain']):
        s = float(g['delta_log_l1'].std())
        summ[f'{model}|{domain}'] = {
            'n': int(len(g)), 'mean_delta_logl1(median-aligned)': float(g['delta_log_l1'].mean()),
            'mean_delta_absrel': float(g['delta_absrel'].mean()), 'mean_delta_smoothl1': float(g['delta_smoothl1_rel'].mean()),
            'mean_delta_logl2': float(g['delta_log_l2'].mean()),
            'within_image_tilt(absrel-logl1)': float((g['delta_absrel'] - g['delta_log_l1']).mean()),
            'across_image_sigma_of_oracle_logscale': s, 'minus_sigma2_prediction': -s * s,
            'mean_pixel_std_logratio': float(g['r_std'].mean())}
    result['recovered_per_domain'] = summ

    # 7. supervision share: image-level vs pixel-level weighting and scene concentration
    share = {}
    for (model, domain), g in df[df.model == 'A.vitl'].groupby(['model', 'domain']):
        w = g['gt_pixels'].values.astype(float)
        sc = g.groupby('scene')['gt_pixels'].sum().sort_values(ascending=False)
        share[domain] = {'images': int(len(g)), 'pixel_weight_top1_image': float(w.max() / w.sum()),
                         'pixel_weight_effective_images(1/sum w^2)': float(1 / np.sum((w / w.sum()) ** 2)),
                         'scenes': int(len(sc)), 'top1_scene_pixel_share': float(sc.iloc[0] / sc.sum()),
                         'gt_pixels_min_median_max': [int(w.min()), int(np.median(w)), int(w.max())]}
    result['supervision_share_pixel_weighted'] = share
    camp.save_json(out / 'd006_results.json', result)
    print(json.dumps({k: result[k] for k in ('symmetric_errors', 'optimal_delta_vs_sigma_gaussian')}, indent=0)[:3000])
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
