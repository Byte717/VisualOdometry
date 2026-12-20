"""V605 (Gate E): distributional residual log-scale heads vs matched deterministic heads, with risk-aware (alpha-shrunk) correction.

Usage: v605_dist.py FOUNDATION regime=U|K [aug=1] [seeds=3] [tag=V605]
Heads (all on geometry statistics G [+ pooled tokens P | regional grid R]): deterministic MLP (pixel AbsRel loss), Gaussian (NLL), categorical over K=41 bins
(NLL; bin support from TRAIN targets only), attention-pooled categorical, reliability-weighted regional mixture. Prior baselines: training marginal
(categorical histogram / Gaussian), which tell whether a distribution carries image-conditional information or only reproduces the training prior.
Readouts of a categorical: mode, median, E[y], log E[e^y], tilted median (scale-only AbsRel optimum), pixel-risk decision.
Risk-aware correction: D = D0 exp(alpha * y_hat), alpha in {0, .25, .5, .75, 1}, plus a learned per-image alpha from calibrated spread. Everything evaluated on dev originals.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argc, *argv):
    import numpy as np
    import pandas as pd
    import torch
    from depthModelMax.v6 import campaign as C, cachedata as cd, heads, scale as S, dist as DS
    from v604_scale import boot_rel
    fname = argv[1]
    o = dict(a.split('=', 1) for a in argv[2:argc])
    regime, aug, seeds, tag = o.get('regime', 'U'), int(o.get('aug', 1)), int(o.get('seeds', 3)), o.get('tag', 'V605')
    out = C.CAMPAIGN / 'experiments' / f'{tag}_dist_{fname}_{regime}'
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    co = cd.Cohort(fname, views=('orig', 'crop'), buckets=('train', 'dev'))
    logD = co.logD_u if regime == 'U' else co.logD_k
    known = regime == 'K'
    ystar = cd.oracle_log_scale(logD, co.gt)
    ok = np.isfinite(ystar)
    G = S.geometry_features(co, log_f=(co.log_f_true if known else None), known=known)
    pooled = np.concatenate([co.enc_cls, co.enc_mean], 1)
    grid = co.enc_grid
    tr_all = (co.bucket == 'train') & ok & ((co.view == 'orig') | bool(aug))
    dev = (co.bucket == 'dev') & (co.view == 'orig') & ok
    rng = np.random.default_rng(0)
    gtr = np.unique(co.group[tr_all])
    vg = set(rng.choice(gtr, max(2, int(0.15 * len(gtr))), replace=False))
    va = tr_all & np.isin(co.group, list(vg))
    tr = tr_all & ~va
    centres = DS.make_bins(ystar[tr_all], K=41)
    K = len(centres)
    btarget = torch.from_numpy(DS.bin_index(np.where(ok, ystar, 0), centres))
    Ty = torch.from_numpy(np.where(ok, ystar, 0).astype(np.float32))
    Zg = torch.from_numpy(S.standardise(G[tr], G)[1].astype(np.float32))
    Zp = torch.from_numpy(((pooled - pooled[tr].mean(0)) / (pooled[tr].std(0) + 1e-6)).astype(np.float32))
    Tok = torch.from_numpy(grid.astype(np.float32))
    TlogD, Tgt = torch.from_numpy(logD), torch.from_numpy(co.gt)
    base_ar = cd.absrel_rows(logD, co.gt)
    ylo, yhi = centres[0], centres[-1]
    # empirical pixel residual (training pixels) for the pixel-risk decision: eps = log g - log D0 - y*
    eps = []
    for i in np.nonzero(tr_all)[0][::5]:
        e = np.log(co.gt[i]) - logD[i] - ystar[i]
        eps.append(e[np.isfinite(e)][::8])
    eps = np.concatenate(eps)
    rows, store = [], {}

    def evaluate(name, yhat, P=None, extra=None):
        ar = cd.absrel_rows(logD, co.gt, np.where(np.isfinite(yhat), np.clip(yhat, ylo, yhi), 0.0))
        comp, per = cd.per_domain_composite(ar[dev], co.domain[dev])
        comp0, per0 = cd.per_domain_composite(base_ar[dev], co.domain[dev])
        r = {'model': name, 'composite_absrel': comp, 'rel_vs_baseline': comp / comp0 - 1, 'worst_domain_rel': max(per[d] / per0[d] - 1 for d in per),
             'corr_with_oracle': heads.corr(yhat[dev], ystar[dev]), 'resid_rmse': float(np.sqrt(np.mean((yhat[dev] - ystar[dev]) ** 2))),
             'frac_images_improved': float(np.mean(ar[dev] < base_ar[dev])), **(extra or {})}
        if P is not None:
            lp = np.log(P[dev][np.arange(dev.sum()), DS.bin_index(ystar[dev], centres)].clip(1e-9))
            r['nll_binned'] = float(-lp.mean())
            r.update({f'cal_{k}': v for k, v in DS.calibration(P[dev], centres, ystar[dev]).items()})
        rows.append(r)
        store[name] = ar
        return r

    evaluate('identity', np.zeros(len(co)))
    # priors: training marginal
    hist = np.bincount(DS.bin_index(ystar[tr_all], centres), minlength=K).astype(float) + 0.5
    hist /= hist.sum()
    Pprior = np.tile(hist, (len(co), 1))
    ro = DS.readouts(Pprior[:1], centres)
    for k in ('median', 'mean_log', 'tilted_median'):
        evaluate(f'prior_hist/{k}', np.full(len(co), ro[k][0]), Pprior)
    # models
    specs = {
        'det_mlp_GP': ('det', lambda: S.GlobalHead(G.shape[1], pooled.shape[1]), Zp, None),
        'gauss_GP': ('gauss', lambda: S.GlobalHead(G.shape[1], pooled.shape[1], out=2), Zp, None),
        'cat_GP': ('cat', lambda: S.GlobalHead(G.shape[1], pooled.shape[1], out=K), Zp, None),
        'cat_attn_GR': ('cat', lambda: S.AttnPoolHead(G.shape[1], grid.shape[2], grid.shape[1], out=K), None, Tok),
        'mix_rel_GR': ('mix', lambda: DS.MixtureHead(G.shape[1], grid.shape[2], grid.shape[1], K), None, Tok),
    }
    pred_all = {}
    for nm, (kind, make, vis, tok) in specs.items():
        Ps, mus, sig = [], [], []
        dets = []
        for sd in range(seeds):
            if kind == 'det':
                model, hist_ = S.fit_head(make, Zg, vis, tok, TlogD, Tgt, Ty, np.nonzero(tr)[0], np.nonzero(va)[0], seed=sd)
                dets.append(np.clip(S.predict(model, Zg, vis, tok, np.arange(len(co))), ylo, yhi))
                continue
            model, hist_ = DS.fit_dist(make, kind, Zg, vis, tok, btarget, Ty, np.nonzero(tr)[0], np.nonzero(va)[0], seed=sd, centres=centres, label_smooth=0.03 if kind in ('cat', 'mix') else 0.0)
            P, mu, sg = DS.predict_P(model, kind, Zg, vis, tok, np.arange(len(co)), centres)
            Ps.append(P); mus.append(mu); sig.append(sg)
            json.dump(hist_, open(out / f'curve_{nm}_seed{sd}.json', 'w'))
        if kind == 'det':
            evaluate(nm, np.mean(dets, 0))
            pred_all[nm] = np.mean(dets, 0)
            continue
        P = np.mean(Ps, 0)                                  # seed-ensemble of predictive distributions
        pred_all[nm + '|P'] = P.astype(np.float32)
        if kind == 'gauss':
            mu = np.mean(mus, 0)
            evaluate(f'{nm}/mu', np.clip(mu, ylo, yhi), P)
            evaluate(f'{nm}/tilted_median', DS.readouts(P, centres)['tilted_median'], P)
            pred_all[nm + '|sigma'] = np.mean(sig, 0)
            continue
        R = DS.readouts(P, centres)
        for k, v in R.items():
            evaluate(f'{nm}/{k}', v, P)
        evaluate(f'{nm}/pixel_risk', DS.pixel_risk_decision(P, centres, eps), P)
        sp = np.sqrt((P * (centres[None] - R['mean_log'][:, None]) ** 2).sum(1))
        pred_all[nm + '|spread'] = sp
        # per-image seed disagreement (epistemic proxy)
        if len(Ps) > 1:
            pred_all[nm + '|seed_sd'] = np.std([DS.readouts(p, centres)['mean_log'] for p in Ps], 0)
    # alpha shrinkage on the best deterministic-like readouts
    for base_name in ('det_mlp_GP', 'cat_GP/tilted_median', 'gauss_GP/mu'):
        if base_name == 'det_mlp_GP':
            yh = pred_all['det_mlp_GP']
        else:
            yh = [r for r in rows if r['model'] == base_name]
            yh = None
        # re-extract predictions from the stored AbsRel is not possible; recompute readout
    best_cat = 'cat_GP'
    yh_cat = DS.readouts(pred_all[f'{best_cat}|P'].astype(np.float64), centres)['tilted_median']
    spread = pred_all[f'{best_cat}|spread']
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        evaluate(f'alpha={alpha}/cat_GP_tilted', alpha * yh_cat)
        evaluate(f'alpha={alpha}/det_mlp_GP', alpha * pred_all['det_mlp_GP'])
    # confidence-based: apply correction only when spread below its train-median (abstention) and spread-calibrated shrink alpha=1/(1+(sp/s0)^2)
    s0 = np.median(spread[tr_all])
    evaluate('conf_abstain(spread<median)/cat_GP_tilted', np.where(spread < s0, yh_cat, 0.0))
    evaluate('spread_shrink 1/(1+(sp/s0)^2)/cat_GP_tilted', yh_cat / (1 + (spread / s0) ** 2))
    # learned risk: predict the image-level benefit b = A(0) - A(y_hat) with ridge on [spread, |y_hat|, G], apply the correction only if predicted benefit > 0 (fit on train OOF-free: train views)
    ar_corr = cd.absrel_rows(logD, co.gt, yh_cat)
    ben = base_ar - ar_corr
    X = np.concatenate([np.stack([spread, np.abs(yh_cat)], 1), G], 1)
    mb = heads.Ridge().fit(X[tr_all & np.isfinite(ben)], ben[tr_all & np.isfinite(ben)], co.group[tr_all & np.isfinite(ben)])
    pb = mb.predict(X)
    evaluate('predicted_benefit_gate/cat_GP_tilted', np.where(pb > 0, yh_cat, 0.0), extra={'coverage': float(np.mean((pb > 0)[dev]))})
    df = pd.DataFrame(rows)
    for i, r in df.iterrows():
        pt, lo, hi = boot_rel(base_ar[dev], store[r['model']][dev], co.domain[dev], co.group[dev], n=600)
        df.at[i, 'ci_lo'], df.at[i, 'ci_hi'] = lo, hi
    df.to_csv(out / 'dist_results.csv', index=False)
    np.savez_compressed(out / 'predictions.npz', view_id=co.view_id, ystar=ystar, centres=centres, **pred_all)
    # risk-coverage: sort dev images by spread, apply correction to lowest-spread fraction c; report composite AbsRel
    rc = []
    order = np.argsort(spread[dev])
    didx = np.nonzero(dev)[0][order]
    for c in np.linspace(0.1, 1.0, 10):
        sel = np.zeros(len(co), bool); sel[didx[:int(c * len(didx))]] = True
        ar = np.where(sel, ar_corr, base_ar)
        comp, _ = cd.per_domain_composite(ar[dev], co.domain[dev])
        rc.append({'coverage': float(c), 'composite_absrel': comp})
    pd.DataFrame(rc).to_csv(out / 'risk_coverage.csv', index=False)
    C.save_json(out / 'config.json', {'foundation': fname, 'regime': regime, 'seeds': seeds, 'K_bins': K, 'bin_support': [float(centres[0]), float(centres[-1])],
                                      'prior_hist_entropy_nats': float(-(hist * np.log(hist)).sum()), 'n_train': int(tr.sum()), 'n_val': int(va.sum()), 'n_dev': int(dev.sum())})
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(df[['model', 'composite_absrel', 'rel_vs_baseline', 'ci_lo', 'ci_hi', 'worst_domain_rel', 'corr_with_oracle', 'nll_binned', 'cal_coverage_50', 'cal_coverage_80']].round(4).to_string())
    print(pd.DataFrame(rc).round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
