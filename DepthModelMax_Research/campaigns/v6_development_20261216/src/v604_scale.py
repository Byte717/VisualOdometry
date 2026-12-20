"""V604 (Gate D): deterministic image-level metric-scale recovery from cached evidence.

Usage: v604_scale.py FOUNDATION regime=U|K [aug=1] [seeds=3] [tag=V604]
Regime U: base depth = foundation with its own solver focal (unknown camera). Regime K: base depth with TRUE intrinsics (known camera).
Target: y* = log s*, s* = AbsRel-optimal global scalar of the base depth at the cached pixels (oracle, training/eval only).
Models: S0 controls (identity, train-constant, domain prior [PRIVILEGED], ridge on geometry statistics) -> S1 (ridge / MLP on geometry + pooled features)
-> S2 (ridge on geometry + regional grid, learned attention pooling, reliability-weighted regional evidence).
Evaluation: dev originals (ranking set), per-domain composite AbsRel (geometric mean of 5 domains), scene-cluster paired bootstrap, LODO splits.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))


def boot_rel(val_a, val_b, domain, group, n=2000, seed=0):
    """Scene-cluster paired bootstrap of the relative change of the 5-domain composite: (comp(b) - comp(a)) / comp(a)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    doms = np.unique(domain)
    cl = {d: [np.nonzero((domain == d) & (group == g))[0] for g in np.unique(group[domain == d])] for d in doms}
    out = []
    for _ in range(n):
        la, lb = [], []
        for d in doms:
            ids = np.concatenate([cl[d][k] for k in rng.integers(0, len(cl[d]), len(cl[d]))])
            la.append(np.log(val_a[ids].mean())); lb.append(np.log(val_b[ids].mean()))
        out.append(np.exp(np.mean(lb) - np.mean(la)) - 1)
    pt = np.exp(np.mean([np.log(val_b[domain == d].mean()) - np.log(val_a[domain == d].mean()) for d in doms])) - 1
    return float(pt), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main(argc, *argv):
    import numpy as np
    import pandas as pd
    import torch
    from depthModelMax.v6 import campaign as C, cachedata as cd, heads, scale as S
    fname = argv[1]
    o = dict(a.split('=', 1) for a in argv[2:argc])
    regime, aug, seeds, tag = o.get('regime', 'U'), int(o.get('aug', 1)), int(o.get('seeds', 3)), o.get('tag', 'V604')
    models_sel = o.get('models', 'ridge_G,ridge_GP,mlp_GP,ridge_GR,attn_GR,rel_GR').split(',')
    out = C.CAMPAIGN / 'experiments' / f'{tag}_scale_{fname}_{regime}'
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
    tr_all = (co.bucket == 'train') & ok
    tr = tr_all & ((co.view == 'orig') | bool(aug))
    dev = (co.bucket == 'dev') & (co.view == 'orig') & ok
    base_ar = cd.absrel_rows(logD, co.gt)
    orc_ar = cd.absrel_rows(logD, co.gt, np.where(ok, ystar, 0))
    domains = np.unique(co.domain[dev])

    def evaluate(name, yhat, mask, extra=None):
        ar = cd.absrel_rows(logD, co.gt, np.where(np.isfinite(yhat), yhat, 0.0))
        comp, per = cd.per_domain_composite(ar[mask], co.domain[mask])
        comp0, per0 = cd.per_domain_composite(base_ar[mask], co.domain[mask])
        compo, _ = cd.per_domain_composite(orc_ar[mask], co.domain[mask])
        rel = {d: per[d] / per0[d] - 1 for d in per}
        row = {'model': name, 'n': int(mask.sum()), 'composite_absrel': comp, 'baseline_composite': comp0, 'oracle_composite': compo,
               'rel_change_vs_baseline': comp / comp0 - 1, 'oracle_fraction_recovered': (comp0 - comp) / (comp0 - compo),
               'corr_with_oracle': heads.corr(yhat[mask], ystar[mask]), 'resid_rmse_logscale': float(np.sqrt(np.mean((yhat[mask] - ystar[mask]) ** 2))),
               'oracle_rmse_if_identity': float(np.sqrt(np.mean(ystar[mask] ** 2))),
               'sign_agreement': float(np.mean(np.sign(yhat[mask]) == np.sign(ystar[mask]))), 'mean_abs_correction': float(np.mean(np.abs(yhat[mask]))),
               'frac_images_improved': float(np.mean(ar[mask] < base_ar[mask])), 'worst_domain_rel_change': max(rel.values()),
               **{f'rel_{d}': v for d, v in rel.items()}, **(extra or {})}
        return row, ar

    ylo, yhi = np.percentile(ystar[tr], [0.5, 99.5])      # finite numerical bounds on the predicted log-scale (training targets only)
    clipy = lambda v: np.clip(v, ylo, yhi)
    rows, preds, ars = [], {}, {}
    zero = np.zeros(len(co))
    preds['S0_identity'] = zero
    # best constant by train pixel AbsRel (1-D search)
    cs = np.linspace(-0.4, 0.6, 201)
    cost = [np.nanmean(cd.absrel_rows(logD[tr], co.gt[tr], c)) for c in cs]
    preds['S0_train_constant'] = np.full(len(co), cs[int(np.argmin(cost))])
    dm = {d: np.mean(ystar[tr & (co.domain == d)]) for d in np.unique(co.domain[tr])}
    preds['S0_domain_prior(PRIVILEGED)'] = np.array([dm.get(d, 0.0) for d in co.domain])
    # train/val split by groups for early stopping
    gtr = np.unique(co.group[tr])
    rng = np.random.default_rng(0)
    val_groups = set(rng.choice(gtr, max(2, int(0.15 * len(gtr))), replace=False))
    va_mask = tr & np.isin(co.group, list(val_groups))
    tr_fit = tr & ~va_mask
    Zg = S.standardise(G[tr_fit], G)[1].astype(np.float32)
    mu_p, sd_p = pooled[tr_fit].mean(0), pooled[tr_fit].std(0) + 1e-6
    Zp = ((pooled - mu_p) / sd_p).astype(np.float32)
    Tg = torch.from_numpy(Zg); Tp = torch.from_numpy(Zp)
    Ttok = torch.from_numpy(grid.astype(np.float32))
    TlogD = torch.from_numpy(logD); Tgt = torch.from_numpy(co.gt); Ty = torch.from_numpy(np.where(ok, ystar, 0).astype(np.float32))
    for nm in models_sel:
        if nm.startswith('ridge'):
            X = {'ridge_G': G, 'ridge_GP': np.concatenate([G, pooled], 1), 'ridge_GR': np.concatenate([G, grid.reshape(len(co), -1)], 1)}[nm]
            m = heads.Ridge().fit(X[tr], ystar[tr], co.group[tr])
            preds[f'S_{nm}'] = clipy(m.predict(X))
            rows_extra = {'alpha': m.alpha}
        else:
            for sd in range(seeds):
                if nm == 'mlp_GP':
                    make = lambda: S.GlobalHead(G.shape[1], pooled.shape[1])
                    kw = dict(vis=Tp, tokens=None)
                elif nm == 'attn_GR':
                    make = lambda: S.AttnPoolHead(G.shape[1], grid.shape[2], grid.shape[1])
                    kw = dict(vis=None, tokens=Ttok)
                elif nm == 'rel_GR':
                    make = lambda: S.ReliabilityHead(G.shape[1], grid.shape[2], grid.shape[1])
                    kw = dict(vis=None, tokens=Ttok)
                elif nm == 'mlp_G':
                    make = lambda: S.GlobalHead(G.shape[1], 0)
                    kw = dict(vis=None, tokens=None)
                model, hist = S.fit_head(make, Tg, kw['vis'], kw['tokens'], TlogD, Tgt, Ty, np.nonzero(tr_fit)[0], np.nonzero(va_mask)[0], seed=sd)
                p = clipy(S.predict(model, Tg, kw['vis'], kw['tokens'], np.arange(len(co))))
                preds[f'S_{nm}_seed{sd}'] = p
                json.dump(hist, open(out / f'train_curve_{nm}_seed{sd}.json', 'w'))
    for nm, p in preds.items():
        row, ar = evaluate(nm, p, dev)
        rows.append(row); ars[nm] = ar
    # seed aggregation for NN models: report each seed and the mean of seed predictions
    for nm in models_sel:
        ks = [k for k in preds if k.startswith(f'S_{nm}_seed')]
        if ks:
            pm = np.mean([preds[k] for k in ks], 0)
            row, ar = evaluate(f'S_{nm}_seedmean', pm, dev, {'seed_sd_of_rel_change': float(np.std([r['rel_change_vs_baseline'] for r in rows if r['model'] in ks]))})
            rows.append(row); ars[f'S_{nm}_seedmean'] = ar
            preds[f'S_{nm}_seedmean'] = pm
    # paired bootstrap vs baseline and vs constant for every model
    for r in rows:
        a0, a1, ac = base_ar[dev], ars[r['model']][dev], ars['S0_train_constant'][dev]
        pt, lo, hi = boot_rel(a0, a1, co.domain[dev], co.group[dev], n=1000)
        r['ci_vs_baseline'] = [pt, lo, hi]
        pt, lo, hi = boot_rel(ac, a1, co.domain[dev], co.group[dev], n=1000)
        r['ci_vs_constant'] = [pt, lo, hi]
    df = pd.DataFrame(rows)
    df.to_csv(out / 'scale_results.csv', index=False)
    np.savez_compressed(out / 'predictions.npz', view_id=co.view_id, ystar=ystar, **preds)
    # leave-one-domain-out for the ridge models and the best NN family quickly (ridge only: deterministic)
    lod = []
    for held in ('av2', 'sunrgbd') + tuple(d for d in np.unique(co.domain) if d.startswith('sun_')):
        hm = (co.domain == held) if held.startswith('sun_') or held == 'av2' else (co.dataset == held)
        trm = tr & ~hm
        tem = dev & hm
        if not tem.any() or not trm.any():
            continue
        for nm, X in (('ridge_G', G), ('ridge_GP', np.concatenate([G, pooled], 1)), ('ridge_GR', np.concatenate([G, grid.reshape(len(co), -1)], 1))):
            m = heads.Ridge().fit(X[trm], ystar[trm], co.group[trm])
            yh = np.clip(m.predict(X), *np.percentile(ystar[trm], [0.5, 99.5]))
            c = cs[int(np.argmin([np.nanmean(cd.absrel_rows(logD[trm], co.gt[trm], v)) for v in cs]))]
            ar = cd.absrel_rows(logD, co.gt, yh)
            arc = cd.absrel_rows(logD, co.gt, c)
            lod.append({'held_out': held, 'model': nm, 'n': int(tem.sum()), 'absrel_baseline': float(base_ar[tem].mean()), 'absrel_model': float(ar[tem].mean()),
                        'absrel_train_constant': float(arc[tem].mean()), 'absrel_oracle': float(orc_ar[tem].mean()), 'corr_with_oracle': heads.corr(yh[tem], ystar[tem]),
                        'rel_change_vs_baseline': float(ar[tem].mean() / base_ar[tem].mean() - 1)})
    pd.DataFrame(lod).to_csv(out / 'lodo_results.csv', index=False)
    C.save_json(out / 'config.json', {'foundation': fname, 'regime': regime, 'aug': aug, 'seeds': seeds, 'models': models_sel, 'n_train_views': int(tr.sum()),
                                      'n_dev_views': int(dev.sum()), 'G_dim': int(G.shape[1]), 'pooled_dim': int(pooled.shape[1]), 'grid': list(grid.shape[1:])})
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(df[['model', 'composite_absrel', 'baseline_composite', 'oracle_composite', 'rel_change_vs_baseline', 'oracle_fraction_recovered', 'corr_with_oracle',
              'resid_rmse_logscale', 'sign_agreement', 'frac_images_improved', 'worst_domain_rel_change']].round(4).to_string())
    print(pd.DataFrame(lod).round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
