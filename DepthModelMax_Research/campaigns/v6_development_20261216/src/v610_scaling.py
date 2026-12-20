"""V610: learning / scaling diagnostics for the deterministic V6 scale head (MLP on geometry + pooled tokens, pixel AbsRel loss).

Usage: v610_scaling.py FOUNDATION [regime=U] [seeds=2] [tag=V610]
Axes: (a) number of training scenes (fraction of train groups), (b) number / identity of training camera families, (c) head width (trainable params),
(d) optimisation steps (epoch cap). Metric: dev-original composite AbsRel relative change vs the foundation baseline, fraction of oracle improvement
recovered, worst domain. Dev only. Held-out-camera subset reported when it exists in the dev set.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))


def main(argc, *argv):
    import numpy as np
    import pandas as pd
    import torch
    from depthModelMax.v6 import campaign as C, cachedata as cd, scale as S
    fname = argv[1]
    o = dict(a.split('=', 1) for a in argv[2:argc])
    regime, seeds, tag = o.get('regime', 'U'), int(o.get('seeds', 2)), o.get('tag', 'V610')
    out = C.CAMPAIGN / 'experiments' / f'{tag}_scaling_{fname}_{regime}'
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    co = cd.Cohort(fname, views=('orig', 'crop'), buckets=('train', 'dev'))
    logD = co.logD_u if regime == 'U' else co.logD_k
    ystar = cd.oracle_log_scale(logD, co.gt)
    ok = np.isfinite(ystar)
    G = S.geometry_features(co, log_f=(co.log_f_true if regime == 'K' else None), known=regime == 'K')
    pooled = np.concatenate([co.enc_cls, co.enc_mean], 1)
    dev = (co.bucket == 'dev') & (co.view == 'orig') & ok
    train_all = (co.bucket == 'train') & ok & (co.view == 'orig')          # base recipe: original views only (crop augmentation hurt in V604)
    train_crop = (co.bucket == 'train') & ok
    base_ar = cd.absrel_rows(logD, co.gt)
    orc_ar = cd.absrel_rows(logD, co.gt, np.where(ok, ystar, 0))
    comp0, per0 = cd.per_domain_composite(base_ar[dev], co.domain[dev])
    compo, _ = cd.per_domain_composite(orc_ar[dev], co.domain[dev])
    TlogD, Tgt, Ty = torch.from_numpy(logD), torch.from_numpy(co.gt), torch.from_numpy(np.where(ok, ystar, 0).astype(np.float32))
    rows = []

    def trial(axis, level, tr_mask, hidden=128, epochs=120, n_cams=None):
        for sd in range(seeds):
            rng = np.random.default_rng(100 + sd)
            gtr = np.unique(co.group[tr_mask])
            vg = set(rng.choice(gtr, max(2, int(0.15 * len(gtr))), replace=False))
            va = tr_mask & np.isin(co.group, list(vg)); tr = tr_mask & ~va
            if tr.sum() < 20 or va.sum() < 5:
                continue
            Zg = torch.from_numpy(S.standardise(G[tr], G)[1].astype(np.float32))
            Zp = torch.from_numpy(((pooled - pooled[tr].mean(0)) / (pooled[tr].std(0) + 1e-6)).astype(np.float32))
            model, hist = S.fit_head(lambda: S.GlobalHead(G.shape[1], pooled.shape[1], hidden=hidden), Zg, Zp, None, TlogD, Tgt, Ty, np.nonzero(tr)[0], np.nonzero(va)[0],
                                     seed=sd, epochs=epochs, patience=max(epochs, 20) if epochs < 40 else 20)
            lo, hi = np.percentile(ystar[tr], [0.5, 99.5])
            yh = np.clip(S.predict(model, Zg, Zp, None, np.arange(len(co))), lo, hi)
            ar = cd.absrel_rows(logD, co.gt, yh)
            comp, per = cd.per_domain_composite(ar[dev], co.domain[dev])
            ho = dev & co.heldout_camera
            rows.append({'axis': axis, 'level': level, 'seed': sd, 'n_train_views': int(tr.sum()), 'n_train_groups': int(len(np.unique(co.group[tr]))),
                         'n_train_cameras': int(len(np.unique(co.camera_id[tr]))), 'params': int(sum(p.numel() for p in model.parameters())), 'epochs_run': len(hist),
                         'rel_vs_baseline': comp / comp0 - 1, 'oracle_fraction_recovered': (comp0 - comp) / (comp0 - compo),
                         'worst_domain_rel': max(per[d] / per0[d] - 1 for d in per), 'heldout_camera_rel': float(ar[ho].mean() / base_ar[ho].mean() - 1) if ho.any() else None,
                         'final_train_loss': hist[-1]['train'], 'best_val': min(h['val'] for h in hist)})
        print(axis, level, flush=True)

    groups = np.unique(co.group[train_all])
    for frac in (0.1, 0.25, 0.5, 1.0):
        for rep in range(2 if frac < 1 else 1):
            r = np.random.default_rng(7 + rep)
            keep = set(r.choice(groups, max(3, int(frac * len(groups))), replace=False))
            trial('n_scenes', f'{frac:.2f}#{rep}', train_all & np.isin(co.group, list(keep)))
    cams_order = [['av2'], ['av2', 'sun_kv2'], ['av2', 'sun_kv2', 'sun_realsense'], ['av2', 'sun_kv2', 'sun_realsense', 'sun_kv1', 'sun_xtion']]
    for dm in cams_order:
        trial('train_domains', '+'.join(dm), train_all & np.isin(co.domain, dm))
    for dm in ('av2', 'sun_kv2', 'sun_realsense', 'sun_kv1', 'sun_xtion'):
        trial('leave_domain_out_train', f'-{dm}', train_all & (co.domain != dm))
    for h in (8, 32, 128, 512):
        trial('head_width', h, train_all, hidden=h)
    for ep in (5, 15, 40, 120):
        trial('epochs', ep, train_all, epochs=ep)
    trial('crop_aug', 'orig+synthetic_zoom', train_crop)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'scaling_results.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(df.groupby(['axis', 'level'])[['n_train_views', 'n_train_groups', 'params', 'rel_vs_baseline', 'oracle_fraction_recovered', 'worst_domain_rel']].mean().round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
