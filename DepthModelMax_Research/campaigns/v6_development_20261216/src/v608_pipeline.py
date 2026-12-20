"""V608: full V6 pipeline on cached evidence = camera estimator -> camera-corrected base depth D0(f_hat) -> scale head.

Usage: v608_pipeline.py FOUNDATION [seeds=3] [tag=V608] [aug=1] [heads=mlp_GP]
Camera options: solver (A), B_pooled (ridge on pooled tokens), E_A+D+pooled (adds the Depth Pro 2 focal estimator), F_true (oracle, diagnostic).
Train views use OUT-OF-FOLD camera estimates (grouped 5-fold on scene groups) so the scale head sees realistic camera errors; dev views use the
estimator fitted on all train views. Ranking uses dev originals only. Baselines: foundation unknown-camera (solver), foundation known-camera.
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
    from depthModelMax.v6 import campaign as C, cachedata as cd, heads, scale as S
    from v604_scale import boot_rel
    fname = argv[1]
    o = dict(a.split('=', 1) for a in argv[2:argc])
    seeds, tag, aug = int(o.get('seeds', 3)), o.get('tag', 'V608'), int(o.get('aug', 1))
    head_kinds = o.get('heads', 'mlp_GP').split(',')
    cam_aug = int(o.get('cam_aug', 1))
    out = C.CAMPAIGN / 'experiments' / f'{tag}_pipeline_{fname}'
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    co = cd.Cohort(fname, views=('orig', 'crop'), buckets=('train', 'dev'))
    dp2 = {}
    p = C.CAMPAIGN / 'manifests' / 'dp2focal.jsonl'
    if p.exists():
        for l in p.read_text().splitlines():
            r = json.loads(l); dp2[r['view_id']] = r['log_focal_moge']
    has_dp2 = all(v in dp2 for v in co.view_id)
    log_f_dp2 = np.array([dp2.get(v, np.nan) for v in co.view_id])
    pooled = np.concatenate([co.enc_cls, co.enc_mean], 1)
    y_f = co.log_f_true
    tr = (co.bucket == 'train') & ((co.view == 'orig') | bool(aug))               # scale-head training views
    tr_cam = (co.bucket == 'train') & ((co.view == 'orig') | bool(cam_aug))     # camera-estimator training views (synthetic zoom supplies focal variation)
    dev = (co.bucket == 'dev') & (co.view == 'orig')
    base_unknown_ar = cd.absrel_rows(co.logD_u, co.gt)
    base_known_ar = cd.absrel_rows(co.logD_k, co.gt)

    def cam_feats(kind):
        if kind == 'B_pooled':
            return pooled, 'direct'
        if kind == 'E_A+D+pooled':
            return np.concatenate([np.stack([co.log_f_u, log_f_dp2], 1), pooled], 1), 'residual'
        raise ValueError(kind)

    def cam_estimate(kind):
        if kind == 'solver':
            return co.log_f_u.copy()
        if kind == 'F_true':
            return y_f.copy()
        X, mode = cam_feats(kind)
        t = y_f - co.log_f_u if mode == 'residual' else y_f
        add = co.log_f_u if mode == 'residual' else 0.0
        est = np.zeros(len(co))
        idx_tr = np.nonzero(tr_cam)[0]
        for a, b in heads.group_folds(co.group[idx_tr], 5):
            m = heads.Ridge(folds=3).fit(X[idx_tr[a]], t[idx_tr[a]], co.group[idx_tr[a]])
            est[idx_tr[b]] = m.predict(X[idx_tr[b]])
        m = heads.Ridge().fit(X[tr_cam], t[tr_cam], co.group[tr_cam])
        rest = ~tr_cam
        est[rest] = m.predict(X[rest])
        return est + add

    cams = ['solver', 'B_pooled'] + (['E_A+D+pooled'] if has_dp2 else []) + ['F_true']
    rows = []
    allpred = {}
    for cam in cams:
        lf = cam_estimate(cam)
        logD = co.logD_u if cam == 'solver' else co.logD_at_focal(lf)       # 'solver' = the foundation's own joint focal/shift solve (exact)
        ystar = cd.oracle_log_scale(logD, co.gt)
        ok = np.isfinite(ystar)
        G = S.geometry_features(co, log_f=lf, known=False)
        base_ar = cd.absrel_rows(logD, co.gt)
        orc_ar = cd.absrel_rows(logD, co.gt, np.where(ok, ystar, 0))
        trm = tr & ok
        ylo, yhi = np.percentile(ystar[trm], [0.5, 99.5])
        rng = np.random.default_rng(0)
        gtr = np.unique(co.group[trm])
        vg = set(rng.choice(gtr, max(2, int(0.15 * len(gtr))), replace=False))
        va = trm & np.isin(co.group, list(vg))
        trf = trm & ~va
        Zg = torch.from_numpy(S.standardise(G[trf], G)[1].astype(np.float32))
        Zp = torch.from_numpy(((pooled - pooled[trf].mean(0)) / (pooled[trf].std(0) + 1e-6)).astype(np.float32))
        TlogD, Tgt, Ty = torch.from_numpy(logD), torch.from_numpy(co.gt), torch.from_numpy(np.where(ok, ystar, 0).astype(np.float32))
        variants = {'no_scale': np.zeros(len(co)), 'train_constant': np.full(len(co), np.clip(np.mean(ystar[trm]), ylo, yhi))}
        for hk in head_kinds:
            ps = []
            for sd in range(seeds):
                if hk == 'mlp_GP':
                    make, vis = (lambda: S.GlobalHead(G.shape[1], pooled.shape[1])), Zp
                elif hk == 'mlp_G':
                    make, vis = (lambda: S.GlobalHead(G.shape[1], 0)), None
                model, hist = S.fit_head(make, Zg, vis, None, TlogD, Tgt, Ty, np.nonzero(trf)[0], np.nonzero(va)[0], seed=sd)
                ps.append(np.clip(S.predict(model, Zg, vis, None, np.arange(len(co))), ylo, yhi))
            variants[f'{hk}_seedmean'] = np.mean(ps, 0)
        for vn, yh in variants.items():
            ar = cd.absrel_rows(logD, co.gt, yh)
            comp, per = cd.per_domain_composite(ar[dev], co.domain[dev])
            comp_u, per_u = cd.per_domain_composite(base_unknown_ar[dev], co.domain[dev])
            comp_k, _ = cd.per_domain_composite(base_known_ar[dev], co.domain[dev])
            comp_o, _ = cd.per_domain_composite(orc_ar[dev], co.domain[dev])
            pt, lo, hi = boot_rel(base_unknown_ar[dev], ar[dev], co.domain[dev], co.group[dev], n=1000)
            ho = dev & co.heldout_camera
            rows.append({'camera': cam, 'scale': vn, 'composite_absrel': comp, 'rel_vs_unknown_baseline': comp / comp_u - 1, 'ci_vs_unknown_baseline': [pt, lo, hi],
                         'composite_known_baseline': comp_k, 'composite_unknown_baseline': comp_u, 'composite_oracle_scalar_on_this_base': comp_o,
                         'worst_domain_rel_vs_unknown': max(per[d] / per_u[d] - 1 for d in per),
                         'heldout_camera_rel': float(ar[ho].mean() / base_unknown_ar[ho].mean() - 1) if ho.any() else None, 'n_heldout': int(ho.sum()),
                         'corr_with_oracle': heads.corr(yh[dev & ok], ystar[dev & ok]), 'rmse_logf': float(np.sqrt(np.mean((lf[dev] - y_f[dev]) ** 2))),
                         **{f'absrel_{d}': v for d, v in per.items()}})
            allpred[f'{cam}|{vn}'] = yh
        allpred[f'{cam}|logf'] = lf
    df = pd.DataFrame(rows)
    df.to_csv(out / 'pipeline_results.csv', index=False)
    np.savez_compressed(out / 'predictions.npz', view_id=co.view_id, **allpred)
    C.save_json(out / 'config.json', {'foundation': fname, 'seeds': seeds, 'aug': aug, 'cam_aug': cam_aug, 'heads': head_kinds, 'cams': cams, 'n_train': int(tr.sum()), 'n_dev': int(dev.sum())})
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(df[['camera', 'scale', 'composite_absrel', 'rel_vs_unknown_baseline', 'ci_vs_unknown_baseline', 'composite_known_baseline', 'worst_domain_rel_vs_unknown', 'heldout_camera_rel', 'rmse_logf']].round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
