"""V609 (Gate F): optional spatial residual D = D0 exp(delta + C(u)) on cached evidence (4x6 regional grid, cell-mean-centred C, identity init).

Usage: v609_spatial.py FOUNDATION [regime=U] [seeds=3] [lam=1.0] [tag=V609]
Compares global-only (delta from the same head family) with global + regional offsets, both trained with the pixel AbsRel loss; reports raw AbsRel,
median-aligned AbsRel (geometry/shape effect), residual magnitudes. Dev originals only. Offsets are deployable (no GT mask at inference).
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
    regime, seeds, lam, tag = o.get('regime', 'U'), int(o.get('seeds', 3)), float(o.get('lam', 1.0)), o.get('tag', 'V609')
    out = C.CAMPAIGN / 'experiments' / f'{tag}_spatial_{fname}_{regime}'
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    co = cd.Cohort(fname, views=('orig', 'crop'), buckets=('train', 'dev'))
    logD = co.logD_u if regime == 'U' else co.logD_k
    ystar = cd.oracle_log_scale(logD, co.gt)
    ok = np.isfinite(ystar)
    G = S.geometry_features(co, log_f=(co.log_f_true if regime == 'K' else None), known=regime == 'K')
    pooled = np.concatenate([co.enc_cls, co.enc_mean], 1)
    aug = int(o.get('aug', 0))
    tr_all = (co.bucket == 'train') & ok & ((co.view == 'orig') | bool(aug))
    dev = (co.bucket == 'dev') & (co.view == 'orig') & ok
    rng = np.random.default_rng(0)
    gtr = np.unique(co.group[tr_all])
    vg = set(rng.choice(gtr, max(2, int(0.15 * len(gtr))), replace=False))
    va = tr_all & np.isin(co.group, list(vg)); tr = tr_all & ~va
    Zg = torch.from_numpy(S.standardise(G[tr], G)[1].astype(np.float32))
    Zp = torch.from_numpy(((pooled - pooled[tr].mean(0)) / (pooled[tr].std(0) + 1e-6)).astype(np.float32))
    Tok = torch.from_numpy(co.enc_grid.astype(np.float32))
    TlogD, Tgt = torch.from_numpy(logD), torch.from_numpy(co.gt)
    Wint = S.grid_interp_matrix(torch.from_numpy(np.nan_to_num(co.yx, nan=0.5)), 4, 6)
    base_ar = cd.absrel_rows(logD, co.gt)

    def run(mode, seed):
        torch.manual_seed(seed)
        m = S.SpatialHead(G.shape[1], pooled.shape[1], co.enc_grid.shape[2], 24)
        if mode == 'global_only':
            for p in list(m.tok.parameters()) + list(m.geo.parameters()) + [m.pos] + list(m.off.parameters()):
                p.requires_grad = False
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 120)
        g = torch.Generator().manual_seed(seed)

        def fwd(idx):
            y, c = m(Zg[idx], Zp[idx], Tok[idx])
            cu = (Wint[idx] * c[:, None, :]).sum(-1)
            return y, c, cu

        def loss(idx):
            y, c, cu = fwd(idx)
            return S.pixel_loss(TlogD[idx] + cu, Tgt[idx], y) + lam * 0.1 * (c ** 2).mean(), y, c

        best, st, bad, tri, vai = 1e9, None, 0, torch.as_tensor(np.nonzero(tr)[0]), torch.as_tensor(np.nonzero(va)[0])
        for ep in range(120):
            m.train()
            perm = tri[torch.randperm(len(tri), generator=g)]
            for i in range(0, len(perm), 64):
                l, _, _ = loss(perm[i:i + 64])
                opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
            sched.step(); m.eval()
            with torch.no_grad():
                vl = float(loss(vai)[0])
            if vl < best - 1e-5:
                best, bad, st = vl, 0, {k: v.clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
                if bad >= 20:
                    break
        m.load_state_dict(st); m.eval()
        with torch.no_grad():
            y, c, cu = fwd(torch.arange(len(co)))
        return y.numpy(), c.numpy(), cu.numpy()

    rows = []
    store = {}
    for mode in ('global_only', 'global+spatial'):
        ys, cs_, cus = zip(*[run(mode, sd) for sd in range(seeds)])
        for sd in range(seeds + 1):
            y = np.mean(ys, 0) if sd == seeds else ys[sd]
            cu = np.mean(cus, 0) if sd == seeds else cus[sd]
            c = np.mean(cs_, 0) if sd == seeds else cs_[sd]
            L = logD + cu
            ar = cd.absrel_rows(L, co.gt, y)
            y_or = cd.oracle_log_scale(L, co.gt)
            al = cd.absrel_rows(L, co.gt, np.where(np.isfinite(y_or), y_or, 0))       # oracle-scale AbsRel after the spatial term: geometry/shape effect
            al0 = cd.absrel_rows(logD, co.gt, np.where(ok, ystar, 0))
            comp, per = cd.per_domain_composite(ar[dev], co.domain[dev])
            comp0, per0 = cd.per_domain_composite(base_ar[dev], co.domain[dev])
            compa, _ = cd.per_domain_composite(al[dev], co.domain[dev])
            compa0, _ = cd.per_domain_composite(al0[dev], co.domain[dev])
            name = f'{mode}/' + ('seedmean' if sd == seeds else f'seed{sd}')
            rows.append({'model': name, 'composite_absrel': comp, 'rel_vs_baseline': comp / comp0 - 1, 'worst_domain_rel': max(per[d] / per0[d] - 1 for d in per),
                         'oracle_scale_absrel_after_C': compa, 'oracle_scale_absrel_before_C': compa0, 'shape_rel_change': compa / compa0 - 1,
                         'mean_abs_cell_offset': float(np.abs(c[dev]).mean()), 'mean_abs_pixel_offset': float(np.nanmean(np.abs(cu[dev][:, :]))),
                         'corr_with_oracle_global': heads.corr(y[dev], ystar[dev])})
            store[name] = ar
    df = pd.DataFrame(rows)
    for i, r in df.iterrows():
        pt, lo, hi = boot_rel(base_ar[dev], store[r['model']][dev], co.domain[dev], co.group[dev], n=600)
        df.at[i, 'ci_lo'], df.at[i, 'ci_hi'] = lo, hi
    pt, lo, hi = boot_rel(store['global_only/seedmean'][dev], store['global+spatial/seedmean'][dev], co.domain[dev], co.group[dev], n=1000)
    df['spatial_vs_global_only_seedmean'] = [[pt, lo, hi] if r == 'global+spatial/seedmean' else None for r in df.model]
    df.to_csv(out / 'spatial_results.csv', index=False)
    C.save_json(out / 'config.json', {'foundation': fname, 'regime': regime, 'seeds': seeds, 'lam': lam, 'grid': [4, 6], 'centering': 'cell-mean zero', 'max_offset': 0.25})
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(df.round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
