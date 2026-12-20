"""V612: ONE-SHOT confirmation GATE (never used for ranking or tuning). The recipe (MLP on geometry + pooled tokens, pixel AbsRel loss, originals only, 3 seeds,
hyper-parameters fixed in V604) is trained on the train bucket exactly as in V604 and scored once on the confirm bucket (original views). Reports whether the
dev finding (improvement over the unmodified foundation and over a constant) is reproduced on independent scene groups. Usage: v612_confirm_gate.py FOUNDATION..."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argc, *argv):
    import numpy as np
    import pandas as pd
    import torch
    from depthModelMax.v6 import campaign as C, cachedata as cd, scale as S
    from v604_scale import boot_rel
    torch.set_num_threads(4)
    out = C.CAMPAIGN / 'experiments' / 'V612_confirm_gate'
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for fname in argv[1:argc]:
        co = cd.Cohort(fname, views=('orig',), buckets=('train', 'dev', 'confirm'))
        for regime in ('U', 'K'):
            logD = co.logD_u if regime == 'U' else co.logD_k
            ystar = cd.oracle_log_scale(logD, co.gt)
            ok = np.isfinite(ystar)
            G = S.geometry_features(co, log_f=(co.log_f_true if regime == 'K' else None), known=regime == 'K')
            pooled = np.concatenate([co.enc_cls, co.enc_mean], 1)
            tr_all = (co.bucket == 'train') & ok
            ev = (co.bucket == 'confirm') & ok
            rng = np.random.default_rng(0)
            gtr = np.unique(co.group[tr_all])
            vg = set(rng.choice(gtr, max(2, int(0.15 * len(gtr))), replace=False))
            va = tr_all & np.isin(co.group, list(vg)); tr = tr_all & ~va
            Zg = torch.from_numpy(S.standardise(G[tr], G)[1].astype(np.float32))
            Zp = torch.from_numpy(((pooled - pooled[tr].mean(0)) / (pooled[tr].std(0) + 1e-6)).astype(np.float32))
            TlogD, Tgt, Ty = torch.from_numpy(logD), torch.from_numpy(co.gt), torch.from_numpy(np.where(ok, ystar, 0).astype(np.float32))
            ylo, yhi = np.percentile(ystar[tr_all], [0.5, 99.5])
            ps = []
            for sd in range(3):
                m, _ = S.fit_head(lambda: S.GlobalHead(G.shape[1], pooled.shape[1]), Zg, Zp, None, TlogD, Tgt, Ty, np.nonzero(tr)[0], np.nonzero(va)[0], seed=sd)
                ps.append(np.clip(S.predict(m, Zg, Zp, None, np.arange(len(co))), ylo, yhi))
            yh = np.mean(ps, 0)
            cs = np.linspace(-0.4, 0.6, 201)
            c = cs[int(np.argmin([np.nanmean(cd.absrel_rows(logD[tr_all], co.gt[tr_all], v)) for v in cs]))]
            base = cd.absrel_rows(logD, co.gt)
            ar = cd.absrel_rows(logD, co.gt, yh)
            arc = cd.absrel_rows(logD, co.gt, c)
            orc = cd.absrel_rows(logD, co.gt, np.where(ok, ystar, 0))
            comp0, per0 = cd.per_domain_composite(base[ev], co.domain[ev])
            comp, per = cd.per_domain_composite(ar[ev], co.domain[ev])
            compc, _ = cd.per_domain_composite(arc[ev], co.domain[ev])
            compo, _ = cd.per_domain_composite(orc[ev], co.domain[ev])
            pt, lo, hi = boot_rel(base[ev], ar[ev], co.domain[ev], co.group[ev], n=1000)
            pc = boot_rel(arc[ev], ar[ev], co.domain[ev], co.group[ev], n=1000)
            rows.append({'foundation': fname, 'regime': regime, 'n_confirm_views': int(ev.sum()), 'n_confirm_groups': int(len(np.unique(co.group[ev]))), 'baseline': comp0,
                         'model': comp, 'train_constant': compc, 'oracle_scalar': compo, 'rel_vs_baseline': comp / comp0 - 1, 'ci_vs_baseline': [pt, lo, hi],
                         'rel_vs_constant': comp / compc - 1, 'ci_vs_constant': list(pc), 'worst_domain_rel': max(per[d] / per0[d] - 1 for d in per),
                         **{f'rel_{d}': per[d] / per0[d] - 1 for d in per}, 'corr_with_oracle': float(np.corrcoef(yh[ev], ystar[ev])[0, 1])})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / 'confirm_gate.csv', index=False)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
