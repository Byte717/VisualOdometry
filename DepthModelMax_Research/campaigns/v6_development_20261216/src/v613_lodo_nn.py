"""V613: leave-one-domain-out transfer of the V6 scale head (MLP on geometry + pooled tokens, same recipe as V604, 2 seeds) for each foundation.
Held-out units: dataset (av2 | sunrgbd) and each SUN sensor. The model is trained on train-bucket views of the other domains only and scored on the dev originals of the
held-out domain. Reported against the foundation baseline and the train-constant. Usage: v613_lodo_nn.py FOUNDATION..."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))


def main(argc, *argv):
    import numpy as np
    import pandas as pd
    import torch
    from depthModelMax.v6 import campaign as C, cachedata as cd, scale as S
    torch.set_num_threads(4)
    out = C.CAMPAIGN / 'experiments' / 'V613_lodo_nn'
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for fname in argv[1:argc]:
        co = cd.Cohort(fname, views=('orig',), buckets=('train', 'dev'))
        for regime in ('U', 'K'):
            logD = co.logD_u if regime == 'U' else co.logD_k
            ystar = cd.oracle_log_scale(logD, co.gt)
            ok = np.isfinite(ystar)
            G = S.geometry_features(co, log_f=(co.log_f_true if regime == 'K' else None), known=regime == 'K')
            pooled = np.concatenate([co.enc_cls, co.enc_mean], 1)
            base = cd.absrel_rows(logD, co.gt)
            TlogD, Tgt, Ty = torch.from_numpy(logD), torch.from_numpy(co.gt), torch.from_numpy(np.where(ok, ystar, 0).astype(np.float32))
            for held, hm in [('av2', co.domain == 'av2'), ('sunrgbd(all sensors)', co.dataset == 'sunrgbd')] + [(d, co.domain == d) for d in np.unique(co.domain) if d.startswith('sun_')]:
                tr_all = (co.bucket == 'train') & ok & ~hm
                ev = (co.bucket == 'dev') & ok & hm
                if ev.sum() < 10 or tr_all.sum() < 50:
                    continue
                rng = np.random.default_rng(0)
                gtr = np.unique(co.group[tr_all])
                vg = set(rng.choice(gtr, max(2, int(0.15 * len(gtr))), replace=False))
                va = tr_all & np.isin(co.group, list(vg)); tr = tr_all & ~va
                Zg = torch.from_numpy(S.standardise(G[tr], G)[1].astype(np.float32))
                Zp = torch.from_numpy(((pooled - pooled[tr].mean(0)) / (pooled[tr].std(0) + 1e-6)).astype(np.float32))
                lo, hi = np.percentile(ystar[tr_all], [0.5, 99.5])
                ps = []
                for sd in range(2):
                    m, _ = S.fit_head(lambda: S.GlobalHead(G.shape[1], pooled.shape[1]), Zg, Zp, None, TlogD, Tgt, Ty, np.nonzero(tr)[0], np.nonzero(va)[0], seed=sd)
                    ps.append(np.clip(S.predict(m, Zg, Zp, None, np.arange(len(co))), lo, hi))
                yh = np.mean(ps, 0)
                cs = np.linspace(-0.4, 0.6, 201)
                c = cs[int(np.argmin([np.nanmean(cd.absrel_rows(logD[tr_all], co.gt[tr_all], v)) for v in cs]))]
                ar, arc = cd.absrel_rows(logD, co.gt, yh), cd.absrel_rows(logD, co.gt, c)
                rows.append({'foundation': fname, 'regime': regime, 'held_out': held, 'n_dev': int(ev.sum()), 'n_dev_groups': int(len(np.unique(co.group[ev]))), 'baseline': float(base[ev].mean()),
                             'model': float(ar[ev].mean()), 'train_constant': float(arc[ev].mean()), 'rel_vs_baseline': float(ar[ev].mean() / base[ev].mean() - 1),
                             'rel_constant_vs_baseline': float(arc[ev].mean() / base[ev].mean() - 1), 'corr_with_oracle': float(np.corrcoef(yh[ev], ystar[ev])[0, 1])})
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / 'lodo_nn.csv', index=False)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
