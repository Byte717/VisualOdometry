"""V616: does complementary evidence from a second foundation help the V6 scale head? Foundations A (A.vitl) and B (foundationgeo) on the SAME views/pixels.
Variants (unknown camera, dev originals, MLP recipe of V604, 3 seeds, no crop views):
  own          : base A, features of A only (= V604)
  own+other    : base A, features of A plus deployable statistics of B (focal, shift, scale, whole-map log-depth quantiles, pooled tokens)
  ens_raw      : base exp((logD_A + logD_B)/2), no learning
  ens+both     : base ensemble, head on features of both (pooled tokens of both)
Comparisons against A's, B's and the ensemble's own unmodified AbsRel. Usage: v616_complement_head.py"""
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
    A, B = argv[1] if argc > 1 else 'A.vitl', argv[2] if argc > 2 else 'foundationgeo'
    ca, cb = cd.Cohort(A, views=('orig',), buckets=('train', 'dev')), cd.Cohort(B, views=('orig',), buckets=('train', 'dev'))
    ia = {v: i for i, v in enumerate(ca.view_id)}
    xb = np.array([{v: i for i, v in enumerate(cb.view_id)}[v] for v in ca.view_id])
    cb = cb.select(xb)
    assert (ca.view_id == cb.view_id).all()
    Ga, Gb = S.geometry_features(ca), S.geometry_features(cb)
    Pa, Pb = np.concatenate([ca.enc_cls, ca.enc_mean], 1), np.concatenate([cb.enc_cls, cb.enc_mean], 1)
    variants = {
        'own': (ca.logD_u, Ga, Pa),
        'own+other': (ca.logD_u, np.concatenate([Ga, Gb], 1), np.concatenate([Pa, Pb], 1)),
        'other_own': (cb.logD_u, Gb, Pb),
        'ens': (0.5 * (ca.logD_u + cb.logD_u), np.concatenate([Ga, Gb], 1), np.concatenate([Pa, Pb], 1)),
    }
    dev = (ca.bucket == 'dev')
    base = {k: cd.absrel_rows(v[0], ca.gt) for k, v in variants.items()}
    rows = []
    for name, (logD, G, P) in variants.items():
        ystar = cd.oracle_log_scale(logD, ca.gt)
        ok = np.isfinite(ystar)
        tr_all = (ca.bucket == 'train') & ok
        ev = dev & ok
        rng = np.random.default_rng(0)
        gtr = np.unique(ca.group[tr_all])
        vg = set(rng.choice(gtr, max(2, int(0.15 * len(gtr))), replace=False))
        va = tr_all & np.isin(ca.group, list(vg)); tr = tr_all & ~va
        Zg = torch.from_numpy(S.standardise(G[tr], G)[1].astype(np.float32))
        Zp = torch.from_numpy(((P - P[tr].mean(0)) / (P[tr].std(0) + 1e-6)).astype(np.float32))
        TlogD, Tgt, Ty = torch.from_numpy(logD), torch.from_numpy(ca.gt), torch.from_numpy(np.where(ok, ystar, 0).astype(np.float32))
        lo, hi = np.percentile(ystar[tr_all], [0.5, 99.5])
        ps = []
        for sd in range(3):
            m, _ = S.fit_head(lambda: S.GlobalHead(G.shape[1], P.shape[1]), Zg, Zp, None, TlogD, Tgt, Ty, np.nonzero(tr)[0], np.nonzero(va)[0], seed=sd)
            ps.append(np.clip(S.predict(m, Zg, Zp, None, np.arange(len(ca))), lo, hi))
        yh = np.mean(ps, 0)
        ar = cd.absrel_rows(logD, ca.gt, yh)
        comp, per = cd.per_domain_composite(ar[ev], ca.domain[ev])
        row = {'variant': f'{name}+V6head', 'composite_absrel': comp, 'own_unmodified_base': cd.per_domain_composite(base[name][ev], ca.domain[ev])[0],
               'corr_with_oracle': float(np.corrcoef(yh[ev], ystar[ev])[0, 1])}
        for k in base:
            row[f'rel_vs_unmodified_{k}'] = comp / cd.per_domain_composite(base[k][ev], ca.domain[ev])[0] - 1
        pt, l, h = boot_rel(base[name][ev], ar[ev], ca.domain[ev], ca.group[ev], n=800)
        row['ci_vs_own_base'] = [pt, l, h]
        rows.append(row)
        print(row, flush=True)
    # unmodified ensemble
    comp_e = cd.per_domain_composite(base['ens'][dev], ca.domain[dev])[0]
    df = pd.DataFrame(rows)
    df['unmodified_ensemble'] = comp_e
    out = C.CAMPAIGN / 'experiments' / 'V616_complement_head'
    out.mkdir(exist_ok=True)
    df.to_csv(out / f'complement_{A}_{B}.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(df.round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
