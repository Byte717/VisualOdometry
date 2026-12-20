"""Controls for the LOFO-5 comparison on identical views (train+dev of each adequate family): T0 (ViT-B), T1 (session-2 ERM head, 3-seed mean), fold-constant,
untrained ViT-L, FoundationGeo and their geometric-mean ensemble, relative to ViT-B T0. Regimes U and K. Writes tables/controls_lofo.json."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import s4analysis as A
from depthModelMax.v6 import cachedata as cd, robust as R, s2cohort as S2


def main(argc, *argv):
    co = A.cohort()
    vid = co.view_id
    out = {}
    others = {}
    for f in ('A.vitl', 'foundationgeo'):
        c2 = S2.Cohort2(f, views=('orig',), buckets=('train', 'dev'), load_tokens=False)
        assert (c2.view_id == vid).all()
        others[f] = c2
    for reg in ('U', 'K'):
        L = co.logD_u if reg == 'U' else co.logD_k
        base = cd.absrel_rows(L, co.gt)
        t1 = A.t1_logD(vid, reg)
        ar_t1 = cd.absrel_rows(L, co.gt, np.where(np.isfinite(t1), t1, 0))
        Ll = (others['A.vitl'].logD_u if reg == 'U' else others['A.vitl'].logD_k)
        Lf = (others['foundationgeo'].logD_u if reg == 'U' else others['foundationgeo'].logD_k)
        ens = 0.5 * (Ll + Lf)
        ar_l, ar_f, ar_e = cd.absrel_rows(Ll, co.gt), cd.absrel_rows(Lf, co.gt), cd.absrel_rows(ens, co.gt)
        rel = {}
        for fam in A.ADEQUATE:
            m = (co.family == fam) & np.isfinite(base)
            fit = (co.bucket == 'train') & (co.family != fam)
            c = A.best_constant(fit, reg)
            ar_c = cd.absrel_rows(L, co.gt, c)
            rel[fam] = {'n_views': int(m.sum()), 'n_groups': int(len(set(co.gkey[m]))), 'T0_absrel': float(np.nanmean(base[m])), 'const': c,
                        'const_rel': float(np.nanmean(ar_c[m]) / np.nanmean(base[m]) - 1), 'T1_rel': float(np.nanmean(ar_t1[m]) / np.nanmean(base[m]) - 1),
                        'vitl_rel': float(np.nanmean(ar_l[m]) / np.nanmean(base[m]) - 1), 'fg_rel': float(np.nanmean(ar_f[m]) / np.nanmean(base[m]) - 1),
                        'ens_rel': float(np.nanmean(ar_e[m]) / np.nanmean(base[m]) - 1), 'vitl_absrel': float(np.nanmean(ar_l[m])), 'fg_absrel': float(np.nanmean(ar_f[m])), 'ens_absrel': float(np.nanmean(ar_e[m]))}
        agg = {k: float(np.exp(np.mean([np.log1p(rel[f][k]) for f in A.ADEQUATE])) - 1) for k in ('const_rel', 'T1_rel', 'vitl_rel', 'fg_rel', 'ens_rel')}
        agg['T0_composite_absrel'] = float(np.exp(np.mean([np.log(rel[f]['T0_absrel']) for f in A.ADEQUATE])))
        agg['ens_composite_absrel'] = float(np.exp(np.mean([np.log(rel[f]['ens_absrel']) for f in A.ADEQUATE])))
        out[reg] = {'families': rel, 'aggregate_geomean': agg}
    (A.S4 / 'tables').mkdir(exist_ok=True)
    (A.S4 / 'tables' / 'controls_lofo.json').write_text(json.dumps(out, indent=1))
    for reg in out:
        print(reg, json.dumps(out[reg]['aggregate_geomean']))
        for f, r in out[reg]['families'].items():
            print('  ', f, {k: round(v, 3) for k, v in r.items() if k.endswith('rel') or k == 'T0_absrel'})
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
