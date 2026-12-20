"""V615: do two foundations make complementary metric errors? Same dev views and the same sampled pixels (pixel choice depends only on the view id).
Tests (dev originals): correlation of the oracle log-scales y*, correlation of pixel log-residuals, and AbsRel of the geometric-mean ensemble
exp((logD_a + logD_b)/2) against each member, raw and after each member's own V6 head (predictions from V604)."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))


def main(argc, *argv):
    import itertools
    import numpy as np
    import pandas as pd
    from depthModelMax.v6 import campaign as C, cachedata as cd
    E = C.CAMPAIGN / 'experiments'
    cos = {f: cd.Cohort(f, views=('orig',), buckets=('dev',)) for f in ('A.vitb', 'A.vitl', 'foundationgeo', 'depthpro2-l')}
    ref = cos['A.vitl']
    rows = []
    for a, b in itertools.combinations(cos, 2):
        ca, cb = cos[a], cos[b]
        common = [v for v in ref.view_id if v in set(ca.view_id) and v in set(cb.view_id)]
        ia = {v: i for i, v in enumerate(ca.view_id)}; ib = {v: i for i, v in enumerate(cb.view_id)}
        xa = np.array([ia[v] for v in common]); xb = np.array([ib[v] for v in common])
        assert np.allclose(np.nan_to_num(ca.gt[xa]), np.nan_to_num(cb.gt[xb]))
        gt = ca.gt[xa]
        dom = ca.domain[xa]
        res = {}
        for cam, key in (('unknown', 'logD_u'),):
            la, lb = getattr(ca, key)[xa], getattr(cb, key)[xb]
            ens = 0.5 * (la + lb)
            ya, yb, ye = cd.oracle_log_scale(la, gt), cd.oracle_log_scale(lb, gt), cd.oracle_log_scale(ens, gt)
            ra, rb = np.nanmean(np.log(gt) - la, 1), np.nanmean(np.log(gt) - lb, 1)
            ok = np.isfinite(ya) & np.isfinite(yb)
            def comp(l, y=0.0):
                ar = cd.absrel_rows(l, gt, y)
                return cd.per_domain_composite(ar, dom)[0]
            aa, ab, ae = comp(la), comp(lb), comp(ens)
            # pixel residual correlation after removing each view's median (shape complementarity)
            sh_a = np.log(gt) - la; sh_b = np.log(gt) - lb
            sh_a = sh_a - np.nanmedian(sh_a, 1, keepdims=True); sh_b = sh_b - np.nanmedian(sh_b, 1, keepdims=True)
            m = np.isfinite(sh_a) & np.isfinite(sh_b)
            rows.append({'A': a, 'B': b, 'n_views': len(common), 'corr_oracle_logscale': float(np.corrcoef(ya[ok], yb[ok])[0, 1]), 'corr_pixel_shape_residual': float(np.corrcoef(sh_a[m], sh_b[m])[0, 1]),
                         'absrel_A': aa, 'absrel_B': ab, 'absrel_geo_mean_ensemble': ae, 'ensemble_vs_best_member': ae / min(aa, ab) - 1,
                         'oracle_scalar_A': comp(la, np.where(np.isfinite(ya), ya, 0)), 'oracle_scalar_B': comp(lb, np.where(np.isfinite(yb), yb, 0)), 'oracle_scalar_ensemble': comp(ens, np.where(np.isfinite(ye), ye, 0))})
    df = pd.DataFrame(rows)
    out = E / 'V615_complementarity'
    out.mkdir(exist_ok=True)
    df.to_csv(out / 'complementarity.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(df.round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
