"""A02: ceiling of any improved camera (focal) cue, per family, from saved per-view tables (CPU only, read-only).

For each (foundation, family): AbsRel with the solver focal (unknown intrinsics, U) vs with the true focal (known intrinsics, K) -> the most an
independent focal estimate can recover through the camera pathway; sd and variance share of e_cam = y*_U - y*_K inside y*_U.
Sources: session2/experiments/V6S2-03_zeroshot_arkitscenes+tum/per_view.csv (ARKit, TUM; train+dev; both regimes), and
independent_theory_review/data/r01_camera_error_per_view_*.csv (AV2 + SUN RGB-D dev views; columns unknown/known = y*_U/y*_K, dlogf = log f_u - log f_true).
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAMP = HERE.parents[1]
OUT = HERE.parent / 'data'


def main():
    pv = pd.read_csv(CAMP / 'session2/experiments/V6S2-03_zeroshot_arkitscenes+tum/per_view.csv')
    rows = []
    for f, g in pv.groupby('foundation'):
        u = g[g.regime == 'U'].set_index('view_id')
        k = g[g.regime == 'K'].set_index('view_id')
        common = u.index.intersection(k.index)
        u, k = u.loc[common], k.loc[common]
        for fam in sorted(u.family.unique()):
            m = (u.family == fam).values
            ecam = (u.ystar - k.ystar)[m]
            rows.append(dict(foundation=f, family=fam, source='V6S2-03 (train+dev)', n=int(m.sum()), n_groups=int(u.group[m].nunique()),
                             absrel_U=u.absrel_base[m].mean(), absrel_K=k.absrel_base[m].mean(),
                             camera_ceiling_rel_gain=1 - k.absrel_base[m].mean() / u.absrel_base[m].mean(),
                             sd_ystar_U=u.ystar[m].std(), sd_ystar_K=k.ystar[m].std(), sd_ecam=ecam.std(), rms_ecam=float(np.sqrt((ecam ** 2).mean())),
                             var_share_ecam_cov=float(np.cov(ecam, u.ystar[m])[0, 1] / u.ystar[m].var()),
                             sd_dlogf=np.nan, slope_ecam_on_dlogf=np.nan))
    for f in ('A.vitb', 'A.vitl', 'foundationgeo'):
        d = pd.read_csv(CAMP / f'independent_theory_review/data/r01_camera_error_per_view_{f}.csv')
        for dom, g in d.groupby('domain'):
            sl = np.polyfit(g.dlogf, g.e_cam, 1)[0] if g.dlogf.std() > 0 else np.nan
            rows.append(dict(foundation=f, family=dom, source='review r01 (dev, AV2+SUN)', n=len(g), n_groups=np.nan, absrel_U=np.nan, absrel_K=np.nan,
                             camera_ceiling_rel_gain=np.nan, sd_ystar_U=g.unknown.std(), sd_ystar_K=g.known.std(), sd_ecam=g.e_cam.std(),
                             rms_ecam=float(np.sqrt((g.e_cam ** 2).mean())), var_share_ecam_cov=float(np.cov(g.e_cam, g.unknown)[0, 1] / g.unknown.var()),
                             sd_dlogf=g.dlogf.std(), slope_ecam_on_dlogf=sl))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / 'a02_camera_ceiling.csv', index=False)
    pd.set_option('display.width', 250)
    print(T.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
