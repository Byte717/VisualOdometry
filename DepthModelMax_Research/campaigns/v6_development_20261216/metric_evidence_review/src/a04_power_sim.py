"""A04: power of the proposed pilot protocol on ARKitScenes (the best-sampled family), by injecting a SYNTHETIC cue into REAL per-view oracle scales.

This is a power/size study of the *analysis*, not evidence about any model. Real inputs: per-view y* (oracle log scale), absrel_oracle_scale (shape floor), scene group
(ARKit visit) from V6S2-03 per_view.csv. Per-view AbsRel after applying a log correction y is modelled as  floor_i + b |y - y*_i|  (b fitted in A01, r2 ~ 0.86).
Baseline = identity (U regime). A synthetic cue c = rho * z(y*) + sqrt(1-rho^2) * eps with partial correlation rho to y* (eps iid N(0,1), no cluster structure unless 'cluster_noise' > 0)
is fitted by group-held-out 5-fold CV (beta, centred cue). Output: mean relative AbsRel change, and the probability that the cluster-robust 95 % CI excludes 0 (power).
A second scenario adds a visit-level shared noise component (corr of the cue error within a visit) to show the loss of power from correlated evidence.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAMP = HERE.parents[1]
OUT = HERE.parent / 'data'


def main():
    pv = pd.read_csv(CAMP / 'session2/experiments/V6S2-03_zeroshot_arkitscenes+tum/per_view.csv')
    fit = pd.read_csv(OUT / 'a01_absrel_vs_abslogerr.csv')
    rows = []
    rng = np.random.default_rng(0)
    for f in ('A.vitb', 'A.vitl', 'foundationgeo'):
        g = pv[(pv.foundation == f) & (pv.regime == 'U') & (pv.family == 'arkit_ipad')].reset_index(drop=True)
        b = float(fit[(fit.foundation == f) & (fit.regime == 'U')].b_absrel_per_abs_logerr.iloc[0])
        ys, floor = g.ystar.values, g.absrel_oracle_scale.values
        gid = pd.factorize(g.group)[0]
        G = gid.max() + 1
        base = floor + b * np.abs(ys)
        zy = (ys - ys.mean()) / ys.std()
        for shared in (0.0, 0.5):
            for rho in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                wins, gains = 0, []
                for rep in range(200):
                    eps = rng.standard_normal(len(g))
                    if shared > 0:                   # visit-level shared error component
                        eps = np.sqrt(1 - shared) * eps + np.sqrt(shared) * rng.standard_normal(G)[gid]
                    c = rho * zy + np.sqrt(1 - rho ** 2) * eps
                    folds = rng.permutation(G) % 5
                    y = np.zeros(len(g))
                    for k in range(5):
                        te, tr = folds[gid] == k, folds[gid] != k
                        cm = c[tr].mean()
                        beta = ((ys[tr]) * (c[tr] - cm)).sum() / ((c[tr] - cm) ** 2).sum()
                        y[te] = beta * (c[te] - cm)
                    after = floor + b * np.abs(y - ys)
                    d = after - base
                    # cluster-robust CI of mean(d)/mean(base)
                    num = np.bincount(gid, d, G)
                    den = np.bincount(gid, base, G)
                    r = num.sum() / den.sum()
                    resid = num - r * den
                    se = np.sqrt((G / (G - 1)) * (resid ** 2).sum()) / den.sum()
                    gains.append(r)
                    wins += (r + 1.96 * se) < 0
                rows.append(dict(foundation=f, family='arkit_ipad', regime='U', shared_cue_error_within_visit=shared, rho_cue_ystar=rho,
                                 mean_rel_change=float(np.mean(gains)), power_ci_excludes_0=wins / 200, n_views=len(g), n_groups=int(G), b=b))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / 'a04_power_sim_arkit.csv', index=False)
    pd.set_option('display.width', 200)
    print(R.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
