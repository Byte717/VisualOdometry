"""A01: how much metric information is there to find, and how large an effect can a new cue be shown to have?  (CPU only; reads saved per-view tables.)

Inputs (read-only): session2/experiments/V6S2-03_zeroshot_arkitscenes+tum/per_view.csv
  = session-1 V6 heads applied zero-shot to ARKitScenes and TUM (train+dev buckets), columns ystar (oracle log scale), yhat_v6, absrel_*.
Outputs: ../data/a01_*.csv, ../data/a01_summary.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAMP = HERE.parents[1]
OUT = HERE.parent / 'data'
OUT.mkdir(exist_ok=True)
SRC = CAMP / 'session2' / 'experiments' / 'V6S2-03_zeroshot_arkitscenes+tum' / 'per_view.csv'


def icc_oneway(y, g):
    """One-way random-effects ICC(1) with unbalanced groups (Searle). Returns (icc, mean cluster size m0, n_groups)."""
    df = pd.DataFrame({'y': y, 'g': g})
    gm = df.groupby('g').y.agg(['mean', 'size'])
    N, k = len(df), len(gm)
    grand = df.y.mean()
    ssb = float((gm['size'] * (gm['mean'] - grand) ** 2).sum())
    ssw = float(((df.y - df.g.map(gm['mean'])) ** 2).sum())
    msb, msw = ssb / max(k - 1, 1), ssw / max(N - k, 1)
    m0 = (N - (gm['size'] ** 2).sum() / N) / max(k - 1, 1)
    icc = (msb - msw) / (msb + (m0 - 1) * msw)
    return float(icc), float(m0), int(k)


def min_detectable_r(n_eff, alpha=0.05, power=0.8, n_tests=1):
    from scipy.stats import norm
    a = alpha / n_tests
    z = norm.ppf(1 - a / 2) + norm.ppf(power)
    return float(np.tanh(z / np.sqrt(max(n_eff - 3, 1.0))))


def main():
    d = pd.read_csv(SRC)
    d['resid'] = d.ystar - d.yhat_v6
    rows = []
    for (f, reg, fam), g in d.groupby(['foundation', 'regime', 'family']):
        icc_y, m0, k = icc_oneway(g.ystar.values, g.group.values)
        icc_r, _, _ = icc_oneway(g.resid.values, g.group.values)
        n = len(g)
        deff = 1 + (m0 - 1) * max(icc_r, 0.0)
        rows.append(dict(foundation=f, regime=reg, family=fam, n_views=n, n_groups=k, mean_views_per_group=n / k,
                         absrel_base=g.absrel_base.mean(), absrel_oracle_scale=g.absrel_oracle_scale.mean(),
                         scale_headroom_frac=1 - g.absrel_oracle_scale.mean() / g.absrel_base.mean(),
                         mean_ystar=g.ystar.mean(), sd_ystar=g.ystar.std(), sd_resid_after_v6=g.resid.std(),
                         corr_head_oracle=float(np.corrcoef(g.yhat_v6, g.ystar)[0, 1]), icc_ystar_by_group=icc_y, icc_resid_by_group=icc_r,
                         design_effect_resid=deff, n_eff_resid=n / deff,
                         mdr_80pct_power_single_test=min_detectable_r(n / deff),
                         mdr_80pct_power_bonf12=min_detectable_r(n / deff, n_tests=12)))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / 'a01_headroom_by_family.csv', index=False)

    # AbsRel as a function of the residual log-scale error: absrel_v6 ~ floor + b * |yhat - ystar|, floor = oracle-scale AbsRel (shape error)
    fit = []
    for (f, reg), g in d.groupby(['foundation', 'regime']):
        x = np.abs(g.resid.values)
        yv = (g.absrel_v6 - g.absrel_oracle_scale).values
        b = float((x * yv).sum() / (x * x).sum())
        r2 = 1 - ((yv - b * x) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
        # exact relation check for small errors: AbsRel(e^y) - AbsRel(1) ~ |y| when residual shape error is small
        fit.append(dict(foundation=f, regime=reg, b_absrel_per_abs_logerr=b, r2=float(r2), n=len(g)))
    pd.DataFrame(fit).to_csv(OUT / 'a01_absrel_vs_abslogerr.csv', index=False)

    # information -> accuracy map for ARKit (the best-powered family): partial correlation rho_p of a new cue with the residual
    # after the current head => residual sd shrinks by sqrt(1-rho_p^2); expected |residual| ~ 0.798 sd (Gaussian) ; AbsRel gain ~ b * delta E|resid|.
    mp = []
    for f in ('A.vitb', 'A.vitl', 'foundationgeo'):
        g = d[(d.foundation == f) & (d.regime == 'U') & (d.family == 'arkit_ipad')]
        s = g.resid.std()                   # session-1 head residual, zero-shot (includes offset error)
        s_off = g.ystar.std()               # identity (no correction), within-family sd of y*
        b = float(pd.DataFrame(fit).query('foundation==@f and regime=="U"').b_absrel_per_abs_logerr.iloc[0])
        base = g.absrel_base.mean()
        for rho in (0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
            for label, sd0 in (('sd(y*) of identity', s_off),):
                new = sd0 * np.sqrt(1 - rho ** 2)
                gain_abs = b * 0.798 * (sd0 - new)
                mp.append(dict(foundation=f, family='arkit_ipad', regime='U', baseline=label, sd0=sd0, rho_partial=rho, sd_after=new,
                               expected_absrel_gain_abs=gain_abs, expected_rel_gain_pct=100 * gain_abs / base, absrel_base=base, b=b))
    pd.DataFrame(mp).to_csv(OUT / 'a01_partial_corr_to_absrel_arkit.csv', index=False)

    # optimal combination of an existing estimate (error sd s) with an independent cue (error sd tau, error correlation kappa)
    comb = []
    for kappa in (0.0, 0.3, 0.5, 0.7):
        for tau_over_s in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
            s, t = 1.0, tau_over_s
            den = s * s + t * t - 2 * kappa * s * t
            var = s * s * t * t * (1 - kappa ** 2) / den
            comb.append(dict(kappa=kappa, tau_over_s=tau_over_s, sd_reduction_pct=100 * (1 - np.sqrt(var) / s),
                             partial_corr_equiv=float(np.sqrt(max(0.0, 1 - var / (s * s))))))
    pd.DataFrame(comb).to_csv(OUT / 'a01_cue_combination_table.csv', index=False)

    summ = dict(source=str(SRC.relative_to(CAMP)), n_rows=len(d), note='session-1 heads applied zero-shot to ARKit/TUM; resid = ystar - yhat_v6')
    (OUT / 'a01_summary.json').write_text(json.dumps(summ, indent=1))
    pd.set_option('display.width', 250)
    print(T[T.regime == 'U'].round(3).to_string(index=False))
    print(pd.DataFrame(fit).round(3).to_string(index=False))
    print(pd.DataFrame(comb).round(3).to_string(index=False))
    print(pd.DataFrame(mp)[pd.DataFrame(mp).foundation == 'A.vitb'].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
