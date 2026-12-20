"""A07: noise budget. For an unbiased cue c = y* + e (e ~ N(0, tau^2), independent of y*) the correlation with y* is rho = sd_y / sqrt(sd_y^2 + tau^2), so tau = sd_y sqrt(1/rho^2 - 1).
Combined with the A04 gain curve (gain vs rho, ARKit U) this gives the scale-cue accuracy (tau, in log units) needed for a given AbsRel gain, per family/foundation.
sd_y = within-family sd of y* (identity baseline). Where the baseline is the LOFO head (which adds ~nothing, rho_head ~ 0.17) sd_y is the relevant spread; for an in-domain head use sd of the head residual instead."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
D = HERE.parent / 'data'


def main():
    h = pd.read_csv(D / 'a01_headroom_by_family.csv')
    p = pd.read_csv(D / 'a04_power_sim_arkit.csv')
    p = p[p.shared_cue_error_within_visit == 0.0]
    rows = []
    for _, r in h[h.family == 'arkit_ipad'].iterrows():
        q = p[p.foundation == r.foundation].sort_values('rho_cue_ystar')
        for rho in (0.3, 0.4, 0.5, 0.6, 0.7):
            tau = r.sd_ystar * np.sqrt(1 / rho ** 2 - 1)
            gain = float(np.interp(rho, q.rho_cue_ystar, q.mean_rel_change)) if (rho <= q.rho_cue_ystar.max() and r.regime == 'U') else np.nan  # A04 curve was simulated in regime U only
            rows.append(dict(foundation=r.foundation, regime=r.regime, family='arkit_ipad', sd_y=r.sd_ystar, rho_target=rho, tau_max_log=tau, tau_max_pct=100 * (np.exp(tau) - 1),
                             a04_rel_change_if_available=gain))
    # other indoor / outdoor families (identity baseline sd of y*) for the tau scale only
    for _, r in h[(h.family != 'arkit_ipad') & (h.regime == 'U')].iterrows():
        for rho in (0.4, 0.5):
            rows.append(dict(foundation=r.foundation, regime=r.regime, family=r.family, sd_y=r.sd_ystar, rho_target=rho, tau_max_log=r.sd_ystar * np.sqrt(1 / rho ** 2 - 1),
                             tau_max_pct=100 * (np.exp(r.sd_ystar * np.sqrt(1 / rho ** 2 - 1)) - 1), a04_rel_change_if_available=np.nan))
    R = pd.DataFrame(rows)
    R.to_csv(D / 'a07_cue_noise_budget.csv', index=False)
    pd.set_option('display.width', 200)
    print(R[R.family == 'arkit_ipad'].round(3).to_string(index=False))
    print(p[p.rho_cue_ystar.isin([0.3, 0.4, 0.5])][['foundation', 'rho_cue_ystar', 'mean_rel_change', 'power_ci_excludes_0']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
