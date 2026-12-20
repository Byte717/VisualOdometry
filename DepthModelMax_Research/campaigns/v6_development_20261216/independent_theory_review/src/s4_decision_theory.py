"""S4 — synthetic decision theory of AbsRel-optimal scale corrections, distributional heads and uncertainty gating. All data synthetic.

Variables (per image i, log units):
  mu_i, sig_i   posterior mean / sd of the image-level log correction y_i (head output); s_i pixel log-residual sd inside the image
  X = y + r     log(g / D0) at a pixel: y image-level, r ~ N(0, s^2) pixel-level
  decision a    applied log correction; pixel AbsRel of exp(a) D0 vs g = |exp(a - X) - 1|
Closed form: Z = a - X ~ N(m, v) => E|e^Z - 1| = e^{m+v/2} (2 Phi((m+v)/sqrt v) - 1) - (2 Phi(m/sqrt v) - 1); optimum a* = mu - (sig^2 + s^2).
Parts: A  value of per-image uncertainty for the decision (heteroscedastic vs constant shift);
       B  risk-coverage of uncertainty gating in-distribution (calibrated) and under an unseen-domain offset b.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def exp_absrel(m, v):
    import numpy as np
    from scipy.stats import norm
    sv = np.sqrt(v)
    return np.exp(m + v / 2) * (2 * norm.cdf((m + v) / sv) - 1) - (2 * norm.cdf(m / sv) - 1)


def main(argc: int, *argv: str) -> int:
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    N = 200000
    out = {}
    # A: heteroscedastic posterior. sig in [0.03, 0.15], pixel residual s in [0.05, 0.25] (log units; V6 dev oracle-aligned AbsRel ~0.04-0.05)
    rowsA = []
    for sig_spread in (0.0, 0.3, 0.6, 1.0):
        sig = 0.07 * np.exp(sig_spread * rng.normal(size=N)); sig = np.clip(sig, 0.01, 0.4)
        s = 0.12 * np.exp(0.4 * rng.normal(size=N)); s = np.clip(s, 0.03, 0.5)
        mu = rng.normal(0, 0.08, N)
        y = mu + sig * rng.normal(size=N)                      # truth drawn from the calibrated posterior
        v_pix = s ** 2
        def loss(a):
            return exp_absrel(a - y, v_pix).mean()
        L_mean = loss(mu)
        L_const = loss(mu - np.mean(sig ** 2 + s ** 2))       # deterministic AbsRel-trained head without per-image uncertainty information
        L_opt = loss(mu - (sig ** 2 + s ** 2))                # distribution-aware tilted decision
        L_id = loss(np.zeros(N))
        rowsA.append({'log_sd_of_sigma': sig_spread, 'absrel_identity': L_id, 'absrel_posterior_mean': L_mean, 'absrel_constant_tilt': L_const,
                      'absrel_per_image_tilt': L_opt, 'gain_per_image_vs_constant_tilt_%': 100 * (L_opt / L_const - 1)})
    dA = pd.DataFrame(rowsA); dA.to_csv(HERE / 'data' / 's4a_distribution_value.csv', index=False)

    # B: gating. in-distribution: calibrated; shifted: a fraction of images from an unseen domain with offset b not reflected in sig
    rowsB = []
    covs = np.linspace(0.1, 1.0, 10)
    for scen, b, frac in (('calibrated_in_distribution', 0.0, 0.0), ('unseen_domain_offset_b=+0.10_on_50%', 0.10, 0.5)):
        sig = np.clip(0.06 * np.exp(0.4 * rng.normal(size=N)), 0.01, 0.3)
        s = np.clip(0.12 * np.exp(0.4 * rng.normal(size=N)), 0.03, 0.5)
        mu_true = rng.normal(0, 0.08, N)
        shifted = rng.random(N) < frac
        y = mu_true + sig * rng.normal(size=N)
        mu_head = mu_true - b * shifted                     # head is wrong by b on the unseen domain, unaware of it
        a = mu_head - (sig ** 2 + s ** 2)
        l_apply = exp_absrel(a - y, s ** 2); l_id = exp_absrel(-y, s ** 2)
        for score_name, score in (('predictive_sd', sig), ('oracle_shift_detector', shifted.astype(float) + 1e-3 * rng.random(N)), ('random', rng.random(N))):
            order = np.argsort(score)                         # correct the most 'confident' first
            for c in covs:
                k = int(c * N); use = np.zeros(N, bool); use[order[:k]] = True
                rowsB.append({'scenario': scen, 'gate_score': score_name, 'coverage': c, 'absrel': float(np.where(use, l_apply, l_id).mean())})
        out[scen] = {'frac_images_where_apply_is_worse': float((l_apply > l_id).mean()), 'mean_apply': float(l_apply.mean()), 'mean_identity': float(l_id.mean())}
    dB = pd.DataFrame(rowsB); dB.to_csv(HERE / 'data' / 's4b_gating.csv', index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(dA.log_sd_of_sigma, dA.gain_per_image_vs_constant_tilt_.values if 'gain_per_image_vs_constant_tilt_' in dA else dA['gain_per_image_vs_constant_tilt_%'], 'o-')
    ax[0].set_xlabel('heteroscedasticity: sd of log sigma_i'); ax[0].set_ylabel('AbsRel change: per-image tilt vs constant tilt [%]'); ax[0].set_title('A: value of a predictive distribution')
    for (sc, g), d in dB.groupby(['scenario', 'gate_score']):
        ax[1].plot(d.coverage, d.absrel, ('-' if sc.startswith('cal') else '--'), label=f'{sc[:22]} / {g}')
    ax[1].set_xlabel('coverage (fraction corrected, most confident first)'); ax[1].set_ylabel('mean AbsRel'); ax[1].set_title('B: uncertainty gating'); ax[1].legend(fontsize=6)
    plt.tight_layout(); plt.savefig(HERE / 'figures' / 's4_decision_theory.png', dpi=130)
    out['A'] = dA.to_dict('records')
    (HERE / 'data' / 's4_summary.json').write_text(json.dumps(out, indent=1))
    pd.set_option('display.width', 200)
    print(dA.round(5).to_string()); print(dB.pivot_table(index=['scenario', 'gate_score'], columns='coverage', values='absrel').round(4).to_string()); print(json.dumps(out, indent=1)[:600])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
