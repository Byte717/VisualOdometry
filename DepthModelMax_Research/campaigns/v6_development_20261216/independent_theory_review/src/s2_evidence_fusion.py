"""S2 — synthetic value of physical-scale evidence and joint focal/scale inference (linear-Gaussian algebra + Monte Carlo; CPU, seconds).

All data synthetic; parameter values are taken from V6 measurements only to set realistic magnitudes (cited in the review).
Log-domain variables (natural log):
  t        the correction the current system still needs (target; t = log g - log D_current at the image level)
  e0       error of the current estimate (V6 head residual), sd sigma0; current estimate = t + e0 (written as an observation of t)
  m_j      j-th physical cue (object size / camera height / standard structure) = t + e_j, sd tau, pairwise corr rho, corr kappa with e0
  delta    solver log-focal error (unknown camera), prior N(mu_d, sf^2);  l = log-scale error at the true focal (y*_K), sd sl
  eps      depth elasticity to focal through the shift re-solve (measured 0.45-0.60; S1/R01)
  target in the unknown-camera regime: t = y*_U = l - eps*delta
  size / ground-plane cue evaluated with the ASSUMED focal: m_S = t + delta + e_S  (Z = f H / h scales with f: elasticity 1)
  independent focal cue: m_F = delta + e_F
Parts A (value of a cue vs its prior width), B (robust aggregation under outliers), C (joint focal/scale), D (correlated regional evidence).
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def blue_sd(sig0, n, tau, rho, kappa):
    """sd of the best linear unbiased combination of [current estimate, n cues], all of the form t + error.
    Common-factor error model (always positive semi-definite):
      cue error      e_j = tau * (sqrt(rho) c + sqrt(1-rho) u_j)      c, u_j, w iid N(0,1)
      current error  e0  = sig0 * (kappa c + sqrt(1-kappa^2) w)       kappa = corr(e0, common cue error c)
    so corr(e_i, e_j) = rho and cov(e0, e_j) = sig0 tau kappa sqrt(rho)."""
    import numpy as np
    S = np.empty((n + 1, n + 1))
    S[0, 0] = sig0 ** 2
    S[1:, 1:] = tau ** 2 * (rho * np.ones((n, n)) + (1 - rho) * np.eye(n))
    S[0, 1:] = S[1:, 0] = kappa * np.sqrt(rho) * sig0 * tau
    one = np.ones(n + 1)
    try:
        return float(1 / np.sqrt(one @ np.linalg.solve(S, one)))
    except np.linalg.LinAlgError:
        return float('nan')


def gauss_post_sd(prior_mean, prior_cov, H, R, target):
    """posterior sd of target' theta for observations z = H theta + e, e~N(0,R), theta~N(m,P)."""
    import numpy as np
    P = prior_cov
    if H is None:
        return float(np.sqrt(target @ P @ target))
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    Pp = P - K @ H @ P
    return float(np.sqrt(target @ Pp @ target))


def main(argc: int, *argv: str) -> int:
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    out = {}

    # ---------------- A: value of n physical cues of prior width tau --------------------------------------------------------------------
    rowsA = []
    for sig0 in (0.057, 0.083):          # V6 ViT-L head dev residual RMSE (in-domain) ; ViT-L unknown-camera y* sd (no head / OOD-like)
        for n in (1, 3, 10, 30):
            for rho in (0.0, 0.3, 0.6):
                for kappa in (0.0, 0.3, 0.6):
                    for tau in np.round(np.geomspace(0.02, 0.5, 25), 4):
                        sd = blue_sd(sig0, n, tau, rho, kappa)
                        rowsA.append({'sigma0': sig0, 'n': n, 'rho': rho, 'kappa': kappa, 'tau': tau, 'sd_post': sd, 'ratio': sd / sig0})
    dA = pd.DataFrame(rowsA); dA.to_csv(HERE / 'data' / 's2a_cue_value.csv', index=False)
    # break-even prior widths for 10 % / 25 % reduction
    be = []
    for (sig0, n, rho, kappa), d in dA.groupby(['sigma0', 'n', 'rho', 'kappa']):
        d = d.sort_values('tau')
        for red in (0.10, 0.25):
            ok = d[d.ratio <= 1 - red]
            be.append({'sigma0': sig0, 'n': n, 'rho': rho, 'kappa': kappa, 'reduction': red, 'max_tau_achieving': float(ok.tau.max()) if len(ok) else float('nan')})
    dBE = pd.DataFrame(be); dBE.to_csv(HERE / 'data' / 's2a_break_even_tau.csv', index=False)

    # ---------------- B: robust aggregation of contaminated cues ------------------------------------------------------------------------
    def huber(x, k, iters=30):
        mu = np.median(x, 1)
        for _ in range(iters):
            r = x - mu[:, None]
            w = np.minimum(1, k / np.maximum(np.abs(r), 1e-12))
            mu = (w * x).sum(1) / w.sum(1)
        return mu

    def student_map(x, prior_m, prior_sd, s, nu=3, iters=40):
        mu = np.median(x, 1)
        for _ in range(iters):            # IRLS for Student-t likelihood + Gaussian prior
            r = x - mu[:, None]
            w = (nu + 1) / (nu + (r / s) ** 2) / s ** 2
            mu = ((w * x).sum(1) + prior_m / prior_sd ** 2) / (w.sum(1) + 1 / prior_sd ** 2)
        return mu
    rowsB = []
    n, tau, R = 10, 0.10, 20000
    for bias in (0.0, 0.5):
        for pi in (0.0, 0.05, 0.1, 0.2, 0.3, 0.4):
            t = rng.normal(0, 0.083, R)
            e = rng.normal(0, tau, (R, n))
            out_mask = rng.random((R, n)) < pi
            e = np.where(out_mask, rng.normal(bias, 0.7, (R, n)), e)
            x = t[:, None] + e
            est = {'mean': x.mean(1), 'median': np.median(x, 1), 'huber': huber(x, 1.5 * tau),
                   'student_t_map+prior': student_map(x, 0.0, 0.083, tau), 'prior_only': np.zeros(R)}
            for k, v in est.items():
                rowsB.append({'outlier_bias': bias, 'contamination': pi, 'estimator': k, 'rmse': float(np.sqrt(np.mean((v - t) ** 2)))})
    dB = pd.DataFrame(rowsB); dB.to_csv(HERE / 'data' / 's2b_robust_aggregation.csv', index=False)

    # ---------------- C: joint focal / scale inference -------------------------------------------------------------------------------
    rowsC = []
    eps, sf, sl = 0.5, 0.07, 0.07
    P = np.diag([sf ** 2, sl ** 2])                 # theta = (delta, l), centred (biases assumed known/removed)
    tgt = np.array([-eps, 1.0])                     # t = l - eps*delta
    for tau in (0.03, 0.05, 0.08, 0.12, 0.2):
        for sF in (0.03, 0.07, 0.15, np.inf):
            H, Rm = [np.array([1 - eps, 1.0])], [tau ** 2]        # m_S = t + delta + e_S = (1-eps) delta + l + e_S
            if np.isfinite(sF):
                H.append(np.array([1.0, 0.0])); Rm.append(sF ** 2)
            H = np.stack(H); Rm = np.diag(Rm)
            joint = gauss_post_sd(None, P, H, Rm, tgt)
            prior = gauss_post_sd(None, P, None, None, tgt)
            # plug-in: treat m_S as an unbiased measurement of t with variance tau^2 (ignores delta); Monte Carlo
            M = 200000
            d = rng.normal(0, sf, M); l = rng.normal(0, sl, M); t = l - eps * d
            mS = t + d + rng.normal(0, tau, M)
            st2 = prior ** 2
            w = st2 / (st2 + tau ** 2)
            plug = np.sqrt(np.mean((w * mS - t) ** 2))
            # known camera: delta = 0 exactly, target l, cue m_S = l + e_S
            known = 1 / np.sqrt(1 / sl ** 2 + 1 / tau ** 2)
            rowsC.append({'tau_size_cue': tau, 'sd_focal_cue': sF, 'prior_only_sd': prior, 'plug_in_size_cue_rmse': float(plug),
                          'joint_posterior_sd': joint, 'known_camera_with_cue_sd': float(known), 'known_camera_no_cue_sd': sl})
    dC = pd.DataFrame(rowsC); dC.to_csv(HERE / 'data' / 's2c_joint_focal_scale.csv', index=False)
    # elasticity sweep: a cue whose focal elasticity equals the target's is immune to focal error
    rowsC2 = []
    for eps_c in (-0.5, 0.0, 0.5, 1.0, 1.5):
        H = np.array([[eps_c + 0.0 * 0, 1.0]])        # cue = l + eps_c * delta + e
        H[0, 0] = eps_c
        rowsC2.append({'cue_focal_elasticity': eps_c, 'target_elasticity': -eps, 'joint_sd(tau=0.05)': gauss_post_sd(None, P, H, np.array([[0.05 ** 2]]), tgt)})
    pd.DataFrame(rowsC2).to_csv(HERE / 'data' / 's2c_cue_elasticity.csv', index=False)

    # ---------------- D: correlated regional evidence --------------------------------------------------------------------------------
    rowsD = []
    for Rg in (1, 4, 24, 96):
        for rho in (0.0, 0.3, 0.5, 0.7, 0.9):
            neff = Rg / (1 + (Rg - 1) * rho)
            rowsD.append({'regions': Rg, 'rho': rho, 'n_eff': neff, 'sd_ratio_vs_single_region': float(np.sqrt(rho + (1 - rho) / Rg))})
    dD = pd.DataFrame(rowsD); dD.to_csv(HERE / 'data' / 's2d_regional_neff.csv', index=False)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for (n, rho), d in dA[(dA.sigma0 == 0.057) & (dA.kappa == 0.3) & (dA.rho.isin([0.0, 0.3, 0.6])) & (dA.n.isin([1, 10]))].groupby(['n', 'rho']):
        ax[0].semilogx(d.tau, d.ratio, label=f'n={n}, rho={rho}')
    ax[0].axhline(0.9, c='gray', ls=':'); ax[0].axhline(0.75, c='gray', ls=':')
    ax[0].set_xlabel('cue prior width tau (sd of log physical size)'); ax[0].set_ylabel('posterior sd / current sd (sigma0=0.057, kappa=0.3)')
    ax[0].set_title('A: when do physical priors help?'); ax[0].legend(fontsize=7)
    for (bias, k), d in dB.groupby(['outlier_bias', 'estimator']):
        ax[1].plot(d.contamination, d.rmse, ('-' if bias == 0 else '--'), label=f'{k} (bias {bias})')
    ax[1].set_xlabel('fraction of outlier cues'); ax[1].set_ylabel('RMSE of log scale'); ax[1].set_title('B: robust aggregation (n=10, tau=0.1)'); ax[1].legend(fontsize=6)
    for sF, d in dC.groupby('sd_focal_cue'):
        ax[2].plot(d.tau_size_cue, d.joint_posterior_sd, 'o-', label=f'joint, focal cue sd={sF}')
    d = dC[dC.sd_focal_cue == np.inf]
    ax[2].plot(d.tau_size_cue, d.plug_in_size_cue_rmse, 'k--', label='plug-in size cue (ignores focal)')
    ax[2].plot(d.tau_size_cue, d.known_camera_with_cue_sd, 'g:', label='known camera + size cue')
    ax[2].axhline(d.prior_only_sd.iloc[0], c='gray', label='no cue')
    ax[2].set_xlabel('size-cue noise tau'); ax[2].set_ylabel('sd of needed correction t'); ax[2].set_title('C: joint focal/scale (eps=0.5, sf=sl=0.07)'); ax[2].legend(fontsize=6)
    plt.tight_layout(); plt.savefig(HERE / 'figures' / 's2_evidence_fusion.png', dpi=130)
    out['A_break_even'] = dBE[(dBE.sigma0 == 0.057) & (dBE.kappa == 0.3)].to_dict('records')
    out['C'] = dC.round(4).to_dict('records')
    out['C_elasticity'] = rowsC2
    out['D_neff_24_regions_rho0.5'] = float(dD[(dD.regions == 24) & (dD.rho == 0.5)].n_eff.iloc[0])
    (HERE / 'data' / 's2_summary.json').write_text(json.dumps(out, indent=1, default=float))
    pd.set_option('display.width', 200)
    print(dBE[(dBE.kappa == 0.3)].pivot_table(index=['sigma0', 'n', 'rho'], columns='reduction', values='max_tau_achieving').round(3).to_string())
    print(dB.pivot_table(index=['outlier_bias', 'contamination'], columns='estimator', values='rmse').round(4).to_string())
    print(dC.round(4).to_string()); print(pd.DataFrame(rowsC2).round(4).to_string()); print(dD[dD.regions == 24].round(3).to_string())
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
