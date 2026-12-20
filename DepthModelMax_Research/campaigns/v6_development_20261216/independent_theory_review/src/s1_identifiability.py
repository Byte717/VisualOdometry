"""S1 — synthetic identifiability of global scale and focal length from one pinhole image (NumPy/SciPy only, CPU, seconds).

All data synthetic. Variables:
  f      focal length [px];  (cx, cy) principal point [px];  image W x H [px]
  (X,Y,Z) camera-frame 3-D point [m], Z planar depth;  pixel x = f X / Z + cx,  y = f Y / Z + cy
  lambda global similarity scale;  k = f'/f focal ratio (zoom);  rho relative depth spread: Z in Zbar*[1-rho, 1+rho]
  Affine-invariant point map (what MoGe-type models predict): P = (X, Y, Z)/lambda - (0, 0, t0)   (unknown lambda, t0)
  Solver model (MoGe recover_focal_shift): x_i - cx = f * P_x,i / (P_z,i + t),  unknowns (f, t).
Parts:
  A  similarity ambiguity: scene * lambda gives the identical image (max pixel difference)
  B  dolly-zoom: (f, Z) -> (k f, Z + (k-1) Zbar) changes pixels by O(|k-1| rho)  -> focal identifiable only through depth spread
  C  Cramer-Rao bound on log f from an affine-invariant point map with pixel noise sigma, as a function of rho
  D  elasticity of base log-depth w.r.t. a forced focal: shift re-solve gives dlog z_i ~ delta * zbar_w / z_i
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def scene(rng, n, rho, zbar=5.0, W=640, H=480, f=500.0):
    u = rng.uniform(0, W, n); v = rng.uniform(0, H, n)
    Z = zbar * rng.uniform(1 - rho, 1 + rho, n)
    X = (u - W / 2) * Z / f; Y = (v - H / 2) * Z / f
    return X, Y, Z


def project(X, Y, Z, f, W=640, H=480):
    return f * X / Z + W / 2, f * Y / Z + H / 2


def main(argc: int, *argv: str) -> int:
    import numpy as np
    import pandas as pd
    from scipy.optimize import minimize_scalar
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    (HERE / 'data').mkdir(exist_ok=True); (HERE / 'figures').mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    f0, W, H = 500.0, 640, 480
    out = {}

    # A: similarity
    X, Y, Z = scene(rng, 2000, 0.5)
    u1, v1 = project(X, Y, Z, f0)
    diffs = []
    for lam in (0.1, 0.5, 2.0, 10.0, 1000.0):
        u2, v2 = project(lam * X, lam * Y, lam * Z, f0)
        diffs.append({'lambda': lam, 'max_abs_px_diff': float(max(np.abs(u2 - u1).max(), np.abs(v2 - v1).max()))})
    pd.DataFrame(diffs).to_csv(HERE / 'data' / 's1a_similarity.csv', index=False)
    out['A_max_px_diff_any_lambda'] = max(d['max_abs_px_diff'] for d in diffs)

    # B: dolly zoom discrepancy
    rowsB = []
    for rho in (0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6):
        X, Y, Z = scene(rng, 4000, rho)
        u1, v1 = project(X, Y, Z, f0)
        zbar = np.median(Z)
        for k in (0.7, 0.85, 0.95, 1.05, 1.2, 1.5):
            Z2 = Z + (k - 1) * zbar
            u2, v2 = project(X, Y, Z2, k * f0)
            rowsB.append({'rho': rho, 'k': k, 'rms_px': float(np.sqrt(np.mean((u2 - u1) ** 2 + (v2 - v1) ** 2))),
                          'first_order_pred_px': float(abs(k - 1) * np.sqrt(np.mean(((u1 - W / 2) ** 2 + (v1 - H / 2) ** 2) * (1 - zbar / Z) ** 2)))})
    dB = pd.DataFrame(rowsB); dB.to_csv(HERE / 'data' / 's1b_dolly_zoom.csv', index=False)

    # C: CRLB of log f (and of the solved shift) from an affine-invariant point map, iid pixel noise sigma (optimistic: real errors are correlated)
    rowsC = []
    for rho in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
        for sig in (0.5, 2.0, 5.0):
            X, Y, Z = scene(np.random.default_rng(1), 1000, rho)
            u, v = project(X, Y, Z, f0)
            xu, xv = u - W / 2, v - H / 2
            zb = Z.mean()
            # parameters theta = (log f, tau = t / zbar); dx/dlogf = x ; dx/dtau = -x * zbar / z
            g = np.concatenate([np.stack([xu, -xu * zb / Z], 1), np.stack([xv, -xv * zb / Z], 1)])
            J = g.T @ g / sig ** 2
            C = np.linalg.inv(J)
            rowsC.append({'rho': rho, 'sigma_px': sig, 'crlb_sd_logf': float(np.sqrt(C[0, 0])), 'crlb_sd_tau': float(np.sqrt(C[1, 1])),
                          'corr_logf_tau': float(C[0, 1] / np.sqrt(C[0, 0] * C[1, 1]))})
    dC = pd.DataFrame(rowsC); dC.to_csv(HERE / 'data' / 's1c_crlb_logf.csv', index=False)

    # D: elasticity of depth to a forced focal through the shift re-solve
    rowsD = []
    for rho in (0.1, 0.3, 0.5, 0.7):
        X, Y, Z = scene(np.random.default_rng(2), 1500, rho)
        u, v = project(X, Y, Z, f0)
        xu, xv = u - W / 2, v - H / 2
        lam, t0 = 3.7, 0.8                       # arbitrary affine-invariant normalisation of the point map
        Px, Py, Pz = X / lam, Y / lam, Z / lam - t0
        for delta in (-0.3, -0.15, -0.05, 0.05, 0.15, 0.3):
            fp = f0 * np.exp(delta)
            cost = lambda t: np.sum((xu - fp * Px / (Pz + t)) ** 2 + (xv - fp * Py / (Pz + t)) ** 2) if np.all(Pz + t > 1e-6) else 1e30
            t_hat = minimize_scalar(cost, bounds=(-Pz.min() + 1e-6, 50), method='bounded', options={'xatol': 1e-10}).x
            z0, z1 = Pz + t0, Pz + t_hat
            dlz = np.log(z1 / z0)
            # AbsRel-optimal scalar change between the two base depths (truth = z0 up to the common lambda)
            r = z0 / z1; w = z1 / z0
            o = np.argsort(r); c = np.cumsum(w[o]); ystar = np.log(r[o][np.searchsorted(c, 0.5 * c[-1])])
            zbar_w = np.sum(z0 * xu ** 2 / z0 ** 2 + z0 * xv ** 2 / z0 ** 2) / np.sum(xu ** 2 / z0 ** 2 + xv ** 2 / z0 ** 2)
            pred = delta * zbar_w / z0
            rowsD.append({'rho': rho, 'delta_logf': delta, 'image_elasticity_dlogD_median': float(np.median(dlz) / delta),
                          'ystar_change_over_delta': float(-ystar / delta), 'pixel_elasticity_p05': float(np.percentile(dlz / delta, 5)),
                          'pixel_elasticity_p95': float(np.percentile(dlz / delta, 95)), 'rmse_firstorder_pred': float(np.sqrt(np.mean((dlz - pred) ** 2))),
                          'shape_distortion_sd_dlogz': float(np.std(dlz))})
    dD = pd.DataFrame(rowsD); dD.to_csv(HERE / 'data' / 's1d_elasticity.csv', index=False)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for k in sorted(dB.k.unique()):
        d = dB[dB.k == k]; ax[0].plot(d.rho, d.rms_px, 'o-', label=f'k={k}')
    ax[0].set_xlabel('relative depth spread rho'); ax[0].set_ylabel('RMS pixel change of dolly-zoom [px]'); ax[0].set_title('B: focal identifiable only via depth spread'); ax[0].legend(fontsize=7)
    for s in sorted(dC.sigma_px.unique()):
        d = dC[dC.sigma_px == s]; ax[1].loglog(d.rho, d.crlb_sd_logf, 'o-', label=f'sigma={s}px')
    ax[1].axhline(0.07, ls='--', c='gray'); ax[1].text(0.012, 0.08, 'measured solver RMSE ~0.06-0.10 (V603)', fontsize=7)
    ax[1].set_xlabel('rho'); ax[1].set_ylabel('CRLB sd(log f)  (iid noise, 1000 pts)'); ax[1].set_title('C: lower bound on focal error'); ax[1].legend(fontsize=7)
    for rho in sorted(dD.rho.unique()):
        d = dD[dD.rho == rho]; ax[2].plot(d.delta_logf, d.ystar_change_over_delta, 'o-', label=f'rho={rho}')
    ax[2].axhspan(0.45, 0.60, color='orange', alpha=0.2, label='measured slope (R01)')
    ax[2].set_xlabel('forced focal error delta = log f - log f_true'); ax[2].set_ylabel('-dy*/delta (image elasticity)'); ax[2].set_title('D: depth-scale elasticity to focal'); ax[2].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(HERE / 'figures' / 's1_identifiability.png', dpi=130)
    out['B_rms_px_rho0'] = float(dB[dB.rho == 0].rms_px.max())
    out['C_crlb_sd_logf_rho0.05_sigma2'] = float(dC[(dC.rho == 0.05) & (dC.sigma_px == 2)].crlb_sd_logf.iloc[0])
    out['C_crlb_sd_logf_rho0.5_sigma2'] = float(dC[(dC.rho == 0.5) & (dC.sigma_px == 2)].crlb_sd_logf.iloc[0])
    out['D_image_elasticity_range'] = [float(dD.ystar_change_over_delta.min()), float(dD.ystar_change_over_delta.max())]
    out['D_shape_distortion_sd_at_delta0.15_rho0.5'] = float(dD[(dD.rho == 0.5) & (dD.delta_logf == 0.15)].shape_distortion_sd_dlogz.iloc[0])
    (HERE / 'data' / 's1_summary.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)); print(dC.round(4).to_string()); print(dD.round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
