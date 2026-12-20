"""S3 — synthetic cross-domain behaviour of residual scale heads (NumPy only, CPU, < 1 min). All data synthetic.

Part 1 (generative model of the V6 target, log units). Domain d (= dataset x camera family), view v:
  phi_d  ~ U(-0.35, 0.35)             camera log-focal of the domain (one camera per domain, as in V6 data)
  a_d    ~ N(0, sa^2)                 label / sensor / convention offset: NOT observable from the image
  mu_d   ~ N(0, 1)                    domain mean of a transferable physical cue c
  M_d    ~ N(0, I_p)                  domain 'style' signature (dataset recognisability), p = 8
  c_v    ~ N(mu_d, 1),  c_obs = c_v + N(0, 0.3^2)
  s_v    = M_d + N(0, 0.3^2 I_p)      style features (carry no causal information)
  y_v    = beta c_v + gamma phi_d + a_d + eta_v,  eta ~ N(0, se^2)      (target = oracle log correction y*)
Estimators fitted on D training domains (n views each), evaluated on a NEW domain (leave-domain-out) and on new views of the training domains:
  identity (0), constant (train mean), ERM-all (ridge on c, phi, style), ERM-phys (ridge on c, phi), within-domain fixed effects (FE),
  hierarchical two-stage (FE slope + regression of domain intercepts on phi), anchor regression (anchor = domain one-hot), oracle-transferable.
Scenarios: label-offset dominated / physical camera effect / mixed / camera extrapolation (test phi outside the training range).

Part 2 ('orthogonality principle'): a foundation trained on a broad mixture P with access to the first k of p features predicts E_P[y | phi_1..k].
A residual head trained on target domains Q learns E_Q[y - f_P | phi]. Its transferable part is the omitted common structure (w0 on features k+1..p);
the rest is domain-specific conditional shift. We vary k (weak -> strong foundation) and report in-domain and new-domain gains.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def ridge(X, y, lam=1e-3):
    import numpy as np
    Xa = np.c_[np.ones(len(X)), X]
    R = lam * len(X) * np.eye(Xa.shape[1]); R[0, 0] = 0
    return np.linalg.solve(Xa.T @ Xa + R, Xa.T @ y)


def pred(b, X):
    import numpy as np
    return np.c_[np.ones(len(X)), X] @ b


def draw_domain(rng, p, phi=None):
    import numpy as np
    return {'phi': rng.uniform(-0.35, 0.35) if phi is None else phi, 'mu': rng.normal(), 'M': rng.normal(size=p)}


def draw_views(rng, dom, a, n, beta, gamma, se, p):
    import numpy as np
    c = rng.normal(dom['mu'], 1, n)
    cobs = c + rng.normal(0, 0.3, n)
    s = dom['M'][None] + rng.normal(0, 0.3, (n, p))
    y = (beta + dom.get('dbeta', 0.0)) * c + gamma * dom['phi'] + a + rng.normal(0, se, n)
    return cobs, np.full(n, dom['phi']), s, y


def fit_all(rng, D, n, sc, p=8, extrapolate=False):
    import numpy as np
    doms = [draw_domain(rng, p) for _ in range(D)]
    for dm_ in doms:
        dm_['dbeta'] = rng.normal(0, sc.get('sbeta', 0.0))       # domain-specific within-domain slope (relationship shift)
        dm_['mu'] *= sc.get('smu', 1.0)                            # spread of domain means of the cue
    a = rng.normal(0, sc['sa'], D)
    tr = [draw_views(rng, doms[i], a[i], n, sc['beta'], sc['gamma'], sc['se'], p) for i in range(D)]
    did = np.repeat(np.arange(D), n)
    C = np.concatenate([t[0] for t in tr]); F = np.concatenate([t[1] for t in tr]); S = np.concatenate([t[2] for t in tr]); Y = np.concatenate([t[3] for t in tr])
    phis = np.array([d['phi'] for d in doms])
    test_phi = (phis.max() + 0.15) if extrapolate else None
    td = draw_domain(rng, p, test_phi)
    td['dbeta'] = rng.normal(0, sc.get('sbeta', 0.0))
    td['mu'] *= sc.get('smu', 1.0)
    ta = rng.normal(0, sc['sa'])
    Ct, Ft, St, Yt = draw_views(rng, td, ta, 400, sc['beta'], sc['gamma'], sc['se'], p)
    # in-domain test views (new views of the training domains)
    ind = [draw_views(rng, doms[i], a[i], 60, sc['beta'], sc['gamma'], sc['se'], p) for i in range(D)]
    Ci = np.concatenate([t[0] for t in ind]); Fi = np.concatenate([t[1] for t in ind]); Si = np.concatenate([t[2] for t in ind]); Yi = np.concatenate([t[3] for t in ind])
    P = {}
    P['identity'] = (lambda C_, F_, S_: np.zeros(len(C_)))
    m = Y.mean(); P['constant'] = (lambda C_, F_, S_: np.full(len(C_), m))
    b1 = ridge(np.c_[C, F, S], Y); P['ERM_all(c,phi,style)'] = (lambda C_, F_, S_: pred(b1, np.c_[C_, F_, S_]))
    b2 = ridge(np.c_[C, F], Y); P['ERM_phys(c,phi)'] = (lambda C_, F_, S_: pred(b2, np.c_[C_, F_]))
    flex = lambda C_, F_, S_: np.c_[C_, F_, S_, C_[:, None] * S_, C_ * F_]          # interactions: domain-specific slopes are learnable (MLP-like)
    b3 = ridge(flex(C, F, S), Y); P['ERM_flex(c,phi,style,c*style)'] = (lambda C_, F_, S_: pred(b3, flex(C_, F_, S_)))
    # within-domain fixed effects: slope of c from demeaned data; intercept = average domain intercept
    cm = np.array([C[did == i].mean() for i in range(D)]); ym = np.array([Y[did == i].mean() for i in range(D)])
    Cd, Yd = C - cm[did], Y - ym[did]
    bw = float((Cd * Yd).sum() / (Cd ** 2).sum())
    icpt = ym - bw * cm
    P['FE_within'] = (lambda C_, F_, S_: bw * C_ + icpt.mean())
    # hierarchical: regress domain intercepts on phi (between-domain), shrinkage by the estimated noise of the intercepts
    if D >= 3:
        A = np.c_[np.ones(D), phis]
        g = np.linalg.lstsq(A, icpt, rcond=None)[0]
        res = icpt - A @ g
        s2a = res.var() * D / max(D - 2, 1)
        vphi = phis.var()
        shrink = (g[1] ** 2 * vphi) / (g[1] ** 2 * vphi + s2a / D) if vphi > 0 else 0.0
        gam = g[1] * shrink
        alp = icpt.mean() - gam * phis.mean()
    else:
        gam, alp = 0.0, icpt.mean()
    P['hierarchical(FE+phi)'] = (lambda C_, F_, S_: bw * C_ + alp + gam * F_)
    # anchor regression (Rothenhausler et al. 2021): W = I - (1 - sqrt(g)) Pi_A, anchor = domain one-hot
    for ga in (0.2, 5.0):
        X = np.c_[C, F, S]
        Xm = np.stack([X[did == i].mean(0) for i in range(D)])[did]; Ym_ = ym[did]
        k = 1 - np.sqrt(ga)
        Xt, Yt_ = X - k * Xm, Y - k * Ym_
        Xt = np.c_[np.ones(len(X)) * (1 - k), Xt]       # intercept column transformed too (W 1 = sqrt(gamma) 1)
        bb = np.linalg.solve(Xt.T @ Xt + 1e-3 * len(X) * np.diag([1e-6] + [1] * (Xt.shape[1] - 1)), Xt.T @ Yt_)
        P[f'anchor(gamma={ga})'] = (lambda C_, F_, S_, bb=bb: np.c_[np.ones(len(C_)), C_, F_, S_] @ bb)
    sh = sc['beta'] / (1 + 0.09)          # Bayes shrinkage of c_obs given unit-variance c and noise 0.3^2
    P['oracle_transferable(beta,gamma known)'] = (lambda C_, F_, S_: sh * (C_ - 0.0) + sc['gamma'] * F_)
    out = {}
    for k_, f in P.items():
        out[k_] = (float(np.mean((f(Ct, Ft, St) - Yt) ** 2)), float(np.mean((f(Ci, Fi, Si) - Yi) ** 2)))
    return out


def part2(rng, k, p=20, n_pre_domains=60, n_target=5, n=230, reps=60):
    """returns mean (in-domain MSE ratio head/identity, new-domain MSE ratio head/identity, constant ratio new-domain)."""
    import numpy as np
    w0 = np.random.default_rng(123).normal(0, 0.03, p)
    sd_shift, sb, se = 0.012, 0.03, 0.04
    res = []
    for _ in range(reps):
        # pretraining mixture
        Xs, Ys = [], []
        for _ in range(n_pre_domains):
            Dd = rng.normal(0, sd_shift, p); b = rng.normal(0, sb)
            X = rng.normal(size=(200, p)); Xs.append(X); Ys.append(X @ (w0 + Dd) + b + rng.normal(0, se, 200))
        X, Y = np.concatenate(Xs), np.concatenate(Ys)
        bf = ridge(X[:, :k], Y, 1e-4)
        found = lambda X_: pred(bf, X_[:, :k])

        def target_domain():
            Dd = rng.normal(0, sd_shift, p); b = rng.normal(0, sb)
            def gen(m):
                X_ = rng.normal(size=(m, p)); return X_, X_ @ (w0 + Dd) + b + rng.normal(0, se, m)
            return gen
        gens = [target_domain() for _ in range(n_target)]
        tr = [g(n) for g in gens]; te_in = [g(100) for g in gens]
        Xt = np.concatenate([t[0] for t in tr]); Rt = np.concatenate([t[1] - found(t[0]) for t in tr])
        bh = ridge(Xt, Rt, 1e-2)
        Xi = np.concatenate([t[0] for t in te_in]); Ri = np.concatenate([t[1] - found(t[0]) for t in te_in])
        Xo, Yo = target_domain()(600); Ro = Yo - found(Xo)
        cst = Rt.mean()
        res.append((np.mean((pred(bh, Xi) - Ri) ** 2) / np.mean(Ri ** 2), np.mean((pred(bh, Xo) - Ro) ** 2) / np.mean(Ro ** 2),
                    np.mean((cst - Ro) ** 2) / np.mean(Ro ** 2), np.mean(Ri ** 2)))
    r = np.array(res)
    return r.mean(0), (r[:, 1] < 1).mean()


def main(argc: int, *argv: str) -> int:
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    scen = {'label_offset_dominated': dict(sa=0.06, beta=0.03, gamma=0.0, se=0.05),
            'physical_camera_effect': dict(sa=0.01, beta=0.03, gamma=0.15, se=0.05),
            'mixed': dict(sa=0.04, beta=0.03, gamma=0.15, se=0.05),
            # calibrated to R01: between-domain share of y* ~ 0.1-0.2, within-domain predictable share ~ 0.3-0.5, heterogeneous slopes
            'V6_calibrated(slope_shift)': dict(sa=0.02, beta=0.04, sbeta=0.025, gamma=0.05, se=0.045, smu=0.4)}
    rows = []
    reps = 300
    for sname, sc in scen.items():
        for extrap in ((False, True) if sname != 'label_offset_dominated' else (False,)):
            for D in (2, 3, 5, 8, 13, 20, 40):
                acc = {}
                for _ in range(reps):
                    for k, (mo, mi) in fit_all(rng, D, 150, sc, extrapolate=extrap).items():
                        acc.setdefault(k, []).append((mo, mi))
                for k, v in acc.items():
                    v = np.array(v)
                    rows.append({'scenario': sname, 'test_camera_extrapolated': extrap, 'D_train_domains': D, 'method': k,
                                 'new_domain_mse': float(v[:, 0].mean()), 'in_domain_mse': float(v[:, 1].mean())})
    d = pd.DataFrame(rows)
    ident = d[d.method == 'identity'].set_index(['scenario', 'test_camera_extrapolated', 'D_train_domains'])
    d['new_domain_rel_rmse_vs_identity'] = [np.sqrt(r.new_domain_mse / ident.loc[(r.scenario, r.test_camera_extrapolated, r.D_train_domains)].new_domain_mse) - 1 for r in d.itertuples()]
    d['in_domain_rel_rmse_vs_identity'] = [np.sqrt(r.in_domain_mse / ident.loc[(r.scenario, r.test_camera_extrapolated, r.D_train_domains)].in_domain_mse) - 1 for r in d.itertuples()]
    d.to_csv(HERE / 'data' / 's3a_domain_shift.csv', index=False)

    rows2 = []
    for k in (3, 6, 10, 14, 17, 20):
        (r_in, r_out, r_const, mse_id), frac_improve = part2(rng, k)
        rows2.append({'foundation_features_k_of_20': k, 'identity_in_domain_mse': mse_id, 'head_in_domain_mse_ratio': r_in, 'head_new_domain_mse_ratio': r_out,
                      'constant_new_domain_mse_ratio': r_const, 'frac_new_domains_improved_by_head': frac_improve})
    d2 = pd.DataFrame(rows2); d2.to_csv(HERE / 'data' / 's3b_orthogonality.csv', index=False)

    # calibration check: between-domain variance share of y in each scenario (compare R01: 0.02-0.16)
    cal = []
    for sname, sc in scen.items():
        etas = []
        for _ in range(200):
            doms = [draw_domain(rng, 8) for _ in range(5)]
            ys = []
            for dm_ in doms:
                dm_['dbeta'] = rng.normal(0, sc.get('sbeta', 0.0))
                dm_['mu'] *= sc.get('smu', 1.0)
                ys.append(draw_views(rng, dm_, rng.normal(0, sc['sa']), 150, sc['beta'], sc['gamma'], sc['se'], 8)[3])
            allv = np.concatenate(ys)
            etas.append(np.mean([(y.mean() - allv.mean()) ** 2 for y in ys]) / allv.var())
        cal.append({'scenario': sname, 'eta2_between_domain_mean': float(np.mean(etas)), 'eta2_p10': float(np.percentile(etas, 10)), 'eta2_p90': float(np.percentile(etas, 90))})
    pd.DataFrame(cal).to_csv(HERE / 'data' / 's3a_calibration_eta2.csv', index=False)
    print(pd.DataFrame(cal).round(3).to_string())

    meths = ['constant', 'ERM_all(c,phi,style)', 'ERM_flex(c,phi,style,c*style)', 'ERM_phys(c,phi)', 'FE_within', 'hierarchical(FE+phi)', 'anchor(gamma=0.2)', 'oracle_transferable(beta,gamma known)']
    fig, axs = plt.subplots(1, 5, figsize=(25, 4.4))
    ax = [axs[0], axs[1], axs[2], axs[4], axs[3]]            # ax[3] = last panel (orthogonality), ax[4] = 4th panel
    panels = [('label_offset_dominated', False), ('physical_camera_effect', True), ('V6_calibrated(slope_shift)', False), ('V6_calibrated(slope_shift)', True)]
    for i, (sname, ex) in zip((0, 1, 2, 4), panels):
        for mth in meths:
            q = d[(d.scenario == sname) & (d.test_camera_extrapolated == ex) & (d.method == mth)]
            ax[i].semilogx(q.D_train_domains, 100 * q.new_domain_rel_rmse_vs_identity, 'o-', label=mth)
        ax[i].axhline(0, c='k', lw=0.7); ax[i].set_xlabel('number of training domains (one camera each)'); ax[i].set_ylabel('new-domain RMSE change vs identity [%]')
        ax[i].set_title(f'{sname}{" / test FOV extrapolated" if ex else ""}', fontsize=9)
    ax[0].legend(fontsize=6)
    ax[3].plot(d2.foundation_features_k_of_20, 100 * (np.sqrt(d2.head_in_domain_mse_ratio) - 1), 'o-', label='head, in-domain (new views)')
    ax[3].plot(d2.foundation_features_k_of_20, 100 * (np.sqrt(d2.head_new_domain_mse_ratio) - 1), 's-', label='head, new domain')
    ax[3].plot(d2.foundation_features_k_of_20, 100 * (np.sqrt(d2.constant_new_domain_mse_ratio) - 1), '^-', label='constant, new domain')
    ax[3].axhline(0, c='k', lw=0.7); ax[3].set_xlabel('features available to the foundation (k of 20)  [weak -> strong]'); ax[3].set_ylabel('RMSE change vs foundation [%]')
    ax[3].set_title('orthogonality principle: residual-head gains', fontsize=9); ax[3].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(HERE / 'figures' / 's3_domain_shift.png', dpi=130)
    pd.set_option('display.width', 250)
    print(d.pivot_table(index=['scenario', 'test_camera_extrapolated', 'method'], columns='D_train_domains', values='new_domain_rel_rmse_vs_identity').mul(100).round(1).to_string())
    print(d.pivot_table(index=['scenario', 'test_camera_extrapolated', 'method'], columns='D_train_domains', values='in_domain_rel_rmse_vs_identity').mul(100).round(1).to_string())
    print(d2.round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
