# Line 735: chance (swap) null of the 18 runs, joint band, single percentile intervals,
# calibration of widened intervals (kappa), synthetic coverage of a made-up 10% gain.
# Method: paper S9 text + pre-run RULES of X29c (null, band) and X29e (widening, kappa, synthetic plant).
import importlib.util
import json
import sys
import time
import numpy as np
from scipy import stats

HERE = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N7_tableS8_a'
spec = importlib.util.spec_from_file_location('core', HERE + '/core.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
SETS = core.SETS
KGRID = np.round(np.arange(0.70, 3.0001, 0.05), 2)


def fac(P):
    return np.sqrt(P / (P - 1)) * stats.t.ppf(.975, P - 1) / stats.norm.ppf(.975)


def main(argc, *argv):
    rep = argv[1] if argc > 1 else 'A'
    seed_mask, seed_draw, seed_syn = {'A': (20261225, 20261223, 20261227), 'B': (31000, 32000, 33000)}[rep]
    t0 = time.time()
    D = core.load()
    Ps = np.array([D['sets'][s]['P'] for s in SETS])
    f = np.array([fac(P) for P in Ps])
    runs = core.RUNS18
    # place means, cut, U: column 0 = MoGe-2, 1..18 the runs
    cols = ['moge2'] + runs
    PM = {s: np.stack([core.place_means(D, np.abs(D['cols']['cut:' + r]))[s] for r in cols], axis=1) for s in SETS}
    # fixed draws, B = 10,000, row 0 = data
    B = 10000
    W = core.draws(D, lambda j: np.random.default_rng([seed_draw, j]), B, row0=True)
    nfam = 400
    nk = len(KGRID)
    err_pct = np.zeros((nk, nfam, 18), bool)   # percentile interval excludes 0
    fam_joint = np.zeros(nfam, bool)
    err_stud = np.zeros((nfam, 18), bool)
    for i in range(nfam):
        rng = np.random.default_rng([seed_mask, i])
        A = {}
        R = {}
        S0 = {}
        Sd = {}
        for j, s in enumerate(SETS):
            mask = rng.random(Ps[j]) < 0.5
            ref = PM[s][:, [0]]
            run = PM[s][:, 1:]
            a = np.where(mask[:, None], ref, run)
            r = np.where(mask[:, None], run, ref)
            M = np.concatenate([a, r], axis=1)  # P x 36
            SS = (W[s] @ M) / Ps[j]            # (B) x 36
            S0[s] = SS[0]
            Sd[s] = SS - SS[0]
        # usual (kappa grid; m_s = max(1, kappa f_s))
        for ki, k in enumerate(KGRID):
            m = np.maximum(1.0, k * f)
            tot = sum(S0[s] + m[j] * Sd[s] for j, s in enumerate(SETS)) / 7.0
            g = 100 * (1 - tot[:, :18] / tot[:, 18:])
            lo, hi = np.percentile(g, [2.5, 97.5], axis=0)
            err_pct[ki, i] = (lo > 0) | (hi < 0)
        # joint band (studentized max-T) and studentized single, unwidened
        tot = sum(S0[s] + Sd[s] for s in SETS) / 7.0
        g = 100 * (1 - tot[:, :18] / tot[:, 18:])
        g0 = g[0]
        se = g.std(axis=0, ddof=1)
        T = (g - g0) / se
        cj = np.percentile(np.abs(T).max(axis=1), 95)
        fam_joint[i] = bool(np.any((g0 - cj * se > 0) | (g0 + cj * se < 0)))
        cs = np.percentile(np.abs(T), 95, axis=0)
        err_stud[i] = (g0 - cs * se > 0) | (g0 + cs * se < 0)
        if i % 50 == 0:
            print('family', i, round(time.time() - t0, 1), flush=True)
    e_k = err_pct.mean(axis=(1, 2))
    ok = np.where(e_k <= 0.05)[0]
    kstar = float(KGRID[ok[0]]) if len(ok) else None
    res = dict(rep=rep, seeds=dict(mask=seed_mask, draws=seed_draw, synthetic=seed_syn), B=B, nfam=nfam,
               f=dict(zip(SETS, f.tolist())), usual_pct_error=float(e_k[0] if KGRID[0] * f.max() <= 1 else np.nan),
               usual_pct_error_count=int(err_pct[0].sum()),
               joint_family_error=float(fam_joint.mean()), joint_family_count=int(fam_joint.sum()),
               stud_single_error=float(err_stud.mean()),
               err_by_kappa=dict(zip([float(k) for k in KGRID], e_k.tolist())), kappa=kstar)
    if kstar is not None:
        ki = int(ok[0])
        res['m_at_kappa'] = dict(zip(SETS, np.maximum(1.0, kstar * f).tolist()))
        res['sets_widened'] = [s for s, v in zip(SETS, np.maximum(1.0, kstar * f)) if v > 1]
        res['err_at_kappa_per_run'] = dict(zip(runs, err_pct[ki].mean(axis=0).tolist()))
    print('null done', round(time.time() - t0, 1), res['usual_pct_error'], res['joint_family_error'], kstar, flush=True)
    # synthetic plant: true gain 10% (X29e R3)
    lm = {s: PM[s][:, 0] for s in SETS}
    ma = {s: PM[s][:, 1 + runs.index('metricanything_pointmap')] for s in SETS}
    mu = np.array([lm[s].mean() for s in SETS])
    sig = np.array([np.log(lm[s]).std(ddof=1) for s in SETS])
    tau = np.minimum(np.array([np.log(ma[s] / lm[s]).std(ddof=1) for s in SETS]), 0.47)
    cov_u = np.zeros(400, bool)
    cov_c = np.zeros(400, bool)
    mk = np.maximum(1.0, (kstar if kstar else 1.0) * f)
    for i in range(400):
        rng = np.random.default_rng([seed_syn, i])
        S0 = {}
        Sd = {}
        for j, s in enumerate(SETS):
            z = rng.standard_normal(Ps[j])
            eps = rng.laplace(0.0, 1 / np.sqrt(2), Ps[j])
            b = mu[j] * np.exp(sig[j] * z - sig[j] ** 2 / 2)
            a = 0.9 * b * np.exp(tau[j] * eps) * (1 - tau[j] ** 2 / 2)
            SS = (W[s] @ np.stack([a, b], axis=1)) / Ps[j]
            S0[s] = SS[0]
            Sd[s] = SS - SS[0]
        for mm, cov in ((np.ones(7), cov_u), (mk, cov_c)):
            tot = sum(S0[s] + mm[j] * Sd[s] for j, s in enumerate(SETS)) / 7.0
            g = 100 * (1 - tot[:, 0] / tot[:, 1])
            lo, hi = np.percentile(g, [2.5, 97.5])
            cov[i] = lo <= 10.0 <= hi
    res['synthetic'] = dict(mu=mu.tolist(), sigma=sig.tolist(), tau=tau.tolist(),
                            coverage_usual=float(cov_u.mean()), coverage_calibrated=float(cov_c.mean()))
    print('synthetic', res['synthetic']['coverage_usual'], res['synthetic']['coverage_calibrated'], round(time.time() - t0, 1))
    with open(HERE + '/partC_%s.json' % rep, 'w') as fo:
        json.dump(res, fo, indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
