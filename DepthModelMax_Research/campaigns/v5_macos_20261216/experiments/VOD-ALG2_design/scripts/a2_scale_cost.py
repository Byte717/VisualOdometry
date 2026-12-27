"""N1/N3: scale-channel cost of the teacher's own error field and realistic scale repairs (diagnostic; reads the
registered E018 rows only; no new GT access)."""
import json, math
import numpy as np, pandas as pd
E = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/'
dirs = {'vitl': E+'VOD-E018_ladder_eval/L1200_dev', 'wridge': E+'VOD-E018_ladder_eval/vitl-W2401+ridge_dev',
        'ps': E+'VOD-E018_ladder_eval/vitl-F9r101w+ps_dev', 'pswf': E+'VOD-E018_wbc_eval/vitl-F9r101w+ps+rma7b4c1693e_dev',
        'wbc': E+'VOD-E018_wbc_eval/vitl-W2401_dev', 'meanC': E+'VOD-E018_ladder_eval/vitl-F9r101w_dev'}
def bin_counts(n, q): return np.diff(np.round(np.linspace(0, n, q + 1)).astype(np.int64))
def curve(means, n, g):
    means = np.asarray(means, float); w = bin_counts(n, len(means)) / n
    g = np.atleast_1d(g)
    return np.abs(np.exp(g)[:, None] * means[None, :] - 1.0) @ w
pi, sk = {}, {}
for k, d in dirs.items():
    df = pd.read_csv(d + '/per_image.csv'); df = df[df.split == 'dev_select']; pi[k] = df.set_index(['id', 'mode'])
    sk[k] = {}
    for line in open(d + '/sketch.jsonl'):
        j = json.loads(line)
        if j['split'] == 'dev_select': sk[k][(j['id'], j['mode'])] = (np.array(j['r']), j['n'])
out = {}
for mode in ['U', 'K']:
    L = pi['vitl']
    ids = [i for (i, md) in L.index if md == mode and L.loc[(i, md), 'status'] == 'ok']
    fam = np.array([L.loc[(i, mode), 'family'] for i in ids]); grp = np.array([L.loc[(i, mode), 'group'] for i in ids])
    F = sorted(set(fam))
    rawL = np.array([L.loc[(i, mode), 'raw_absrel'] for i in ids])
    # teacher slope beta_x = d AbsRel / d eps at 0 = mean(r sgn(r-1)) ; from sketch
    beta = np.array([float(np.sum(bin_counts(sk['vitl'][(i, mode)][1], len(sk['vitl'][(i, mode)][0])) / sk['vitl'][(i, mode)][1]
                     * sk['vitl'][(i, mode)][0] * np.sign(sk['vitl'][(i, mode)][0] - 1))) for i in ids])
    siL = np.array([L.loc[(i, mode), 's_i'] for i in ids])
    fam_stats = {f: dict(n=int((fam == f).sum()), rawL=rawL[fam == f].mean(), s_i_mean=100*siL[fam == f].mean(),
                         s_i_sd=100*siL[fam == f].std(), beta_mean=beta[fam == f].mean(), beta_rms=np.sqrt((beta[fam == f]**2).mean()),
                         lp_per_lp_first_order=beta[fam == f].mean()/rawL[fam == f].mean()) for f in F}
    # pooled lp of a uniform global log-scale offset eps on the teacher (cost curve)
    grid = np.linspace(-0.10, 0.10, 21)
    C = np.stack([curve(*sk['vitl'][(i, mode)], grid) for i in ids])          # (n, G)
    lp_eps = np.mean([100*np.log(C[fam == f].mean(0)/rawL[fam == f].mean()) for f in F], axis=0)
    # random per-frame eps ~ N(b, s^2): expected pooled lp (MC, fixed seed)
    rng = np.random.default_rng(0)
    def lp_bs(b, s, reps=200):
        vals = []
        for _ in range(reps):
            e = b + s * rng.standard_normal(len(ids))
            a = np.array([curve(*sk['vitl'][(i, mode)], e[j])[0] for j, i in enumerate(ids)])
            vals.append(np.mean([100*np.log(a[fam == f].mean()/rawL[fam == f].mean()) for f in F]))
        return float(np.mean(vals)), float(np.std(vals))
    tab = {}
    for b, s in [(0, 0.02), (0, 0.03), (0, 0.05), (0.02, 0), (-0.02, 0), (0.035, 0.05), (0.035, 0), (0.0056, 0.034), (0, 0.034)]:
        tab[f'b={b:+.4f},s={s:.3f}'] = lp_bs(b, s, reps=60 if s > 0 else 1)
    # realistic scale repairs on model rows: (a) constant bias removed, leave-one-group-out; (b) affine LOGO
    rep = {}
    for k in ['wridge', 'pswf', 'ps', 'wbc', 'meanC']:
        M = pi[k]
        ok = [j for j, i in enumerate(ids) if (i, mode) in M.index and M.loc[(i, mode), 'status'] == 'ok']
        lmsM = np.array([M.loc[(ids[j], mode), 'log_metric_scale'] for j in ok]); lmsL = np.array([L.loc[(ids[j], mode), 'log_metric_scale'] for j in ok])
        g = grp[ok]; fm = fam[ok]; rL = rawL[ok]
        d = lmsM - lmsL
        corr_const = np.zeros(len(ok)); corr_aff = np.zeros(len(ok)); corr_fam = np.zeros(len(ok))
        for gg in set(g):
            tr = g != gg; te = g == gg
            corr_const[te] = -d[tr].mean()
            A = np.vstack([lmsM[tr], np.ones(tr.sum())]).T; coef = np.linalg.lstsq(A, lmsL[tr], rcond=None)[0]
            corr_aff[te] = coef[0]*lmsM[te] + coef[1] - lmsM[te]
            for ff in set(fm[te]):
                m2 = tr & (fm == ff); t2 = te & (fm == ff)
                corr_fam[t2] = -d[m2].mean()
        def lp_of(corr):
            a = np.array([curve(*sk[k][(ids[j], mode)], corr[q])[0] for q, j in enumerate(ok)])
            return float(np.mean([100*np.log(a[fm == f].mean()/rL[fm == f].mean()) for f in F]))
        rep[k] = dict(n=len(ok), raw=lp_of(np.zeros(len(ok))), const_logo=lp_of(corr_const), fam_const_logo=lp_of(corr_fam),
                      affine_logo=lp_of(corr_aff), swap=lp_of(lmsL - lmsM), const_insample=lp_of(-d.mean()*np.ones(len(ok))),
                      resid_rms_const=100*np.sqrt(((d + corr_const)**2).mean()), resid_rms_aff=100*np.sqrt(((d + corr_aff)**2).mean()),
                      d_mean=100*d.mean(), d_rms=100*np.sqrt((d**2).mean()),
                      d_fam_mean={f: round(100*d[fm == f].mean(), 2) for f in F})
    out[mode] = dict(fam=fam_stats, lp_eps={f'{e:+.2f}': round(float(v), 2) for e, v in zip(grid, lp_eps)}, lp_bs=tab, repairs=rep,
                     teacher_lms_sd=100*float(np.std([L.loc[(i, mode), 'log_metric_scale'] for i in ids])))
json.dump(out, open('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/a2_scale_cost.json', 'w'), indent=1, default=float)
for mode in out:
    print('==', mode); print(json.dumps(out[mode], indent=0, default=lambda x: round(float(x), 3))[:4000])
