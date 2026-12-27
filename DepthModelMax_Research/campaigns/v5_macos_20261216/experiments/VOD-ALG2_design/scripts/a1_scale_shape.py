import json, math, sys
import numpy as np, pandas as pd
E = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/'
dirs = {'vitl': E+'VOD-E018_ladder_eval/L1200_dev', 'vitb': E+'VOD-E018_ladder_eval/B1200_dev',
        'wbc': E+'VOD-E018_wbc_eval/vitl-W2401_dev', 'wridge': E+'VOD-E018_ladder_eval/vitl-W2401+ridge_dev',
        'meanC': E+'VOD-E018_ladder_eval/vitl-F9r101w_dev', 'ps': E+'VOD-E018_ladder_eval/vitl-F9r101w+ps_dev',
        'psc': E+'VOD-E018_ladder_eval/vitl-F9r101w+psc_dev', 'pswf': E+'VOD-E018_wbc_eval/vitl-F9r101w+ps+rma7b4c1693e_dev'}
def bin_counts(n, q): return np.diff(np.round(np.linspace(0, n, q + 1)).astype(np.int64))
def curve(means, n, g):
    means = np.asarray(means, float); w = bin_counts(n, len(means)) / n
    return float(np.abs(np.exp(g) * means - 1.0) @ w)
pi, sk = {}, {}
for k, d in dirs.items():
    df = pd.read_csv(d + '/per_image.csv'); df = df[(df.split == 'dev_select')]
    pi[k] = df.set_index(['id', 'mode'])
    s = {}
    for line in open(d + '/sketch.jsonl'):
        j = json.loads(line)
        if j['split'] == 'dev_select': s[(j['id'], j['mode'])] = (np.array(j['r']), j['n'])
    sk[k] = s
L = pi['vitl']
def pooled(vals_m, vals_l, fam):
    # equal-weight over families of log(mean_m / mean_l), frame weighting
    out = {}
    for f in sorted(set(fam)):
        m = fam == f
        out[f] = 100 * math.log(vals_m[m].mean() / vals_l[m].mean())
    return np.mean(list(out.values())), out
res = {}
for mode in ['U', 'K']:
    for k in ['wbc', 'wridge', 'meanC', 'ps', 'psc', 'pswf', 'vitb']:
        M = pi[k]
        ids = [i for (i, md) in L.index if md == mode and L.loc[(i, md), 'status'] == 'ok' and (i, md) in M.index and M.loc[(i, md), 'status'] == 'ok']
        fam = np.array([L.loc[(i, mode), 'family'] for i in ids])
        lr = lambda col, src: np.array([src.loc[(i, mode), col] for i in ids], float)
        rawL, rawM = lr('raw_absrel', L), lr('raw_absrel', M)
        orL, orM = lr('oracle_absrel', L), lr('oracle_absrel', M)
        dlms = lr('log_metric_scale', M) - lr('log_metric_scale', L)      # GT-free: scale-head (CLS path) change
        dsi = lr('s_i', M) - lr('s_i', L)                                  # change in oracle correction (diagnostic)
        dshape_glob = -dsi - dlms                                          # global-scale change NOT from scale head
        cf_swap = np.array([curve(*sk[k][(i, mode)], lr('log_metric_scale', L)[j] - lr('log_metric_scale', M)[j]) for j, i in enumerate(ids)])
        cf_scaleonly = np.array([curve(*sk['vitl'][(i, mode)], dlms[j]) for j, i in enumerate(ids)])
        # sanity: curve at 0 reproduces raw
        chk = np.max(np.abs(np.array([curve(*sk[k][(i, mode)], 0.0) for i in ids]) - rawM))
        p_raw, fr = pooled(rawM, rawL, fam); p_or, _ = pooled(orM, orL, fam)
        p_swap, fs = pooled(cf_swap, rawL, fam); p_so, _ = pooled(cf_scaleonly, rawL, fam)
        # absolute (not log) family-mean differences, pooled equal weight
        def absd(a, b): return np.mean([ (a[fam==f].mean()-b[fam==f].mean()) for f in sorted(set(fam))])
        res[(mode, k)] = dict(n=len(ids), raw_lp=p_raw, oracle_lp=p_or, swapscale_lp=p_swap, scaleonly_lp=p_so,
            d_raw_abs=absd(rawM, rawL), d_or_abs=absd(orM, orL), rawL=np.mean([rawL[fam==f].mean() for f in sorted(set(fam))]),
            orL=np.mean([orL[fam==f].mean() for f in sorted(set(fam))]),
            dlms_mean=dlms.mean()*100, dlms_rms=np.sqrt((dlms**2).mean())*100, dlms_sd=dlms.std()*100,
            dsi_mean=dsi.mean()*100, dsi_rms=np.sqrt((dsi**2).mean())*100,
            dshape_mean=dshape_glob.mean()*100, dshape_rms=np.sqrt((dshape_glob**2).mean())*100,
            corr_dlms_dsi=float(np.corrcoef(dlms, -dsi)[0,1]), sketch_chk=chk,
            fam_raw={f: round(v, 2) for f, v in fr.items()}, fam_swap={f: round(v, 2) for f, v in fs.items()})
for (mode, k), r in res.items():
    print(mode, k, ' '.join(f'{a}={b:.3f}' if isinstance(b, float) else f'{a}={b}' for a, b in r.items()))
json.dump({f'{m}|{k}': v for (m, k), v in res.items()}, open('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/a1_scale_shape.json', 'w'), indent=1, default=float)
