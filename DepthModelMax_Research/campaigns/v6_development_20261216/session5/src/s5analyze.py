"""S5 Phase 2 analysis: pre-registered usefulness criteria C1-C4, decomposition of cross-view residuals, tables with cluster bootstrap CIs (clusters = AV2 logs / ETH3D scenes).
Usage: s5analyze.py  -> tables/phase2_*.json + tables/phase2_summary.md"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import s5common as S

AGRID = np.round(np.arange(-0.4, 0.401, 0.05), 2)
FOUND = [('A.vitb', 'all'), ('A.vitl', 'diag'), ('foundationgeo', 'diag')]
RNG = np.random.default_rng(0)


def load(f, subset):
    p = S.S5 / 'experiments' / f'diag_{f}_{subset}.jsonl'
    if not p.exists():
        return None
    return pd.DataFrame([json.loads(l) for l in p.read_text().splitlines()])


def boot_corr(x, y, groups, n=1000):
    g = np.unique(groups)
    if len(g) < 8:
        return None
    idx = {k: np.where(groups == k)[0] for k in g}
    out = []
    for _ in range(n):
        ids = np.concatenate([idx[k] for k in RNG.choice(g, len(g))])
        if np.std(x[ids]) > 0 and np.std(y[ids]) > 0:
            out.append(np.corrcoef(x[ids], y[ids])[0, 1])
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def est_stats(g, col):
    ok = g[np.isfinite(g[col])]
    x, y = ok[col].values, ok.y_star_A.values
    c = float(np.corrcoef(x, y)[0, 1]) if len(ok) > 5 and np.std(x) > 0 else float('nan')
    slope_est_on_true = float(np.polyfit(y, x, 1)[0]) if len(ok) > 5 else float('nan')           # calibration slope: estimate regressed on truth
    mean_pred_err = float(np.median(np.abs(y - y.mean())))
    return {'n': int(len(ok)), 'corr': c, 'corr_ci': boot_corr(x, y, ok.group.values), 'calib_slope_est_on_true': slope_est_on_true, 'median_abs_err': float(np.median(np.abs(x - y))),
            'median_abs_err_dataset_mean_predictor': mean_pred_err, 'sd_est': float(np.std(x)), 'sd_ystar': float(np.std(y)), 'C2_pass': bool(np.median(np.abs(x - y)) <= 0.7 * np.std(y))}


def absrel_at(row_grid, y):
    return float(np.interp(np.clip(y, AGRID[0], AGRID[-1]), AGRID, row_grid))


def c3(g, col):
    """Label-free correction e^{y_hat}: mean AbsRel (group-cluster bootstrap) vs raw (=grid at 0) and vs leave-group-out constant."""
    g = g[np.isfinite(g[col])].reset_index(drop=True)
    grids = np.stack(g.absrel_grid.values)
    raw = grids[:, 8]                                                                  # AGRID[8] == 0.0
    mod = np.array([absrel_at(grids[i], g[col].iloc[i]) for i in range(len(g))])
    cst = np.zeros(len(g))
    for grp in g.group.unique():
        m = (g.group == grp).values
        best = AGRID[np.argmin(grids[~m].mean(0))] if (~m).sum() > 0 else 0.0
        cst[m] = [absrel_at(grids[i], best) for i in np.where(m)[0]]
    groups = g.group.values
    ug = np.unique(groups)
    idx = {k: np.where(groups == k)[0] for k in ug}
    def agg(ids, a, b):
        return a[ids].mean() / b[ids].mean() - 1
    allid = np.arange(len(g))
    out = {'rel_vs_raw': float(agg(allid, mod, raw)), 'rel_const_vs_raw': float(agg(allid, cst, raw)), 'rel_vs_const': float(agg(allid, mod, cst)), 'n_groups': int(len(ug))}
    if len(ug) >= 8:
        bs = {k: [] for k in ('raw', 'const')}
        for _ in range(1000):
            ids = np.concatenate([idx[k] for k in RNG.choice(ug, len(ug))])
            bs['raw'].append(agg(ids, mod, raw)); bs['const'].append(agg(ids, mod, cst))
        out['rel_vs_raw_ci'] = [float(np.percentile(bs['raw'], 2.5)), float(np.percentile(bs['raw'], 97.5))]
        out['rel_vs_const_ci'] = [float(np.percentile(bs['const'], 2.5)), float(np.percentile(bs['const'], 97.5))]
    return out


def decomposition(dfs):
    rows = []
    for f, df in dfs.items():
        for ds in ('av2', 'eth3d'):
            gU = df[(df.dataset == ds) & (df.regime == 'U')]
            gK = df[(df.dataset == ds) & (df.regime == 'K')]
            if len(gU) < 5:
                continue
            raw2 = (gU.rho_raw_rms ** 2).median()
            sU = (gU.rho_scale_removed_rms ** 2).median()
            sK = (gK.rho_scale_removed_rms ** 2).median()
            fl = np.log(gU.focal_u / gU.f_true)
            rows.append({'foundation': f, 'dataset': ds, 'n_pairs': int(len(gU)), 'rho_raw_rms_U_median': float(np.sqrt(raw2)), 'rho_scale_removed_rms_U': float(np.sqrt(sU)), 'rho_scale_removed_rms_K': float(np.sqrt(sK)),
                         'frac_scale': float(1 - sU / raw2), 'frac_focal_U_minus_K': float(max(sU - sK, 0) / raw2), 'frac_local': float(sK / raw2),
                         'ystar_U_mean': float(gU.y_star_A.mean()), 'ystar_U_sd': float(gU.y_star_A.std()), 'ystar_K_mean': float(gK.y_star_A.mean()), 'ystar_K_sd': float(gK.y_star_A.std()),
                         'focal_log_err_mean': float(fl.mean()), 'focal_log_err_sd': float(fl.std()), 'corr_focalerr_ystarU': float(np.corrcoef(fl, gU.y_star_A)[0, 1]),
                         'absrel_raw_U': float(gU.absrel_raw.mean()), 'absrel_oracle_U': float(gU.absrel_oracle.mean()), 'absrel_raw_K': float(gK.absrel_raw.mean()), 'absrel_oracle_K': float(gK.absrel_oracle.mean())})
    return rows


def main(argc, *argv):
    dfs = {f: d for f, s in FOUND if (d := load(f, s)) is not None}
    res = {'criteria': {}, 'decomposition': decomposition(dfs)}
    for f, df in dfs.items():
        for ds in ('av2', 'eth3d'):
            for reg in ('U', 'K'):
                g = df[(df.dataset == ds) & (df.regime == reg)]
                if len(g) < 20:
                    continue
                inf = g[(np.sqrt(g.sens_tz_over_z ** 2 + g.lateral_over_z ** 2) >= 0.1)] if ds == 'eth3d' else g[g.sens_tz_over_z >= 0.05]
                key = f'{f}|{ds}|{reg}'
                res['criteria'][key] = {'n_pairs': int(len(g)), 'n_groups': int(g.group.nunique()), 'n_informative': int(len(inf)), 'groups_informative': int(inf.group.nunique())}
                for lab, gg in (('all', g), ('informative', inf)):
                    if len(gg) < 20:
                        continue
                    res['criteria'][key][lab] = {'common_scale_prereg': {**est_stats(gg, 'y_hat'), 'C3': c3(gg, 'y_hat')}, 'two_scale_exploratory': {**est_stats(gg, 'y_hat2_A'), 'C3': c3(gg, 'y_hat2_A')}}
    (S.S5 / 'tables' / 'phase2_results.json').write_text(json.dumps(res, indent=1, default=float))
    L = ['| foundation | data | regime | pairs (groups) | estimator | informative-subset corr [CI] | calib. slope | med abs err vs mean-predictor | C1 | C2 | AbsRel vs raw [CI] | vs constant [CI] | C3 |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for key, v in res['criteria'].items():
        f, ds, reg = key.split('|')
        gg = v.get('informative')
        if not gg:
            continue
        for en, nm in (('common_scale_prereg', 'common scale (pre-reg.)'), ('two_scale_exploratory', 'two-scale (post-hoc)')):
            e = gg[en]
            ci = e['corr_ci']
            c1 = e['corr'] >= 0.5 and 0.5 <= e['calib_slope_est_on_true'] <= 1.5 and (ci is None or ci[0] > 0)
            c3d = e['C3']
            c3p = c3d['rel_vs_raw'] <= -0.05 and c3d['rel_vs_const'] < 0 and (c3d.get('rel_vs_const_ci', [0, 1])[1] < 0)
            L.append(f"| {f} | {ds} | {reg} | {v['n_informative']} ({v['groups_informative']}) | {nm} | {e['corr']:.2f} {('[%.2f, %.2f]' % tuple(ci)) if ci else '[n/a: <8 scenes]'} | {e['calib_slope_est_on_true']:.2f} | "
                     f"{e['median_abs_err']:.3f} vs {e['median_abs_err_dataset_mean_predictor']:.3f} | {'pass' if c1 else 'FAIL'} | {'pass' if e['C2_pass'] else 'FAIL'} | {100 * c3d['rel_vs_raw']:+.1f}% {('[%+.1f, %+.1f]' % tuple(100 * np.array(c3d['rel_vs_raw_ci']))) if 'rel_vs_raw_ci' in c3d else ''} | "
                     f"{100 * c3d['rel_vs_const']:+.1f}% {('[%+.1f, %+.1f]' % tuple(100 * np.array(c3d['rel_vs_const_ci']))) if 'rel_vs_const_ci' in c3d else ''} | {'pass' if c3p else 'FAIL'} |")
    (S.S5 / 'tables' / 'phase2_criteria.md').write_text('\n'.join(L))
    print('\n'.join(L))
    print(json.dumps(res['decomposition'], indent=1))
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
