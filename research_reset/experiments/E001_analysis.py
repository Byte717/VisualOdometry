"""E001 analysis: aggregates records_*.jsonl into tables, a reproduction check against V5 D001, the scale/shape
decomposition, the scale-geometry coupling test, model error correlation, zoom consistency and latency."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.evaluation.metrics import composite  # noqa: E402

E = ROOT / 'research_reset' / 'experiments' / 'E001_foundation_diagnostics'
V5D001 = ROOT / 'DepthModelMax_Research' / 'campaigns' / 'v5_macos_20261216' / 'experiments' / 'D001_main' / 'records.jsonl'
DOMAINS = ['nyu', 'diode_indoor', 'eth3d', 'kitti', 'diode_outdoor']
V5NAME = {'moge2_vitb': 'A.vitb', 'moge2_vitl': 'A.vitl'}


def load(name):
    return [json.loads(l) for l in (E / f'records_{name}.jsonl').read_text().splitlines() if l.strip()]


def ols(y, X):
    X = np.column_stack([np.ones(len(y))] + X)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = resid @ resid / (len(y) - X.shape[1])
    cov = s2 * np.linalg.inv(X.T @ X)
    return beta, np.sqrt(np.diag(cov)), 1 - resid.var() / y.var()


def main(argc: int, *argv: str) -> int:
    out = {}
    from research_reset.data import interface as DI
    allowed = {f'{d}_{i:03d}' for d, i, _ in DI.V5Cohort(exclude_locked=True).index()}
    recs_all = {n: load(n) for n in ('moge2_vitb', 'moge2_vitl')}
    # Decision-relevant numbers exclude the 9 ETH3D images in V6-locked scenes; the reproduction check against the
    # pre-V6 V5 D001 run uses all 200 images because D001 did.
    recs = {n: [r for r in v if r['sample_id'] in allowed] for n, v in recs_all.items()}
    out['n_images_used'] = len(next(iter(recs.values())))
    v5 = {}
    if V5D001.exists():
        for l in V5D001.read_text().splitlines():
            r = json.loads(l)
            if r.get('excluded'):
                continue
            for mn, mv in r['models'].items():
                for cam in ('unknown', 'known'):
                    fm = mv.get(cam, {}).get('final_metrics')
                    if fm:
                        v5[(mn, cam, f"{r['domain']}_{r['index']:03d}")] = fm['abs_rel']
    lines = []
    for name, rows in recs.items():
        res = {}
        for tok in ('t1800', 't1200'):
            for cam in ('U', 'K'):
                per = {}
                for d in DOMAINS:
                    v = [r[tok][cam]['metrics'] for r in rows if r['domain'] == d and r[tok].get(cam, {}).get('metrics')]
                    per[d] = {k: float(np.mean([m[k] for m in v if k in m])) for k in
                              ('abs_rel', 'absrel_opt', 'aligned_abs_rel', 'rmse', 'log_rmse', 'silog', 'd1', 'd2', 'd3', 'sq_rel',
                               'edge_abs_rel', 'edge_abs_rel_aligned', 'edge_f1', 'scale_share', 'coverage')}
                    per[d]['mean_abs_y_star'] = float(np.mean([abs(m['y_star']) for m in v]))
                    per[d]['mean_y_star'] = float(np.mean([m['y_star'] for m in v]))
                    per[d]['n'] = len(v)
                res[f'{tok}_{cam}'] = {'per_domain': per, 'composite_abs_rel': composite({d: per[d]['abs_rel'] for d in DOMAINS}),
                                       'composite_absrel_opt': composite({d: per[d]['absrel_opt'] for d in DOMAINS}),
                                       'composite_aligned': composite({d: per[d]['aligned_abs_rel'] for d in DOMAINS})}
        # Reproduction check vs V5 D001 (same cohort, same protocol: short side 384, 1800 tokens).
        rep = {}
        for cam, vcam in (('U', 'unknown'), ('K', 'known')):
            a, b = [], []
            for r in recs_all[name]:
                k = (V5NAME[name], vcam, r['sample_id'])
                if k in v5 and r['t1800'].get(cam, {}).get('metrics'):
                    a.append(r['t1800'][cam]['metrics']['abs_rel']); b.append(v5[k])
            if a:
                a, b = np.array(a), np.array(b)
                rep[cam] = {'n': len(a), 'max_abs_diff': float(np.abs(a - b).max()), 'median_abs_diff': float(np.median(np.abs(a - b))),
                            'mean_new': float(a.mean()), 'mean_v5': float(b.mean())}
        res['reproduction_vs_V5_D001'] = rep
        # Coupling test (U, 1200 tokens): y* ~ domain FE + log_med_zrel + predicted log scale.
        coup = {}
        for tok in ('t1200', 't1800'):
            ys, zr, ls, dom = [], [], [], []
            for r in rows:
                u = r[tok]['U']
                if u.get('metrics') and u.get('log_med_zrel') is not None:
                    ys.append(u['metrics']['y_star']); zr.append(u['log_med_zrel']); ls.append(r[tok]['log_scale_pred']); dom.append(r['domain'])
            ys, zr, ls, dom = map(np.array, (ys, zr, ls, dom))
            fe = [(dom == d).astype(float) for d in DOMAINS[1:]]
            # within-domain demeaned correlations
            def dm(x):
                y = x.copy()
                for d in DOMAINS:
                    y[dom == d] -= x[dom == d].mean()
                return y
            beta, se, r2 = ols(ys, fe + [dm(zr), dm(ls)])
            coup[tok] = {'n': int(len(ys)), 'sd_log_med_zrel_within_domain': float(dm(zr).std()),
                         'sd_log_scale_pred_within_domain': float(dm(ls).std()), 'sd_y_star_within_domain': float(dm(ys).std()),
                         'corr_ystar_zrel_within': float(np.corrcoef(dm(ys), dm(zr))[0, 1]),
                         'corr_ystar_logscale_within': float(np.corrcoef(dm(ys), dm(ls))[0, 1]),
                         'corr_zrel_logscale_within': float(np.corrcoef(dm(zr), dm(ls))[0, 1]),
                         'ols_beta_zrel': float(beta[-2]), 'ols_se_zrel': float(se[-2]),
                         'ols_beta_logscale': float(beta[-1]), 'ols_se_logscale': float(se[-1]), 'ols_r2_with_FE': float(r2),
                         'per_domain_corr_ystar_zrel': {d: float(np.corrcoef(ys[dom == d], zr[dom == d])[0, 1]) for d in DOMAINS}}
        res['coupling'] = coup
        # Focal: predicted vs true (U), and relation to y*.
        fr = [(r['t1800']['U']['focal_rel'], r['focal_gt_rel'], r['t1800']['U']['metrics']['y_star'], r['domain']) for r in rows]
        lf = np.array([math.log(a / b) for a, b, _, _ in fr]); y = np.array([c for _, _, c, _ in fr]); dd = np.array([d for *_, d in fr])
        res['focal'] = {d: {'mean_log_focal_err': float(lf[dd == d].mean()), 'sd': float(lf[dd == d].std()),
                            'corr_with_ystar': float(np.corrcoef(lf[dd == d], y[dd == d])[0, 1])} for d in DOMAINS}
        # Zoom consistency.
        zc = {}
        for cam in ('U', 'K'):
            dl = [(r['zoom1.5'][cam]['delta'], r['domain']) for r in rows if r.get('zoom1.5', {}).get(cam)]
            if dl:
                arr = np.array([a for a, _ in dl]); dd2 = np.array([b for _, b in dl])
                zc[cam] = {'n': len(arr), 'mean_delta': float(arr.mean()), 'mean_abs_delta': float(np.abs(arr).mean()),
                           'per_domain_mean_delta': {d: float(arr[dd2 == d].mean()) for d in DOMAINS}}
        res['zoom1.5'] = zc
        # Depth-bin residual (median-aligned log residual, pixel-weighted mean) for outdoor domains.
        bins = {}
        for d in DOMAINS:
            acc = {}
            for r in rows:
                m = r['t1800']['U']['metrics']
                for b in range(7):
                    if f'bin{b}_n' in m:
                        acc.setdefault(b, [0.0, 0])
                        acc[b][0] += m[f'bin{b}_resid_sum']; acc[b][1] += m[f'bin{b}_n']
            bins[d] = {b: (v[0] / v[1], v[1]) for b, v in sorted(acc.items())} if False else None
        for d in DOMAINS:
            acc = {}
            for r in rows:
                if r['domain'] != d:
                    continue
                m = r['t1800']['U']['metrics']
                for b in range(7):
                    if f'bin{b}_n' in m:
                        acc.setdefault(b, [0.0, 0])
                        acc[b][0] += m[f'bin{b}_resid_sum']; acc[b][1] += m[f'bin{b}_n']
            bins[d] = {str(b): {'mean_log_resid': v[0] / v[1], 'pixels': v[1]} for b, v in sorted(acc.items())}
        res['depth_bin_residual_U1800'] = bins
        lat = [r['t1800']['forward_s'] for r in rows[5:]]
        lat12 = [r['t1200']['forward_s'] for r in rows[5:]]
        res['latency_s_mps_fp32'] = {'t1800_median': float(np.median(lat)), 't1200_median': float(np.median(lat12)),
                                     'mps_driver_bytes_max': int(max(r['t1800']['mps_driver_bytes'] or 0 for r in rows))}
        out[name] = res
        a = res['t1800_U']; k = res['t1800_K']; a12 = res['t1200_U']
        lines.append(f"{name}: composite raw U {a['composite_abs_rel']:.4f} K {k['composite_abs_rel']:.4f} | t1200 U {a12['composite_abs_rel']:.4f}"
                     f" | oracle-scalar U {a['composite_absrel_opt']:.4f} | median-aligned U {a['composite_aligned']:.4f}")
        for d in DOMAINS:
            p = a['per_domain'][d]
            lines.append(f"   {d:14s} U absrel {p['abs_rel']:.4f} opt {p['absrel_opt']:.4f} share {p['scale_share']:.2f} |y*| {p['mean_abs_y_star']:.3f}"
                         f" bias {p['mean_y_star']:+.3f} edge {p['edge_abs_rel']:.3f}/{p['edge_abs_rel_aligned']:.3f} K {k['per_domain'][d]['abs_rel']:.4f}")
        lines.append(f"   reproduction vs V5 D001: {rep}")
        c = coup['t1200']
        lines.append(f"   coupling t1200: corr(y*,zrel)={c['corr_ystar_zrel_within']:+.2f} corr(y*,logs)={c['corr_ystar_logscale_within']:+.2f}"
                     f" corr(zrel,logs)={c['corr_zrel_logscale_within']:+.2f} beta_zrel={c['ols_beta_zrel']:+.3f}±{c['ols_se_zrel']:.3f}"
                     f" sd zrel {c['sd_log_med_zrel_within_domain']:.3f} sd logs {c['sd_log_scale_pred_within_domain']:.3f} sd y* {c['sd_y_star_within_domain']:.3f}")
        lines.append(f"   zoom1.5: {json.dumps(zc)}")
        lines.append(f"   latency: {res['latency_s_mps_fp32']}")
    # Cross-model error correlation (U, 1800): y* of ViT-B vs ViT-L.
    b = {r['sample_id']: r for r in recs['moge2_vitb']}; l = {r['sample_id']: r for r in recs['moge2_vitl']}
    ids = sorted(set(b) & set(l))
    yb = np.array([b[i]['t1800']['U']['metrics']['y_star'] for i in ids]); yl = np.array([l[i]['t1800']['U']['metrics']['y_star'] for i in ids])
    dom = np.array([b[i]['domain'] for i in ids])
    ens = {}
    for d in DOMAINS:
        k = dom == d
        ens[d] = {'corr_ystar_B_L': float(np.corrcoef(yb[k], yl[k])[0, 1])}
    out['cross_model'] = {'pooled_corr_ystar': float(np.corrcoef(yb, yl)[0, 1]), 'per_domain': ens}
    lines.append(f"cross-model corr(y*_B, y*_L) pooled {out['cross_model']['pooled_corr_ystar']:.2f}; per domain " +
                 ', '.join(f"{d} {ens[d]['corr_ystar_B_L']:.2f}" for d in DOMAINS))
    (E / 'analysis.json').write_text(json.dumps(out, indent=1))
    (E / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
