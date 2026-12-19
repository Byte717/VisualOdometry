"""E020 analysis.  Preregistered gate (session 1, FINAL_RECOMMENDATION.md §20), evaluated at k = 1.5:
  STOP the zoom-consistency direction if FoundationGeo mean |Delta| < 0.04 (log)  [regime U]
  PROCEED (to a pilot proposal) if >= 2 non-MoGe-2 models show mean |Delta| >= 0.07 (U; K for DA3) AND a >= 25 %
  increase of scale error (mean |e|) on zoomed views.
|Delta| uses Delta_med on identical native pixels (records `delta_med`).  Controls reported alongside:
  * interpolation/resolution: Delta_blur (same FoV, same degradation) and the subset with u_upsample == 1;
  * camera knowledge: regime K (true focal of each view);
  * accuracy vs consistency: AbsRel of the zoom view vs the full view on the same pixels."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / 'research_reset' / 'experiments' / 'E020_camera_consistency'
DOMAINS = ['nyu', 'diode_indoor', 'eth3d', 'kitti', 'diode_outdoor']


def cluster_ci(vals, groups, n=2000, seed=0):
    rng = np.random.default_rng(seed); vals = np.asarray(vals); groups = np.asarray(groups)
    ug = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in ug}
    bs = [vals[np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])].mean() for _ in range(n)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def summarise(name):
    rows = [json.loads(l) for l in (E / f'records_{name}.jsonl').read_text().splitlines() if l.strip()]
    out = {'n_images': len(rows)}
    for k in ('z1.25', 'z1.5', 'z2'):
        for cam in ('U', 'K'):
            rr = [(r, r[k][cam]) for r in rows if cam in r[k] and 'delta_med' in r[k][cam]]
            if not rr:
                continue
            d = np.array([x['delta_med'] for _, x in rr]); g = [r['scene'] for r, _ in rr]
            ef = np.array([abs(x['e_full_win']) for _, x in rr]); ez = np.array([abs(x['e_zoom']) for _, x in rr])
            af = np.array([x['absrel_full_win'] for _, x in rr]); az = np.array([x['absrel_zoom'] for _, x in rr])
            u1 = np.array([r[k]['u_upsample'] <= 1.0001 for r, _ in rr])
            blur = np.array([x.get('delta_blur_med', np.nan) for _, x in rr])
            s = {'n': len(rr), 'mean_abs_delta': float(np.abs(d).mean()), 'mean_abs_delta_ci': cluster_ci(np.abs(d), g),
                 'mean_delta': float(d.mean()), 'mean_abs_delta_gm': float(np.mean([abs(x['delta_gm']) for _, x in rr])),
                 'mean_delta_S': float(np.mean([x['delta_S'] for _, x in rr])), 'mean_abs_delta_S': float(np.mean([abs(x['delta_S']) for _, x in rr])),
                 'mean_delta_Z': float(np.mean([x['delta_Z'] for _, x in rr])), 'mean_abs_delta_Z': float(np.mean([abs(x['delta_Z']) for _, x in rr])),
                 'corr_S_Z': float(np.corrcoef([x['delta_S'] for _, x in rr], [x['delta_Z'] for _, x in rr])[0, 1]) if np.std([x['delta_S'] for _, x in rr]) > 1e-9 else None,
                 'mean_abs_scale_err_full_win': float(ef.mean()), 'mean_abs_scale_err_zoom': float(ez.mean()),
                 'scale_err_increase': float(ez.mean() / ef.mean() - 1), 'absrel_full_win': float(af.mean()), 'absrel_zoom': float(az.mean()),
                 'absrel_increase': float(az.mean() / af.mean() - 1),
                 'mean_focal_ratio_log': float(np.mean([x['focal_ratio_log'] for _, x in rr])), 'ideal_focal_ratio_log': math.log(float(k[1:])),
                 'n_no_upsampling': int(u1.sum()), 'mean_abs_delta_no_upsampling': float(np.abs(d[u1]).mean()) if u1.any() else None,
                 'mean_abs_delta_upsampled': float(np.abs(d[~u1]).mean()) if (~u1).any() else None,
                 'mean_abs_delta_blur_control': float(np.nanmean(np.abs(blur))) if np.isfinite(blur).any() else None,
                 'per_domain_mean_delta': {dm: float(d[[r['domain'] == dm for r, _ in rr]].mean()) for dm in DOMAINS}}
            out[f'{k}_{cam}'] = s
    for cam in ('U', 'K'):
        v = [r[f'full_{cam}']['abs_rel'] for r in rows if r.get(f'full_{cam}')]
        out[f'full_{cam}_absrel_mean'] = float(np.mean(v)) if v else float('nan')
    return out


def main(argc: int, *argv: str) -> int:
    names = [p.stem.replace('records_', '') for p in sorted(E.glob('records_*.jsonl'))]
    res = {n: summarise(n) for n in names}
    lines = []
    for n, r in res.items():
        lines.append(f"== {n} (n={r['n_images']}; full-view mean AbsRel U {r['full_U_absrel_mean']:.4f} K {r['full_K_absrel_mean']:.4f})")
        for k in ('z1.25', 'z1.5', 'z2'):
            for cam in ('U', 'K'):
                if f'{k}_{cam}' not in r:
                    continue
                s = r[f'{k}_{cam}']
                lines.append(f"  {k} {cam}: |D| {s['mean_abs_delta']:.3f} [{s['mean_abs_delta_ci'][0]:.3f},{s['mean_abs_delta_ci'][1]:.3f}] mean {s['mean_delta']:+.3f}"
                             f" | dS {s['mean_delta_S']:+.3f} dZ {s['mean_delta_Z']:+.3f} | blur {s['mean_abs_delta_blur_control'] if s['mean_abs_delta_blur_control'] is None else round(s['mean_abs_delta_blur_control'], 3)}"
                             f" | no-upsample |D| {s['mean_abs_delta_no_upsampling'] if s['mean_abs_delta_no_upsampling'] is None else round(s['mean_abs_delta_no_upsampling'], 3)} (n={s['n_no_upsampling']})"
                             f" | scale err {s['mean_abs_scale_err_full_win']:.3f}->{s['mean_abs_scale_err_zoom']:.3f} ({s['scale_err_increase']:+.0%})"
                             f" | AbsRel {s['absrel_full_win']:.3f}->{s['absrel_zoom']:.3f} | log f ratio {s['mean_focal_ratio_log']:.3f}/{s['ideal_focal_ratio_log']:.3f}")
    gate = {}
    if 'foundationgeo' in res:
        fg = res['foundationgeo']['z1.5_U']['mean_abs_delta']
        gate['stop_rule_FG_abs_delta_lt_0.04'] = {'value': fg, 'triggered': fg < 0.04}
    gate['note'] = 'decided after FoundationGeo, DA3-Metric, MetricAnything (in that order); UniDepthV2 audited afterwards for the architecture question, not for the gate'
    non_moge = [n for n in res if not n.startswith('moge2')]
    def regime(n):                                    # preregistered: U, or K for DA3 (which cannot run without intrinsics)
        return 'z1.5_K' if n.startswith('da3') else 'z1.5_U'
    passing = [n for n in non_moge if res[n][regime(n)]['mean_abs_delta'] >= 0.07 and res[n][regime(n)]['scale_err_increase'] >= 0.25]
    gate['proceed_rule'] = {'models_evaluated': non_moge, 'models_meeting_both_criteria': passing, 'needs': 2,
                            'met': len(passing) >= 2}
    res['gate'] = gate
    (E / 'analysis.json').write_text(json.dumps(res, indent=1))
    lines.append(f"GATE: {json.dumps(gate)}")
    (E / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
