"""PA two-foundation ensemble evaluation (stage `pa_eval_ensemble`; CPU; reads runs/dense_<F>/arms_logD/*.npz written by the dense pass).

Every arm of the dense pass was obtained by RE-SOLVING the depth shift at that arm's focal (never interpolated from a true-focal-centred grid). The ensemble of two members is the
geometric mean of their depths, i.e. the arithmetic mean of their log depths, at the cache's GT-valid pixel locations (EVALUATION pixels only; a deployed ensemble would average dense maps).

Arms (member arm names are those of common/run_dense_pass): A0 = each foundation at its own solver focal; A1 = at GeoCalib's raw focal; A2 = at the training-only consensus of its own focal and
GeoCalib; A3 = untrained ensemble at each member's own focal ('E0'); A4 = ensemble after camera-assisted recomposition ('E1' = each member at its own consensus, 'E2' = both at the three-way consensus);
A5 = true-intrinsics oracle ('E_known', EVALUATION ONLY, never a candidate). Constant-calibrated variants add a TRAINING-ONLY scalar: the median oracle scale y* of the TRAIN-bucket views of the OTHER
families (leave-one-family-out), never the held-out family.
Common pixel mask per view = pixels finite in every arm of the comparison, so all arms are scored on identical pixels. A member arm that is missing for a view (infeasible re-solve or missing
predicted focal) falls back to that member's solver arm and the fallback is counted. Views where the solver arm itself is missing are reported as failures, never dropped silently.
Metrics at the sampled GT-valid pixels: AbsRel (primary), SqRel, RMSE, MAE, delta<1.25, catastrophic (view AbsRel > 1) rate. These are NOT full-map metrics (see report).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from ..common import aggregate as AG, gate as G, stats

MEMBERS = ('A.vitl', 'foundationgeo')
VARIANTS = {                                   # name -> (arm used by ViT-L, arm used by FoundationGeo)
    'L_solver': ('solver', None), 'FG_solver': (None, 'solver'), 'L_geocalib': ('geocalib', None), 'FG_geocalib': (None, 'geocalib'),
    'L_cons': ('cons_L+G', None), 'FG_cons': (None, 'cons_FG+G'), 'L_cons3': ('cons_L+FG+G', None), 'FG_cons3': (None, 'cons_L+FG+G'),
    'E0_solver': ('solver', 'solver'), 'E_geocalib': ('geocalib', 'geocalib'), 'E1_ownset': ('cons_L+G', 'cons_FG+G'), 'E2_cons3': ('cons_L+FG+G', 'cons_L+FG+G'),
    'E_known_ORACLE': ('known', 'known'), 'L_known_ORACLE': ('known', None), 'FG_known_ORACLE': (None, 'known'),
}
CONTROL_VARIANTS = {'L_biascorr': ('solver_biascorr', None), 'FG_biascorr': (None, 'solver_biascorr'), 'E_biascorr': ('solver_biascorr', 'solver_biascorr')}
CONST_BASES = ('E0_solver', 'E1_ownset', 'E2_cons3', 'L_solver', 'FG_solver')
HEADLINE = ('E1_ownset', 'E2_cons3', 'E_geocalib', 'E0_solver+const', 'E2_cons3+const')


def depth_metrics(logD, gt, y=0.0):
    p = np.exp(np.asarray(logD, np.float64) + y)
    g = np.asarray(gt, np.float64)
    ok = np.isfinite(p) & np.isfinite(g) & (g > 0)
    if not ok.any():
        return None
    p, g = p[ok], g[ok]
    d = np.abs(p - g)
    return {'absrel': float(np.mean(d / g)), 'sqrel': float(np.mean(d ** 2 / g)), 'rmse': float(np.sqrt(np.mean(d ** 2))), 'mae': float(np.mean(d)), 'delta1': float(np.mean(np.maximum(p / g, g / p) < 1.25))}


def load_views(runs, members=MEMBERS):
    """Reads each member's per-view logD arrays. Returns {view_id: {'family', 'gkey', 'bucket', 'gt', member: {arm: logD}}} and a list of failures."""
    runs = Path(runs)
    out, fails = {}, []
    meta = {}
    for m in members:
        for line in (runs / f'dense_{m}' / 'eval_arms.jsonl').read_text().splitlines():
            r = json.loads(line)
            meta.setdefault(r['view_id'], {})[m] = r
    for vid, per in sorted(meta.items()):
        if any(m not in per or per[m].get('failed') for m in members):
            fails.append({'view_id': vid, 'reason': 'dense-pass failure or missing member', 'members': {m: bool(per.get(m, {}).get('failed', True)) for m in members}})
            continue
        zs = {m: np.load(runs / f'dense_{m}' / 'arms_logD' / f'{vid}.npz') for m in members}
        ctrl = {m: (np.load(runs / f'dense_{m}_ctrl' / 'arms_logD' / f'{vid}.npz') if (runs / f'dense_{m}_ctrl' / 'arms_logD' / f'{vid}.npz').exists() else None) for m in members}
        gt = zs[members[0]]['gt']
        if any(c is not None and not np.array_equal(c['gt'], zs[m]['gt']) for m, c in ctrl.items()):
            fails.append({'view_id': vid, 'reason': 'control pass pixel set differs'})
            continue
        if any(not np.array_equal(gt, zs[m]['gt']) for m in members[1:]):
            fails.append({'view_id': vid, 'reason': 'member pixel sets differ'})
            continue
        r0 = per[members[0]]
        out[vid] = {'family': r0['family'], 'gkey': r0['gkey'], 'bucket': r0['bucket'], 'gt': gt,
                    **{m: {**{k: zs[m][k] for k in zs[m].files if k not in ('gt', 'yx', 'meta')},
                           **({'solver_biascorr': ctrl[m]['solver_biascorr']} if ctrl[m] is not None and 'solver_biascorr' in ctrl[m].files else {})} for m in members}}
    return out, fails


def view_logD(v, spec, members=MEMBERS):
    """Log depth of one variant for one view + fallback count (member arm missing -> that member's solver arm)."""
    logs, fb = [], 0
    for m, arm in zip(members, spec):
        if arm is None:
            continue
        a = v[m]
        if arm not in a:
            arm, fb = 'solver', fb + 1
        logs.append(a[arm])
    return (np.mean(logs, axis=0) if len(logs) > 1 else logs[0]), fb


def has_controls(views):
    return bool(views) and all('solver_biascorr' in v[m] for v in views.values() for m in MEMBERS)


def score_views(views, variants=VARIANTS):
    rows = []
    for vid, v in views.items():
        lds, fb = {}, {}
        for name, spec in variants.items():
            lds[name], fb[name] = view_logD(v, spec)
        mask = np.isfinite(v['gt']) & (v['gt'] > 0)
        for ld in lds.values():
            mask &= np.isfinite(ld)
        if mask.sum() < 20:
            rows.append({'view_id': vid, 'family': v['family'], 'gkey': v['gkey'], 'bucket': v['bucket'], 'failed': True, 'reason': f'only {int(mask.sum())} common valid pixels'})
            continue
        gt = v['gt'][mask]
        rows.append({'view_id': vid, 'family': v['family'], 'gkey': v['gkey'], 'bucket': v['bucket'], 'n_pix': int(mask.sum()), 'n_pix_total': int(len(v['gt'])), 'fallbacks': fb,
                     'ystar': {k: stats.oracle_log_scale(ld[mask], gt) for k, ld in lds.items()},
                     'metrics': {k: depth_metrics(ld[mask], gt) for k, ld in lds.items()}, '_ld': {k: ld[mask] for k, ld in lds.items()}, '_gt': gt})
    return rows


def add_constant_variants(rows, bases=CONST_BASES):
    """Adds '<base>+const': the held-out family's views are shifted by the median y* of the TRAIN-bucket views of the other families."""
    good = [r for r in rows if not r.get('failed')]
    fam = np.array([r['family'] for r in good])
    consts = {}
    for b in bases:
        ys = np.array([r['ystar'][b] for r in good])
        trn = np.array([r['bucket'] == 'train' for r in good])
        consts[b] = {f: float(np.median(ys[(fam != f) & trn])) for f in np.unique(fam)}
        for r in good:
            c = consts[b][r['family']]
            r['metrics'][b + '+const'] = depth_metrics(r['_ld'][b], r['_gt'], c)
            r['ystar'][b + '+const'] = r['ystar'][b] - c
    return consts


def compare(rows, new, base, n_boot=2000, seed=0, constant=None):
    """Per-family table + aggregate (adequate families) + gate G for variant `new` against variant `base` on identical views."""
    good = [r for r in rows if not r.get('failed') and r['metrics'].get(new) and r['metrics'].get(base)]
    fam = np.array([r['family'] for r in good])
    gk = np.array([r['gkey'] for r in good])
    b = np.array([r['metrics'][base]['absrel'] for r in good])
    n = np.array([r['metrics'][new]['absrel'] for r in good])
    fr = AG.family_table(b, n, fam, gk, n_boot, seed)
    agg, lo, hi, nad = AG.aggregate(b, n, fam, gk, n_boot, seed)
    worst, frac = AG.worst_and_fraction(fr)
    vs_c = None
    if constant is not None:
        cn = np.array([r['metrics'][constant]['absrel'] for r in good])
        a2, l2, h2, _ = AG.aggregate(cn, n, fam, gk, n_boot, seed)
        vs_c = {'aggregate': a2, 'ci': (l2, h2), 'baseline': constant}
    gi = G.GateInputs(fr, agg, (lo, hi), None if vs_c is None else vs_c['ci'], None, 'deterministic', None)
    return {'new': new, 'base': base, 'n_views': len(good), 'families': [vars(f) | {'adequate': f.adequate} for f in fr], 'aggregate': agg, 'agg_lo': lo, 'agg_hi': hi, 'n_adequate': nad,
            'worst_family': worst, 'frac_improved': frac, 'vs_constant': vs_c, 'session2_gate_partial': G.session2_gate(gi)}


def summarize(rows, names):
    good = [r for r in rows if not r.get('failed')]
    fam = np.array([r['family'] for r in good])
    out = {}
    for nme in names:
        per = {}
        for f in np.unique(fam):
            sel = [r for r in good if r['family'] == f and r['metrics'].get(nme)]
            m = {k: float(np.mean([r['metrics'][nme][k] for r in sel])) for k in ('absrel', 'sqrel', 'rmse', 'mae', 'delta1')}
            m['catastrophic_rate'] = float(np.mean([r['metrics'][nme]['absrel'] > 1 for r in sel]))
            m['n_views'] = len(sel)
            m['ystar_mean'] = float(np.mean([r['ystar'][nme] for r in sel]))
            m['ystar_sd'] = float(np.std([r['ystar'][nme] for r in sel]))
            m['n_groups'] = len({r['gkey'] for r in sel})
            per[f] = m
        out[nme] = per
    return out


def composite(per_family, adequate_only=True, min_groups=20):
    fams = [f for f, m in per_family.items() if (m['n_groups'] >= min_groups or not adequate_only)]
    return float(np.exp(np.mean([np.log(per_family[f]['absrel']) for f in fams]))) if fams else float('nan')


def run(runs, n_boot=2000):
    views, fails = load_views(runs)
    ctrl = has_controls(views)
    variants = {**VARIANTS, **(CONTROL_VARIANTS if ctrl else {})}
    rows = score_views(views, variants)
    consts = add_constant_variants(rows)
    names = list(variants) + [b + '+const' for b in CONST_BASES]
    summ = summarize(rows, names)
    res = {'n_views_scored': sum(1 for r in rows if not r.get('failed')), 'n_failed': len(fails) + sum(1 for r in rows if r.get('failed')), 'failures': fails + [{k: r[k] for k in ('view_id', 'reason')} for r in rows if r.get('failed')],
           'fallback_counts': {k: int(sum(r['fallbacks'][k] for r in rows if not r.get('failed'))) for k in variants}, 'constants_loo': consts, 'per_family': summ,
           'composite_absrel_adequate_families': {k: composite(v) for k, v in summ.items()}, 'composite_note': 'geometric mean over adequate families (>= 20 scene groups); session-2 composite',
           'comparisons_vs_E0_solver': {n: compare(rows, n, 'E0_solver', n_boot, constant='E0_solver+const') for n in ('E1_ownset', 'E2_cons3', 'E_geocalib', 'E0_solver+const', 'E2_cons3+const', 'E_known_ORACLE')},
           'comparisons_vs_matched_constant': {'E2_cons3_vs_E2_cons3+const': compare(rows, 'E2_cons3', 'E2_cons3+const', n_boot), 'E2_cons3+const_vs_E0_solver+const': compare(rows, 'E2_cons3+const', 'E0_solver+const', n_boot)},
           'single_foundation_comparisons': {n: compare(rows, n, b, n_boot) for n, b in (('L_geocalib', 'L_solver'), ('L_cons', 'L_solver'), ('L_cons3', 'L_solver'), ('FG_geocalib', 'FG_solver'), ('FG_cons', 'FG_solver'),
                                                                                            ('FG_cons3', 'FG_solver'))},
           'control_comparisons': ({n: compare(rows, n, b, n_boot) for n, b in (('L_biascorr', 'L_solver'), ('FG_biascorr', 'FG_solver'), ('E_biascorr', 'E0_solver'), ('L_cons', 'L_biascorr'), ('FG_cons', 'FG_biascorr'),
                                                                                  ('L_cons3', 'L_biascorr'), ('FG_cons3', 'FG_biascorr'), ('E1_ownset', 'E_biascorr'), ('E2_cons3', 'E_biascorr'))} if ctrl else None),
           'controls_present': ctrl,
           'ensemble_vs_best_member': {'E0_vs_L': compare(rows, 'E0_solver', 'L_solver', n_boot), 'E0_vs_FG': compare(rows, 'E0_solver', 'FG_solver', n_boot)},
           'protocol': 'common (short side per V6 feed), unknown intrinsics for all non-ORACLE arms; raw (no affine alignment) except the oracle-scale diagnostics (ystar); sampled GT-valid cache pixels'}
    return res, rows


def main(argc, *argv):
    sys.dont_write_bytecode = True
    from ..common import runtime as RT, stage as ST
    from ..launch import preflight as PF
    ok, rep = PF.preflight(['cpu_analysis'])
    if not ok:
        print(json.dumps(rep, indent=1)); print('PREFLIGHT FAILED'); return 2
    runs = RT.runs_dir()
    srcs = {f'eval_{m}': runs / f'dense_{m}' / 'eval_arms.jsonl' for m in MEMBERS}
    srcs |= {f'ctrl_{m}': (runs / f'dense_{m}_ctrl' / 'eval_arms.jsonl' if (runs / f'dense_{m}_ctrl' / 'eval_arms.jsonl').exists() else None) for m in MEMBERS}
    h = ST.begin('pa_eval_ensemble', srcs | {'n_boot': 2000}, force='--force' in argv, config={'kind': 'pa_eval_ensemble', 'variants': {k: list(v) for k, v in VARIANTS.items()}})
    if h.skip:
        print('already complete; nothing recomputed')
        return 0
    try:
        res, rows = run(runs)
        ST.atomic_write_text(h.path / 'evaluation.json', json.dumps(res, indent=1, default=float))
        ST.atomic_write_text(h.path / 'per_view.jsonl', '\n'.join(json.dumps({k: v for k, v in r.items() if not k.startswith('_')}, default=float) for r in rows) + '\n')
        h.finish(n_views=res['n_views_scored'], n_failed=res['n_failed'])
    except BaseException as e:
        h.fail(f'{type(e).__name__}: {e}')
        raise
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
