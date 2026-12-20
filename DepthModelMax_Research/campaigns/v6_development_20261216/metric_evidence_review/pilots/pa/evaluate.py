"""Pilot PA evaluation (CPU; reads run outputs). Pure functions + a small CLI.

HA1/HA2 (focal evidence) come from `focal_pipeline`; HA3 (metric payoff) is computed from the dense-pass records, where every arm was obtained by RE-SOLVING the depth
shift at the arm's predicted focal (never from the true-focal-centred cache grid). Session-2 gate G is evaluated alongside, unchanged.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from ..common import aggregate as AG, gate as G, stats


def ha1_ha2(per_family_corr, consensus_info, th):
    """per_family_corr: rows from focal_pipeline.pairwise_diagnostics restricted to (calibrator, solver) pairs; consensus_info: focal_pipeline.consensus_by_view()[label]['per_family']."""
    fams = sorted({r['family'] for r in per_family_corr if r['adequate']})
    n_corr_ok = 0
    for f in fams:
        rs = [abs(r['corr']) for r in per_family_corr if r['family'] == f and r['adequate']]
        n_corr_ok += int(len(rs) > 0 and max(rs) <= th['HA1']['max_abs_corr_with_solver'])
    n_cons_ok = 0
    for f, info in consensus_info.items():
        best_single = min(info['single_rmse_bias_corrected'].values())
        n_cons_ok += int(info['consensus_rmse'] <= th['HA2']['consensus_rmse_over_best_single'] * best_single)
    return {'n_adequate_families_corr_le_threshold': n_corr_ok, 'n_adequate_families_seen': len(fams), 'n_families_consensus_rmse_ok': n_cons_ok, 'n_families_consensus': len(consensus_info)}


def recomposition(records, arms, baseline='solver', n_boot=2000, seed=0):
    """records: dense-pass eval_arms.jsonl lines for ONE foundation. Per arm: per-family table, aggregate, gate G (partial: fullmap/seeds/foundations not measured here)."""
    ok = [r for r in records if not r.get('failed') and all(a in r['arms'] and r['arms'][a].get('ok') for a in [baseline, *arms])]
    n_failed = sum(1 for r in records if r.get('failed'))
    fam = np.array([r['family'] for r in ok])
    gk = np.array([r['gkey'] for r in ok])
    base = np.array([r['arms'][baseline]['absrel'] for r in ok])
    out = {'n_views': len(ok), 'n_failed_or_missing': len(records) - len(ok), 'n_failed_recorded': n_failed, 'arms': {}}
    for a in arms:
        new = np.array([r['arms'][a]['absrel'] for r in ok])
        fr = AG.family_table(base, new, fam, gk, n_boot, seed)
        agg, lo, hi, nad = AG.aggregate(base, new, fam, gk, n_boot, seed)
        worst, frac = AG.worst_and_fraction(fr)
        out['arms'][a] = {'families': [vars(f) | {'adequate': f.adequate} for f in fr], 'aggregate': agg, 'agg_lo': lo, 'agg_hi': hi, 'n_adequate': nad, 'worst_family': worst,
                          'frac_improved': frac, 'clipped_or_infeasible_views': int(sum(1 for r in records if not r.get('failed') and not r['arms'].get(a, {}).get('ok', False)))}
        if a.startswith('known'):
            out['arms'][a]['session2_gate'] = {'verdict': 'ORACLE_DIAGNOSTIC', 'note': 'true intrinsics (A5 control): evaluation only, never a candidate'}
            continue
        gi = G.GateInputs(fr, agg, (lo, hi), None, None, 'deterministic', None)
        out['arms'][a]['session2_gate'] = G.session2_gate(gi)
    return out


def main(argc, *argv):
    """python -B -m pilots.pa.evaluate FOUNDATION ARM [ARM ...]   (stage `pa_eval_<F>`; CPU; reads runs/dense_<F>/eval_arms.jsonl)."""
    sys.dont_write_bytecode = True
    from ..common import records, runtime as RT, stage as ST
    from ..launch import preflight as PF
    foundation, arms = argv[1], list(argv[2:argc])
    ok, rep = PF.preflight(['cpu_analysis'])
    if not ok:
        print(json.dumps(rep, indent=1)); print('PREFLIGHT FAILED'); return 2
    src = RT.runs_dir() / f'dense_{foundation}' / 'eval_arms.jsonl'
    h = ST.begin(f'pa_eval_{foundation}', {'eval_arms': src, 'arms': arms}, config={'kind': 'pa_evaluate'})
    if h.skip:
        print('already complete; nothing recomputed')
        return 0
    try:
        recs = records.read_latest(src)
        res = recomposition(recs, arms)
        ST.atomic_write_text(h.path / 'evaluation.json', json.dumps(res, indent=1, default=float))
        h.finish(verdicts={a: v['session2_gate']['verdict'] for a, v in res['arms'].items()})
    except BaseException as e:
        h.fail(f'{type(e).__name__}: {e}')
        raise
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
