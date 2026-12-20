"""PA CPU analysis step (stage id `pa_analysis`): estimator table (solver focals from the existing cache scalars + GeoCalib records) -> HA1/HA2 -> LOFO consensus focals.

  python -B -m pilots.pa.run_pa_analysis [--geocalib runs/pa_geocalib/geocalib.jsonl] [--execute]
Outputs in runs/pa_analysis/: per_family_error.json, pairwise_diagnostics.json, ha1_ha2.json, consensus_params.json, consensus_focals.json = {arm: {view_id: focal}} with arm names
cons_<set>; each focal comes from parameters fitted on the OTHER families (deployment-valid). Views lacking an estimator simply have no consensus focal (the dense pass then falls back
to the solver focal and flags it). The solver focals read here are model outputs recorded in the cache, not ground truth.
"""
from __future__ import annotations

import argparse
import json
import sys

from ..common import records, runtime as RT, stage as ST, units, v6io
from ..launch import preflight as PF
from . import evaluate as PAE, focal_pipeline as FP

FOUNDATIONS = ('A.vitl', 'foundationgeo')
SUBSETS = {'L+G': ['A.vitl', 'geocalib'], 'FG+G': ['foundationgeo', 'geocalib'], 'L+FG+G': ['A.vitl', 'foundationgeo', 'geocalib']}


def main(argc, *argv):
    sys.dont_write_bytecode = True
    ap = argparse.ArgumentParser()
    ap.add_argument('--geocalib', default='')
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(argv[1:argc])
    gpath = a.geocalib or str(RT.runs_dir() / 'pa_geocalib' / 'geocalib.jsonl')
    if not a.execute:
        print('PLAN: estimator table for', FOUNDATIONS, '+ geocalib; HA1/HA2; LOFO consensus sets', list(SUBSETS), '; writes runs/pa_analysis/consensus_focals.json. (not executed)')
        return 0
    ok, rep = PF.preflight(['cpu_analysis'])
    if not ok:
        print(json.dumps(rep, indent=1)); print('PREFLIGHT FAILED'); return 2
    h = ST.begin('pa_analysis', {'geocalib': gpath}, force=a.force, config={'kind': 'pa_analysis', 'mock': RT.is_mock()})
    if h.skip:
        print('pa_analysis: already complete; nothing recomputed')
        return 0
    try:
        rows = units.read_view_table(RT.campaign() / 'manifests')
        gc = {r['view_id']: r for r in records.read_latest(gpath) if not r.get('failed')}
        src = {'geocalib': {v: r['f_norm'] for v, r in gc.items()}}
        for f in FOUNDATIONS:
            src[f] = {}
            for r in rows:
                try:
                    src[f][r['id']] = v6io.solver_focal_from_cache(f, r['id'])
                except FileNotFoundError:
                    pass
        names = ['A.vitl', 'foundationgeo', 'geocalib']
        tab = FP.estimator_table(rows, src, names)
        th = json.loads((v6io.PILOTS / 'thresholds.json').read_text())
        diag = FP.pairwise_diagnostics(tab)
        cons = FP.consensus_by_view(tab, SUBSETS)
        cal_pairs = [d for d in diag if 'geocalib' in (d['a'], d['b'])]
        w = lambda name, obj: ST.atomic_write_text(h.path / name, json.dumps(obj, indent=1, default=float))
        w('per_family_error.json', FP.per_family_error(tab))
        w('pairwise_diagnostics.json', diag)
        w('ha1_ha2.json', {k: PAE.ha1_ha2(cal_pairs, v['per_family'], th) for k, v in cons.items()})
        w('consensus_params.json', {k: v['per_family'] for k, v in cons.items()})
        w('consensus_focals.json', {f'cons_{k}': v['focal_by_view'] for k, v in cons.items()})
        h.finish(n_table_views=len(tab['view_ids']), n_geocalib=len(gc), estimators=names)
    except BaseException as e:
        h.fail(f'{type(e).__name__}: {e}')
        raise
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
