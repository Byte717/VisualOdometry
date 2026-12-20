"""Leave-one-DATASET-out focal transfer (CPU, stage `pa_lodo_focal`): the same estimator table and consensus fitter as pa_analysis, but the held-out unit is the dataset (ARKitScenes, AV2, SUN RGB-D with
its four sensors together, TUM with its three sequences together), so no sensor/scene family of the held-out dataset enters the fit. Reports per held-out dataset the focal RMSE (log) of every
single estimator (raw and with the training-only constant bias removed) and of the consensus sets. Focal-level analysis only: metric depth for these arms would need another dense pass."""
from __future__ import annotations

import json
import sys

import numpy as np

from ..common import records, runtime as RT, stage as ST, units, v6io
from . import focal_pipeline as FP
from .run_pa_analysis import FOUNDATIONS, SUBSETS


def main(argc, *argv):
    sys.dont_write_bytecode = True
    from ..launch import preflight as PF
    ok, rep = PF.preflight(['cpu_analysis'])
    if not ok:
        print(json.dumps(rep, indent=1)); print('PREFLIGHT FAILED'); return 2
    gpath = RT.runs_dir() / 'pa_geocalib' / 'geocalib.jsonl'
    h = ST.begin('pa_lodo_focal', {'geocalib': gpath}, force='--force' in argv, config={'kind': 'pa_lodo_focal'})
    if h.skip:
        print('already complete; nothing recomputed')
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
        rows_ds = [dict(r, family=r['dataset']) for r in rows]
        tab = FP.estimator_table(rows_ds, src, ['A.vitl', 'foundationgeo', 'geocalib'])
        cons = FP.consensus_by_view(tab, SUBSETS)
        res = {k: {d: {kk: vv for kk, vv in info.items() if kk in ('consensus_rmse', 'single_rmse_raw', 'single_rmse_bias_corrected', 'weights', 'bias', 'n_views')} for d, info in v['per_family'].items()} for k, v in cons.items()}
        ST.atomic_write_text(h.path / 'lodo_focal.json', json.dumps({'held_out_unit': 'dataset', 'sets': res, 'n_views': len(tab['view_ids'])}, indent=1, default=float))
        h.finish(n_views=len(tab['view_ids']))
    except BaseException as e:
        h.fail(f'{type(e).__name__}: {e}')
        raise
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
