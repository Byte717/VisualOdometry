"""PA matched-constant control (stage `pa_controls_<F>`, CPU): a focal arm that uses the foundation's OWN solver focal corrected by the TRAINING-ONLY leave-one-family-out focal bias that the
consensus already estimated (the 'bias' of that foundation in runs/pa_analysis/consensus_params.json: other families' mean log-focal error). It contains NO calibrator information, so
`consensus - control` isolates what GeoCalib adds beyond a constant focal bias correction (the control demanded by SESSION3_PREREGISTRATION.md). Output: focal_arms.json with arm
'solver_biascorr' for the dense pass (`run_dense_pass F --focal-from-controls --stage-suffix _ctrl`)."""
from __future__ import annotations

import json
import math
import sys

from ..common import records, runtime as RT, stage as ST

SET = {'A.vitl': 'L+G', 'foundationgeo': 'FG+G'}


def build(foundation, solver_focal_by_view, family_by_view, consensus_params):
    cp = consensus_params[SET[foundation]]
    out, missing = {}, 0
    for v, f in solver_focal_by_view.items():
        info = cp.get(family_by_view[v])
        if info is None or foundation not in info['bias']:
            missing += 1
            continue
        out[v] = f * math.exp(-info['bias'][foundation])
    return out, missing


def main(argc, *argv):
    sys.dont_write_bytecode = True
    from ..launch import preflight as PF
    ok, rep = PF.preflight(['cpu_analysis'])
    if not ok:
        print(json.dumps(rep, indent=1)); print('PREFLIGHT FAILED'); return 2
    foundation = argv[1]
    runs = RT.runs_dir()
    src, cpp = runs / f'dense_{foundation}' / 'eval_arms.jsonl', runs / 'pa_analysis' / 'consensus_params.json'
    h = ST.begin(f'pa_controls_{foundation}', {'eval_arms': src, 'consensus_params': cpp}, force='--force' in argv, config={'kind': 'pa_controls', 'arm': 'solver_biascorr'})
    if h.skip:
        print('already complete; nothing recomputed')
        return 0
    try:
        recs = [r for r in records.read_latest(src) if not r.get('failed') and r['arms']['solver'].get('ok')]
        sf = {r['view_id']: r['arms']['solver']['focal'] for r in recs}
        fam = {r['view_id']: r['family'] for r in recs}
        arm, missing = build(foundation, sf, fam, json.loads(cpp.read_text()))
        ST.atomic_write_text(h.path / 'focal_arms.json', json.dumps({'solver_biascorr': arm}))
        h.finish(n_views=len(arm), n_missing=missing)
    except BaseException as e:
        h.fail(f'{type(e).__name__}: {e}')
        raise
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
