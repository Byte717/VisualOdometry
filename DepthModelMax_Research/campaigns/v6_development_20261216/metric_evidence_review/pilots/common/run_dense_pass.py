"""Dense foundation pass: ONE network forward per (view, foundation), then the shift is re-solved at every requested PREDICTED focal (common/deploy_geometry.py) and the arms
are scored at the cache's GT-valid pixels (common/eval_pass.py).

  python -B -m pilots.common.run_dense_pass FOUNDATION --plan
  python -B -m pilots.common.run_dense_pass FOUNDATION --execute [--device mps] [--focal-file runs/focal_arms/<F>.json] [--smoke N] [--retry-failed]

Stage id `dense_<FOUNDATION>` (stable): re-running resumes. Outputs in runs/dense_<F>/: eval_arms.jsonl (per-view arm scores; EVALUATION), arms_logD/<view>.npz (logD at the cache's pixels +
a JSON copy of the view record, written atomically), dense/<view>.npz (half-resolution depth maps per deployment arm + hw_grid; DEPLOYMENT products), stage_state.json, config.json
(with the source-snapshot identity), source_snapshot.tar.gz. A view whose npz files exist but whose JSONL line is missing (crash between the writes) is re-logged WITHOUT a network
forward. Views whose predicted focal is missing fall back to the solver focal and are flagged. Never reads confirm/final buckets.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from . import backends, records, runtime as RT, stage as ST, units, v6io
from ..launch import preflight as PF


def plan(rows, arms):
    return {'views': len(rows), 'families': units.family_summary(rows), 'arms': arms, 'est_dense_mb_per_view_per_arm': 0.1, 'est_disk_gb': round(len(rows) * 0.1 * len(arms) / 1000, 2)}


def main(argc, *argv):
    sys.dont_write_bytecode = True
    ap = argparse.ArgumentParser()
    ap.add_argument('foundation', choices=list(backends.TOKENS))
    ap.add_argument('--plan', action='store_true')
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--smoke', type=int, default=0)
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps'])
    ap.add_argument('--families', default='')
    ap.add_argument('--buckets', default='train,dev')
    ap.add_argument('--focal-file', default='', help="JSON {arm: {view_id: normalised focal}, '__relative__': {...}} of PREDICTED focals, or 'auto' = runs/pb_focal_arms_<F>/focal_arms.json")
    ap.add_argument('--retry-failed', action='store_true')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--stage-suffix', default='', help="e.g. '_ctrl': a separate stage dir (runs/dense_<F>_ctrl) for extra control arms")
    ap.add_argument('--focal-from-controls', action='store_true', help='shorthand: --focal-file runs/pa_controls_<F>/focal_arms.json')
    a = ap.parse_args(argv[1:argc])
    rows = units.read_view_table(RT.campaign() / 'manifests', buckets=a.buckets.split(','))
    if a.families:
        rows = [r for r in rows if r['family'] in a.families.split(',')]
    if a.focal_from_controls:
        a.focal_file = str(RT.runs_dir() / f'pa_controls_{a.foundation}' / 'focal_arms.json')
    if a.focal_file == 'auto':
        a.focal_file = str(RT.runs_dir() / f'pb_focal_arms_{a.foundation}' / 'focal_arms.json')
    focal_arms = json.load(open(a.focal_file)) if a.focal_file else {}
    arms = ['solver'] + [k for k in focal_arms if k != '__relative__'] + list(focal_arms.get('__relative__', {})) + ['known_K']
    if a.smoke:
        rows = rows[::max(1, len(rows) // a.smoke)][:a.smoke]
    if a.plan or not a.execute:
        print(json.dumps(plan(rows, arms), indent=1))
        print('PLAN ONLY (no model loaded). Add --execute after authorisation.')
        return 0
    acts = ['foundation_weights_read', 'foundation_dense_pass', 'inference_mps' if a.device == 'mps' else 'inference_cpu']
    ok, rep = PF.preflight(acts)
    if not ok:
        print(json.dumps(rep, indent=1))
        print('PREFLIGHT FAILED: nothing was run')
        return 2
    return execute(a.foundation, rows, focal_arms, a.focal_file, a.device, a.retry_failed, a.force, a.smoke, a.stage_suffix)


def execute(foundation, rows, focal_arms, focal_file, device, retry_failed=False, force=False, smoke=0, suffix=''):
    sid = f'dense_{foundation}{suffix}' + (f'_smoke{smoke}' if smoke else '')
    h = ST.begin(sid, {'focal_file': focal_file or None, 'views': [r['id'] for r in rows]}, force=force, config={'kind': 'dense_pass', 'foundation': foundation, 'device': device,
                                                                                                               'solver': 'lm', 'mock': RT.is_mock()})
    if h.skip:
        print(f'{sid}: already complete (inputs unchanged); nothing recomputed')
        return 0
    from . import eval_pass
    out = h.run.jsonl('eval_arms.jsonl')
    if retry_failed:
        out.done = {v for v in out.done if v not in _failed_ids(h.run.path / 'eval_arms.jsonl')}
    (h.path / 'arms_logD').mkdir(exist_ok=True)
    (h.path / 'dense').mkdir(exist_ok=True)
    fm = feed = tokens = None
    rel_arms = focal_arms.get('__relative__', {})
    abs_arms = {k: v for k, v in focal_arms.items() if k != '__relative__'}
    requested = list(abs_arms)
    n_model_forwards = 0
    brk = ST.FailureBreaker()
    try:
        for i, r in enumerate(rows):
            vid = r['id']
            if vid in out.done:
                continue
            p_arms, p_dense = h.path / 'arms_logD' / f'{vid}.npz', h.path / 'dense' / f'{vid}.npz'
            if not (p_arms.exists() and p_dense.exists()) and fm is None:
                fm, feed, tokens = ST.guarded(lambda: backends.load_foundation(foundation, device), f'foundation {foundation}')
            try:
                if p_arms.exists() and p_dense.exists():                         # completed before a crash: re-log from the checkpoint, NO forward pass
                    z = np.load(p_arms)
                    out.write(json.loads(str(z['meta'])))
                    continue
                rgb = v6io.load_rgb(r)                                              # DEPLOYMENT input
                ev = v6io.load_eval_cache('A.vitl', vid)                            # EVALUATION pixels and GT (identical across foundations)
                img, Kf = feed(rgb, r['K'])
                raw = fm.raw(img, tokens)
                n_model_forwards += 1
                pred = {'solver': None, **{arm: abs_arms[arm].get(vid) for arm in abs_arms}}
                pred = {k: v for k, v in pred.items() if k == 'solver' or v is not None}
                for arm, spec in rel_arms.items():                                      # finite-difference arms: relative to a PREDICTED/own focal, never to a true one
                    pred[arm] = ('rel', spec['base'] if spec['base'] in pred else 'solver', spec['delta'])
                rec, dense = eval_pass.process_view(fm, raw, pred, Kf, ev['yx'], ev['gt'], requested_arms=requested)
                line = {'view_id': vid, 'family': r['family'], 'gkey': r['gkey'], 'bucket': r['bucket'], 'foundation': foundation, 'grid_hw': rec['grid_hw'],
                        'arms': {k: {kk: vv for kk, vv in v.items() if kk != 'logD'} for k, v in rec['arms'].items()}}
                ST.atomic_savez(p_dense, **{k: v for k, v in dense.items() if v is not None}, hw_grid=np.array(rec['grid_hw'] or [0, 0]))
                ST.atomic_savez(p_arms, gt=ev['gt'], yx=ev['yx'], meta=np.array(json.dumps(line)), **{k: v['logD'] for k, v in rec['arms'].items() if v.get('ok')})
                out.write(line)
                brk.ok()
            except Exception as e:                                                  # recorded, never dropped (BaseException = interruption propagates)
                out.write({'view_id': vid, 'family': r['family'], 'gkey': r['gkey'], 'failed': True, 'reason': f'{type(e).__name__}: {e}'})
                brk.fail(f'{type(e).__name__}: {e}')
            if (i + 1) % 25 == 0:
                h.progress(i + 1, len(rows))
        h.finish(n_model_forwards_this_invocation=n_model_forwards, n_views=len(rows))
    except BaseException as e:                                                      # interruption: state is saved, outputs are incremental, a re-run resumes
        h.fail(f'{type(e).__name__}: {e}')
        raise
    finally:
        out.close()
    return 0


def _failed_ids(path):
    return {r['view_id'] for r in records.read_jsonl(path) if r.get('failed')}


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
