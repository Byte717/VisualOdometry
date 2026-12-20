"""Pilot PA step: GeoCalib on the pilot views (RGB only). Plan/dry-run by default; stage id `pa_geocalib` (stable, resumable).

  python -B -m pilots.pa.run_geocalib --plan
  python -B -m pilots.pa.run_geocalib --execute [--smoke N] [--device cpu|mps] [--retry-failed]

Weights/source default to <scratch>/metric_evidence_pilots/{weights/geocalib-pinhole.tar,src/GeoCalib} (never downloaded here). --execute needs AUTHORIZATION.json
(inference_cpu|inference_mps) and a passing preflight. Each record is fsync'd as soon as it exists; a re-run skips views already logged (failures included unless --retry-failed).
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from ..common import backends, runtime as RT, stage as ST, units, v6io
from ..launch import preflight as PF


def main(argc, *argv):
    sys.dont_write_bytecode = True
    base = RT.pilot_base()
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', action='store_true')
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--smoke', type=int, default=0)
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps'])
    ap.add_argument('--weights', default=str(base / 'weights' / 'geocalib-pinhole.tar'))
    ap.add_argument('--source', default=str(base / 'src' / 'GeoCalib'))
    ap.add_argument('--sha256', default='')
    ap.add_argument('--allow-kornia-stub', action='store_true')
    ap.add_argument('--buckets', default='train,dev')
    ap.add_argument('--retry-failed', action='store_true')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(argv[1:argc])
    rows = units.read_view_table(RT.campaign() / 'manifests', buckets=a.buckets.split(','))
    if a.smoke:
        rows = rows[::max(1, len(rows) // a.smoke)][:a.smoke]
    if a.plan or not a.execute:
        print(json.dumps({'views': len(rows), 'families': units.family_summary(rows), 'outputs': 'runs/pa_geocalib/geocalib.jsonl'}, indent=1))
        print('PLAN ONLY (no model loaded).')
        return 0
    ok, rep = PF.preflight(['inference_mps' if a.device == 'mps' else 'inference_cpu'])
    if not ok:
        print(json.dumps(rep, indent=1))
        print('PREFLIGHT FAILED: nothing was run')
        return 2
    sid = 'pa_geocalib' + (f'_smoke{a.smoke}' if a.smoke else '')
    h = ST.begin(sid, {'weights': a.weights, 'views': [r['id'] for r in rows]}, force=a.force, config={'kind': 'geocalib', 'device': a.device, 'mock': RT.is_mock()})
    if h.skip:
        print(f'{sid}: already complete; nothing recomputed')
        return 0
    out = h.run.jsonl('geocalib.jsonl')
    if a.retry_failed:
        from ..common import records
        out.done -= {r['view_id'] for r in records.read_jsonl(h.path / 'geocalib.jsonl') if r.get('failed')}
    runner = None
    brk = ST.FailureBreaker()
    try:
        for i, r in enumerate(rows):
            if r['id'] in out.done:
                continue
            if runner is None:
                runner = ST.guarded(lambda: backends.geocalib_runner(a.weights, a.source, a.device, a.allow_kornia_stub, a.sha256 or None), 'GeoCalib')
                ST.atomic_write_text(h.path / 'runner_info.json', json.dumps({'preproc_backend': runner.preproc_backend, 'weights_sha256': runner.sha256, 'device': a.device}))
            try:
                rec = runner.calibrate(v6io.load_rgb(r))
                out.write({'view_id': r['id'], 'family': r['family'], 'gkey': r['gkey'], 'bucket': r['bucket'], **rec})
                brk.ok()
            except Exception as e:
                out.write({'view_id': r['id'], 'family': r['family'], 'failed': True, 'reason': f'{type(e).__name__}: {e}'})
                brk.fail(f'{type(e).__name__}: {e}')
            if (i + 1) % 50 == 0:
                h.progress(i + 1, len(rows))
        h.finish(n_views=len(rows), deviations=([] if runner is None or runner.preproc_backend == 'kornia' else ['kornia stub + torchvision resize: NOT valid for final numbers']))
    except BaseException as e:
        h.fail(f'{type(e).__name__}: {e}')
        raise
    finally:
        out.close()
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
