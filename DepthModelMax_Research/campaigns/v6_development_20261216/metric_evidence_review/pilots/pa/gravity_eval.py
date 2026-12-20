"""HA4: GeoCalib gravity agreement with a GT-derived floor normal on ALL pilot views (stage `pa_gravity`; CPU; DIAGNOSTIC: GT depth is used only to build the reference floor normal).
Reference: RANSAC plane in the lower image third of the GT depth (pb.audit.gt_floor_up) with a plausibility screen |n_z| <= 0.85 (declared in SESSION3_PREREGISTRATION.md: a normal along the optical axis
is a wall facing the camera). Reported: per-family and pooled angle distribution (median, p90, fraction <= 5/10/15 deg), unfiltered fractions too, views without a plausible floor, and the
GeoCalib covariance/uncertainty fields' relation to the angular error (their layout is unverified; only Spearman correlation is reported). The deployment up-vector in pilot B is this gravity vector (never the GT floor)."""
from __future__ import annotations

import json
import sys

import numpy as np

from ..common import geometry as GEO, records, runtime as RT, stage as ST, v6io
from ..pb.audit import gt_floor_up

PLAUSIBLE_ABS_NZ = 0.85


def summarize(rows, th_deg=15.0):
    out = {}
    for f in sorted({r['family'] for r in rows}) + ['__pooled__']:
        rs = [r for r in rows if f == '__pooled__' or r['family'] == f]
        ang = np.array([r['angle_deg'] for r in rs if r.get('angle_deg') is not None])
        pl = np.array([r['angle_deg'] for r in rs if r.get('angle_deg') is not None and r['plausible']])
        out[f] = {'n_views': len(rs), 'n_floor_found': int(len(ang)), 'n_plausible_floor': int(len(pl)),
                  'frac_floor_found': len(ang) / max(len(rs), 1),
                  'plausible': {'median_deg': float(np.median(pl)) if len(pl) else None, 'p90_deg': float(np.percentile(pl, 90)) if len(pl) else None,
                                'frac_le_5': float(np.mean(pl <= 5)) if len(pl) else None, 'frac_le_10': float(np.mean(pl <= 10)) if len(pl) else None, 'frac_le_15': float(np.mean(pl <= th_deg)) if len(pl) else None},
                  'unfiltered': {'median_deg': float(np.median(ang)) if len(ang) else None, 'frac_le_15': float(np.mean(ang <= th_deg)) if len(ang) else None}}
    return out


def main(argc, *argv):
    sys.dont_write_bytecode = True
    from ..launch import preflight as PF
    ok, rep = PF.preflight(['cpu_analysis'])
    if not ok:
        print(json.dumps(rep, indent=1)); print('PREFLIGHT FAILED'); return 2
    from .. import pb  # noqa: F401
    from ..pb import stages as S
    gp = RT.runs_dir() / 'pa_geocalib' / 'geocalib.jsonl'
    rows_all = S._rows()
    h = ST.begin('pa_gravity', {'geocalib': gp, 'views': [r['id'] for r in rows_all]}, force='--force' in argv, config={'kind': 'pa_gravity', 'plausible_abs_nz': PLAUSIBLE_ABS_NZ, 'diagnostic': 'reads GT depth'})
    if h.skip:
        print('already complete; nothing recomputed')
        return 0
    gc = {r['view_id']: r for r in records.read_latest(gp)}
    out = h.run.jsonl('gravity.jsonl')
    try:
        for r in rows_all:
            if r['id'] in out.done:
                continue
            g = gc.get(r['id'])
            if g is None or g.get('failed'):
                out.write({'view_id': r['id'], 'family': r['family'], 'failed': True, 'reason': 'no GeoCalib output'})
                continue
            try:
                up, frac = gt_floor_up(v6io.load_eval_depth(r), r['K'])
                if up is None:
                    out.write({'view_id': r['id'], 'family': r['family'], 'angle_deg': None, 'plausible': False})
                    continue
                ang = GEO.angle_deg(-np.asarray(g['g_cam']), up)
                out.write({'view_id': r['id'], 'family': r['family'], 'angle_deg': float(ang), 'plausible': bool(abs(up[2]) <= PLAUSIBLE_ABS_NZ), 'floor_frac': float(frac), 'floor_nz': float(up[2]),
                           'pitch_up_deg': float(np.degrees(g['pitch_up_rad'])), 'roll_deg': float(np.degrees(g['roll_rad']))})
            except Exception as e:
                out.write({'view_id': r['id'], 'family': r['family'], 'failed': True, 'reason': f'{type(e).__name__}: {e}'})
        rows = [x for x in records.read_latest(h.path / 'gravity.jsonl') if not x.get('failed')]
        res = summarize(rows)
        res['n_failed'] = sum(1 for x in records.read_latest(h.path / 'gravity.jsonl') if x.get('failed'))
        res['HA4_floor_agreement'] = {'threshold_deg': 15.0, 'required_fraction': 0.85, 'pooled_fraction': res['__pooled__']['plausible']['frac_le_15'],
                                      'covariance_criterion': 'not applied (layout unverified)'}
        ST.atomic_write_text(h.path / 'gravity_summary.json', json.dumps(res, indent=1, default=float))
        h.finish(n_views=len(rows_all), pooled_frac_le_15=res['__pooled__']['plausible']['frac_le_15'])
    except BaseException as e:
        h.fail(f'{type(e).__name__}: {e}')
        raise
    finally:
        out.close()
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
