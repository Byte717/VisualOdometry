"""GeoCalib gravity-convention check (PREPARED, NOT RUN). DIAGNOSTIC: uses ground-truth depth to fit a floor plane on indoor views (lower image third) and compares its
up-normal with GeoCalib's gravity vector under both sign conventions. Decides, BEFORE any pilot use, whether g_cam is the 'down' direction in a y-down camera frame.
Pass: on >= 70 % of floor-visible views one sign gives < 10 deg (and the other > 170 deg); the winning sign is written to the result and must be applied in pa/geocalib_wrapper
(a code change reviewed by the owner), never silently flipped at analysis time."""
from __future__ import annotations

import argparse
import sys

import numpy as np

from ..common import backends, geometry as GEO, runtime as RT, v6io
from ..pb.audit import gt_floor_up as _gt_floor_up
from . import common_smoke as CS


PLAUSIBLE_ABS_NZ = 0.85      # declared 2026-12-17 after the first 24-view run and a 60-view diagnosis showed that fits whose normal lies along the optical axis (|n_z| > 0.85: a wall facing the camera,
                             # not a floor) disagree by ~90 deg with ANY gravity estimate; both the unfiltered and the filtered fractions are reported


def gt_floor_up(rec):
    return _gt_floor_up(v6io.load_eval_depth(rec), rec['K'])


def main(argc, *argv):
    sys.dont_write_bytecode = True
    ap = argparse.ArgumentParser()
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--weights', default=str(RT.pilot_base() / 'weights' / 'geocalib-pinhole.tar'))
    ap.add_argument('--source', default=str(RT.pilot_base() / 'src' / 'GeoCalib'))
    a = ap.parse_args(argv[1:argc])
    if not CS.guard(a.execute, ['inference_cpu']):
        return 0
    runner = backends.geocalib_runner(a.weights, a.source, a.device)
    views = CS.pick_views(a.n, families=['arkit_ipad', 'sun_kv1', 'sun_kv2', 'sun_realsense', 'tum_fr1', 'tum_fr2', 'av2_ring'])
    rows = []
    for r in views:
        up, frac = gt_floor_up(r)
        if up is None:
            rows.append({'view': r['id'], 'floor': False})
            continue
        g = np.array(runner.calibrate(v6io.load_rgb(r))['g_cam'])          # canonical wrapper output
        rows.append({'view': r['id'], 'floor': True, 'floor_up': [float(x) for x in up], 'floor_frac': float(frac), 'angle_g_as_down_deg': GEO.angle_deg(-g, up), 'angle_g_as_up_deg': GEO.angle_deg(g, up)})
    for x in rows:
        x['plausible_floor'] = bool(x['floor'] and abs(x['floor_up'][2]) <= PLAUSIBLE_ABS_NZ)
    fl = [x for x in rows if x['floor'] and x['plausible_floor']]
    down_ok = np.mean([x['angle_g_as_down_deg'] < 10 for x in fl]) if fl else float('nan')
    up_ok = np.mean([x['angle_g_as_up_deg'] < 10 for x in fl]) if fl else float('nan')
    n_all = sum(1 for x in rows if x['floor'])
    res = {'n_floor_views_all': n_all, 'n_floor_views': len(fl), 'plausible_abs_nz': PLAUSIBLE_ABS_NZ, 'frac_down_unfiltered': float(np.mean([x['angle_g_as_down_deg'] < 10 for x in rows if x['floor']])) if n_all else None, 'frac_g_is_down': down_ok, 'frac_g_is_up': up_ok, 'convention': 'down' if down_ok >= 0.7 else ('up' if up_ok >= 0.7 else 'UNRESOLVED'), 'rows': rows}
    CS.report('geocalib_convention', res)
    return 0 if res['convention'] == 'down' else 1


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
