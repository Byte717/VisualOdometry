"""Diagnostic for the A3 convention check (CPU): per view, GeoCalib g_cam, the GT-derived floor normal, their angle, the fraction of lower-third pixels on the floor plane, and the gravity-implied
roll/pitch. Purpose: decide whether the ~90 degree disagreements are GeoCalib failures (roll) or floor-plane-fit failures (GT diagnostic picked a wall). GT is used for DIAGNOSIS only."""
from __future__ import annotations

import json
import sys

import numpy as np

from ..common import backends, geometry as GEO, runtime as RT, v6io
from ..pb.audit import gt_floor_up
from . import common_smoke as CS


def main(argc, *argv):
    sys.dont_write_bytecode = True
    if not CS.guard('--execute' in argv, ['inference_cpu']):
        return 0
    n = int(argv[argv.index('--n') + 1]) if '--n' in argv else 60
    runner = backends.geocalib_runner(str(RT.pilot_base() / 'weights' / 'geocalib-pinhole.tar'), str(RT.pilot_base() / 'src' / 'GeoCalib'), 'cpu')
    rows = []
    for r in CS.pick_views(n, families=['arkit_ipad', 'sun_kv1', 'sun_kv2', 'sun_realsense', 'tum_fr1', 'tum_fr2', 'av2_ring']):
        up, frac = gt_floor_up(v6io.load_eval_depth(r), r['K']) if False else gt_floor_up(v6io.load_eval_depth(r), r['K'])
        g = np.array(runner.calibrate(v6io.load_rgb(r))['g_cam'])
        rows.append({'view': r['id'], 'family': r['family'], 'hw': list(r['hw']), 'g': g.round(3).tolist(), 'floor_up': None if up is None else np.round(up, 3).tolist(), 'floor_frac': frac,
                     'angle_g_as_up': None if up is None else GEO.angle_deg(g, up)})
    CS.report('geocalib_gravity_diagnosis', {'rows': rows})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
