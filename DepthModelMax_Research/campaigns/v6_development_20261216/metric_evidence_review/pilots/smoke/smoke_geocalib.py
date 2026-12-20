"""GeoCalib smoke test (PREPARED, NOT RUN): 3 views, CPU (and optionally MPS), weights-only load, output sanity, CPU-vs-MPS agreement.
Pass criteria: no exception; f_norm finite and in [0.3, 3]; |g| = 1 within 1e-3; forward time recorded; CPU/MPS f_norm within 2 % and gravity within 2 deg (if both run);
preproc_backend == 'kornia' (a stub run is reported as a DEVIATION, not a pass)."""
from __future__ import annotations

import argparse
import math
import sys

import numpy as np

from ..common import backends, runtime as RT, v6io
from . import common_smoke as CS


def main(argc, *argv):
    sys.dont_write_bytecode = True
    ap = argparse.ArgumentParser()
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--compare-mps', action='store_true')
    ap.add_argument('--weights', default=str(RT.pilot_base() / 'weights' / 'geocalib-pinhole.tar'))
    ap.add_argument('--source', default=str(RT.pilot_base() / 'src' / 'GeoCalib'))
    ap.add_argument('--allow-kornia-stub', action='store_true')
    a = ap.parse_args(argv[1:argc])
    if not CS.guard(a.execute, ['inference_cpu'] + (['inference_mps'] if a.compare_mps or a.device == 'mps' else [])):
        return 0
    views = CS.pick_views(3)
    res = {'views': [], 'pass': True, 'deviations': []}
    devs = [a.device] + (['mps'] if a.compare_mps and a.device != 'mps' else [])
    runners = {d: backends.geocalib_runner(a.weights, a.source, d, a.allow_kornia_stub) for d in devs}
    for r in views:
        rgb = v6io.load_rgb(r)
        outs = {d: rn.calibrate(rgb) for d, rn in runners.items()}
        o = outs[a.device]
        ok = math.isfinite(o['f_norm']) and 0.3 < o['f_norm'] < 3 and abs(np.linalg.norm(o['g_cam']) - 1) < 1e-3
        row = {'view': r['id'], 'family': r['family'], 'f_norm': o['f_norm'], 'g_cam': o['g_cam'], 'forward_s': o['forward_s'], 'sane': bool(ok)}
        if len(outs) > 1:
            b = outs['mps']
            row['cpu_mps_focal_rel_diff'] = abs(b['f_norm'] / o['f_norm'] - 1)
            row['cpu_mps_gravity_deg'] = math.degrees(math.acos(float(np.clip(np.dot(o['g_cam'], b['g_cam']), -1, 1))))
            ok = ok and row['cpu_mps_focal_rel_diff'] < 0.02 and row['cpu_mps_gravity_deg'] < 2
        res['pass'] &= bool(ok)
        res['views'].append(row)
    if any(rn.preproc_backend != 'kornia' for rn in runners.values()):
        res['deviations'].append('kornia stub / torchvision resize used: NOT a pass for final numbers')
        res['pass'] = False
    CS.report('geocalib', res)
    return 0 if res['pass'] else 1


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
