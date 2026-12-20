"""Dense-pass smoke test (PREPARED, NOT RUN): 3 views, one foundation.
Checks (1) PARITY: the solver-focal depth sampled with pilots.common.sampling at the cache's pixels reproduces the cached logD_u (the cache path resizes to the GT grid, ours
samples the fed grid bilinearly: tolerance median |dlogD| < 0.02); (2) the reference NumPy re-solve (common.resolve) agrees with the V6/MoGe solver at a forced focal
(median relative depth difference < 3 %); (3) CPU vs MPS agreement when --compare-mps (median |dlogD| < 0.01); (4) forward/solve times, peak memory (resource.getrusage)."""
from __future__ import annotations

import argparse
import resource
import sys
import time

import numpy as np

from ..common import backends, deploy_geometry as DG, records, resolve as R, sampling, v6io
from . import common_smoke as CS


def main(argc, *argv):
    sys.dont_write_bytecode = True
    ap = argparse.ArgumentParser()
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps'])
    ap.add_argument('--foundation', default='A.vitl')
    ap.add_argument('--compare-mps', action='store_true')
    a = ap.parse_args(argv[1:argc])
    if not CS.guard(a.execute, ['foundation_weights_read', 'foundation_dense_pass', 'inference_cpu'] + (['inference_mps'] if a.device == 'mps' or a.compare_mps else [])):
        return 0
    devices = [a.device] + (['mps'] if a.compare_mps and a.device != 'mps' else [])
    fms = {d: backends.load_foundation(a.foundation, d) for d in devices}
    res = {'foundation': a.foundation, 'views': [], 'pass': True}
    for r in CS.pick_views(3):
        rgb = v6io.load_rgb(r)
        ev = v6io.load_eval_cache(a.foundation, r['id'])
        row, lds = {'view': r['id']}, {}
        for d, (fm, feed, tokens) in fms.items():
            img, Kf = feed(rgb, r['K'])
            t0 = time.perf_counter()
            raw = fm.raw(img, tokens)
            row[f'forward_s_{d}'] = time.perf_counter() - t0
            arm = DG.depth_maps(fm, raw, {'solver': None})['solver']
            lds[d] = sampling.log_depth_at(arm['depth'], ev['yx'])
            if d == a.device:
                dd = np.nanmedian(np.abs(lds[d] - ev['logD_u']))
                row['parity_vs_cache_median_abs_dlogD'] = float(dd)
                f2 = arm['focal'] * 1.1                                            # reference solver vs V6 solver at a forced focal
                v6 = np.asarray(DG.to_np(fm.metric(raw, None, 'lm', focal=f2)['depth']), float)
                pts, msk = DG.to_np(raw['points']), DG.to_np(raw['mask'])
                pts, msk = (pts[0], msk[0]) if pts.ndim == 4 else (pts, msk)
                msk = msk > 0.5
                ref, _ = R.planar_depth(pts, msk, f2, scale=float(np.asarray(DG.to_np(raw['scale'])).ravel()[0]) if raw.get('scalefield') is None else 1.0)
                row['reference_solver_median_rel_diff'] = float(np.nanmedian(np.abs(ref / v6 - 1))) if raw.get('scalefield') is None else None
        if len(lds) > 1:
            row['cpu_mps_median_abs_dlogD'] = float(np.nanmedian(np.abs(lds['cpu'] - lds['mps'])))
        ok = row['parity_vs_cache_median_abs_dlogD'] < 0.02 and (row.get('reference_solver_median_rel_diff') in (None,) or row['reference_solver_median_rel_diff'] < 0.03) \
            and row.get('cpu_mps_median_abs_dlogD', 0) < 0.01
        res['pass'] &= bool(ok)
        res['views'].append(row)
    res['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    CS.report('dense_pass', res)
    return 0 if res['pass'] else 1


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
