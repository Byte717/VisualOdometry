"""V607: foundation comparison + oracle ladder on the NEW development cohort (dev originals only; confirm/final never used), from the pixel caches.

Usage: v607_newcohort_ladder.py FOUNDATION [FOUNDATION ...]
Per view: raw AbsRel (unknown / true camera), best scalar, scalar+shift, inverse-affine, held-out-block 4x4 spatial oracle vs its matched global-scale control.
Aggregation: per-view -> mean per domain (av2, sun_kv1, sun_kv2, sun_realsense, sun_xtion) -> geometric mean over domains.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))


def main(argc, *argv):
    import numpy as np
    import pandas as pd
    from depthModelMax.v6 import campaign as C, cachedata as cd, oracle
    out = C.CAMPAIGN / 'experiments' / 'V607_newcohort_ladder'
    out.mkdir(parents=True, exist_ok=True)
    allrows = []
    for fname in argv[1:argc]:
        co = cd.Cohort(fname, views=('orig',), buckets=('dev',))
        for cam, logD in (('unknown', co.logD_u), ('known', co.logD_k)):
            for i in range(len(co)):
                ok = np.isfinite(co.gt[i]) & np.isfinite(logD[i])
                if ok.sum() < 300:
                    continue
                p, g = np.exp(logD[i][ok].astype(np.float64)), co.gt[i][ok].astype(np.float64)
                h, w = co.scal[i]['hw_gt']
                ys, xs = co.yx[i][ok, 0] * h - 0.5, co.yx[i][ok, 1] * w - 0.5
                L = oracle.ladder(p, g, ys, xs, (h, w), max_pixels=2048, seed=i)
                sp = L.get('spatial') or {}
                allrows.append({'foundation': fname, 'camera': cam, 'view_id': co.view_id[i], 'domain': co.domain[i], 'group': co.group[i], 'heldout_camera': bool(co.heldout_camera[i]),
                                'raw': L['absrel_raw'], 'scale': L['absrel_scale'], 'scale_shift': L['absrel_scale_shift'], 'inv_affine': L['absrel_inv_affine'],
                                'median_aligned': L['absrel_median_aligned'], 'log_scale_star': float(np.log(L['scale_s'])),
                                'sp_raw': sp.get('raw'), 'sp_global': sp.get('global_support'), 'sp_spatial': sp.get('spatial_support')})
    df = pd.DataFrame(allrows)
    df.to_csv(out / 'per_view.csv', index=False)
    rows = []
    for (f, cam), g in df.groupby(['foundation', 'camera']):
        r = {'foundation': f, 'camera': cam, 'n_views': len(g)}
        for k in ('raw', 'median_aligned', 'scale', 'scale_shift', 'inv_affine', 'sp_raw', 'sp_global', 'sp_spatial'):
            gg = g.dropna(subset=[k])
            per = gg.groupby('domain')[k].mean()
            r[f'composite_{k}'] = float(np.exp(np.log(per).mean()))
            for d, v in per.items():
                r[f'{d}_{k}'] = float(v)
        r['mean_log_scale_star'] = g.log_scale_star.mean(); r['sd_log_scale_star'] = g.log_scale_star.std()
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(out / 'composite.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(T[['foundation', 'camera', 'n_views', 'composite_raw', 'composite_median_aligned', 'composite_scale', 'composite_scale_shift', 'composite_inv_affine', 'composite_sp_raw', 'composite_sp_global', 'composite_sp_spatial', 'mean_log_scale_star', 'sd_log_scale_star']].round(4).to_string())
    print(T[['foundation', 'camera'] + [c for c in T.columns if c.endswith('_raw') and not c.startswith('composite') and not c.startswith('sp')]].round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
