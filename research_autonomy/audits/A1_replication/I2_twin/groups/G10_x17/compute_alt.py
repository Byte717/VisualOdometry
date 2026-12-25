"""Alternative readings for the depth thresholds of the constant .0407 (rows L613.22, L613.23).

Cut photos (C36), true camera. Reads the 40 per-point files; writes alt_thresholds.json.
"""
import glob
import json
import os

import numpy as np

C_CONST = 0.0407


def main(argc: int, *argv: str) -> int:
    pts_dir, out = argv[1:3]
    ids, drv, lcs, ds = [], [], [], []
    for f in sorted(glob.glob(os.path.join(pts_dir, '*.npz'))):
        z = np.load(f, allow_pickle=False)
        pid = str(z['id'])
        ids.append(pid)
        drv.append(pid.split('/')[0])
        d = z['truth_C'].astype(np.float64)
        lcs.append(np.log(z['C36_K'].astype(np.float64) / d))
        ds.append(d)
    drives = sorted(set(drv))
    didx = np.array([drives.index(x) for x in drv])

    def deq(x):
        dm = [np.nanmean(x[didx == k]) if np.any(~np.isnan(x[didx == k])) else np.nan for k in range(len(drives))]
        return float(np.nanmean(dm))

    res = {}
    lc_all = np.concatenate(lcs)
    d_all = np.concatenate(ds)
    harm_pt = (np.abs(lc_all + C_CONST) > np.abs(lc_all))  # per point: constant raises |ln error|
    for width in (1.0, 2.0):
        edges = np.arange(0, 82, width)
        nb = len(edges) - 1
        share_harmed = []
        ppmean_deq = []
        photos_help_ppmean = []
        photos_help_med = []
        have = []
        for b in range(nb):
            m = (d_all >= edges[b]) & (d_all < edges[b + 1])
            share_harmed.append(float(harm_pt[m].mean()) if m.any() else np.nan)
            vals_pp, vals_med = [], []
            for lc, d in zip(lcs, ds):
                mm = (d >= edges[b]) & (d < edges[b + 1])
                if mm.any():
                    s = lc[mm]
                    vals_pp.append(np.mean(np.abs(s + C_CONST) - np.abs(s)))
                    e = np.median(s)
                    vals_med.append(abs(e + C_CONST) - abs(e))
                else:
                    vals_pp.append(np.nan)
                    vals_med.append(np.nan)
            vals_pp = np.array(vals_pp)
            vals_med = np.array(vals_med)
            ppmean_deq.append(deq(vals_pp) if np.any(~np.isnan(vals_pp)) else np.nan)
            photos_help_ppmean.append(int(np.sum(vals_pp < 0)))
            photos_help_med.append(int(np.sum(vals_med < 0)))
            have.append(int(np.sum(~np.isnan(vals_pp))))

        def first(pred):
            for b in range(nb):
                if pred(b):
                    return float(edges[b])
            return None

        res['width_%g' % width] = {
            'edges': edges[:21].tolist(),
            'share_points_harmed_pooled': [None if np.isnan(x) else round(x, 4) for x in share_harmed[:20]],
            'harm_ppmean_deq': [None if np.isnan(x) else round(x, 5) for x in ppmean_deq[:20]],
            'photos_helped_ppmean': photos_help_ppmean[:20],
            'photos_helped_bandmedian': photos_help_med[:20],
            'photos_with_points': have[:20],
            'first_bin_share_harmed_le_half': first(lambda b: not np.isnan(share_harmed[b]) and share_harmed[b] <= 0.5),
            'first_bin_ppmean_deq_help': first(lambda b: not np.isnan(ppmean_deq[b]) and ppmean_deq[b] <= 0),
            'first_bin_most_of_40_helped_ppmean': first(lambda b: photos_help_ppmean[b] > 20),
            'first_bin_most_of_40_helped_bandmedian': first(lambda b: photos_help_med[b] > 20),
        }
    # cumulative band beyond D with per-photo mean-of-points harm
    cnt = []
    for D in range(1, 41):
        c = 0
        for lc, d in zip(lcs, ds):
            m = d > D
            if m.any() and np.mean(np.abs(lc[m] + C_CONST) - np.abs(lc[m])) < 0:
                c += 1
        cnt.append(c)
    res['cum_far_photos_helped_ppmean_by_D_1_40'] = cnt
    res['cum_far_first_D_most_ppmean'] = next((D for D, c in zip(range(1, 41), cnt) if c > 20), None)
    # fixed bands that the paragraph's numbers suggest are not used; report coarse bands of the paper's own edges
    bands = [(0, 8), (8, 12), (12, 18), (18, 30), (30, 1e9)]
    out_b = {}
    for lo, hi in bands:
        m = (d_all >= lo) & (d_all < hi)
        vals_med = []
        for lc, d in zip(lcs, ds):
            mm = (d >= lo) & (d < hi)
            if mm.any():
                e = np.median(lc[mm])
                vals_med.append(abs(e + C_CONST) - abs(e))
            else:
                vals_med.append(np.nan)
        vals_med = np.array(vals_med)
        out_b['%g-%g' % (lo, hi)] = {'share_points': float(m.mean()), 'share_points_harmed': float(harm_pt[m].mean()),
                                     'harm_bandmedian_deq': deq(vals_med),
                                     'photos_helped_bandmedian': int(np.sum(vals_med < 0)),
                                     'photos_with_points': int(np.sum(~np.isnan(vals_med)))}
    res['coarse_bands'] = out_b
    with open(os.path.join(out, 'alt_thresholds.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
