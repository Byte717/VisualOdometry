"""ITR-07 (GT-support bias of the oracle target) and ITR-08 (Xtion focal/offset audit, data-level checks only).
Usage: itr07_08.py FOUNDATION   (both regimes). ITR-07: y* recomputed on a lidar-like pixel support (importance weights rho_AV2(yx)/rho_family(yx), 8x8 histogram) for dense families, and for AV2
on a depth-capped (<=10 m) and on a dense-uniform support (weights rho_uniform/rho_AV2). ITR-08: solver focal error delta_f = log f_u - log f_true per family; y*_K and y*_U per family;
depth-binned pred/gt ratios are in V6S2-04 diagnostics."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s2common import *


def hist_w(yx_ref, yx_tgt, nb=8):
    def h(yx):
        v = yx[np.isfinite(yx[..., 0])]
        H, _, _ = np.histogram2d(v[:, 0], v[:, 1], bins=nb, range=[[0, 1], [0, 1]])
        return (H + 0.5) / (H + 0.5).sum()
    return h(yx_ref), h(yx_tgt)


def wmed_ystar(logD, gt, w):
    p = np.exp(logD.astype(np.float64)); g = gt.astype(np.float64)
    return np.log(cd.weighted_median_rows(g / p, (p / g) * w))


def main(argc, *argv):
    import json
    f = argv[1]
    res = {'foundation': f, 'itr07': {}, 'itr08': {}}
    for regime in ('U', 'K'):
        W = make_world(f, regime)
        co = W.co
        yx = co.yx
        nb = 8
        fam_hist = {}
        for fam in np.unique(W.fam):
            sel = W.fam == fam
            fam_hist[fam] = np.histogram2d(yx[sel][..., 0][np.isfinite(yx[sel][..., 0])], yx[sel][..., 1][np.isfinite(yx[sel][..., 1])], bins=nb, range=[[0, 1], [0, 1]])[0] + 0.5
        for k in fam_hist:
            fam_hist[k] = fam_hist[k] / fam_hist[k].sum()
        ref = fam_hist['av2_ring']
        uni = np.full((nb, nb), 1 / nb ** 2)
        def weights(i, target_h, own_h):
            by = np.clip((yx[i][:, 0] * nb).astype(int), 0, nb - 1); bx = np.clip((yx[i][:, 1] * nb).astype(int), 0, nb - 1)
            ok = np.isfinite(yx[i][:, 0])
            w = np.ones(yx.shape[1]); w[ok] = target_h[by[ok], bx[ok]] / own_h[by[ok], bx[ok]]
            w[~ok] = 0
            return w
        out = {}
        for fam in np.unique(W.fam):
            idx = np.nonzero((W.fam == fam) & W.ok)[0]
            if fam == 'av2_ring':
                ws = np.stack([weights(i, uni, ref) for i in idx])                       # dense-uniform support
                y_u = wmed_ystar(W.logD[idx], co.gt[idx], ws)
                gcap = np.where(co.gt[idx] <= 10.0, co.gt[idx], np.nan)
                y_c = cd.oracle_log_scale(W.logD[idx], gcap)
                d1, d2 = y_u - W.ystar[idx], y_c - W.ystar[idx]
                out[fam] = {'n': len(idx), 'dense_uniform_support_mean_delta': float(np.nanmean(d1)), 'dense_uniform_sd_delta': float(np.nanstd(d1)),
                            'cap10m_mean_delta': float(np.nanmean(d2)), 'cap10m_sd_delta': float(np.nanstd(d2))}
            else:
                ws = np.stack([weights(i, ref, fam_hist[fam]) for i in idx])             # lidar-like support
                y_l = wmed_ystar(W.logD[idx], co.gt[idx], ws)
                d = y_l - W.ystar[idx]
                out[fam] = {'n': len(idx), 'lidar_like_support_mean_delta': float(np.nanmean(d)), 'lidar_like_sd_delta': float(np.nanstd(d)), 'mean_abs_ystar': float(np.mean(np.abs(W.ystar[idx])))}
        res['itr07'][regime] = out
        if regime == 'U':
            d8 = {}
            for fam in np.unique(W.fam):
                s = W.fam == fam
                dlt = co.log_f_u[s] - co.log_f_true[s]
                d8[fam] = {'n': int(s.sum()), 'delta_f_mean': float(dlt.mean()), 'delta_f_sd': float(dlt.std()), 'ystar_U_mean': float(W.ystar[s & W.ok].mean())}
            res['itr08']['solver_focal_error_by_family'] = d8
        else:
            res['itr08']['ystar_K_by_family'] = {fam: float(W.ystar[(W.fam == fam) & W.ok].mean()) for fam in np.unique(W.fam)}
    C.save_json(C.CAMPAIGN / 'session2' / 'experiments' / 'ITR-07_08' / f'itr07_08_{f}.json', res)
    for r in ('U', 'K'):
        print(f, r, {k: {kk: round(vv, 3) for kk, vv in v.items() if kk != 'n'} for k, v in res['itr07'][r].items()})
    print(f, 'delta_f', {k: round(v['delta_f_mean'], 3) for k, v in res['itr08']['solver_focal_error_by_family'].items()})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
