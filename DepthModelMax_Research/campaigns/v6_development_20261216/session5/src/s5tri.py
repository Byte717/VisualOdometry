"""S5 follow-up (post-E0 task 4): correspondence-based METRIC TRIANGULATION on the retained calibrated pairs. Independent of any depth model: SIFT matches between the two views are filtered
with the KNOWN epipolar geometry (true K, R, t), triangulated with the metric baseline, and gated by parallax angle and reprojection error. The triangulated metric depth z_tri is then
(a) compared with GT where GT exists (accuracy of the geometry), (b) compared with the frozen foundation's depth at the same keypoints -> per-image scale estimate y_tri = median(log z_tri - log D).
Unlike Session 5's estimator (reprojecting PREDICTED depth, sensitive mainly to t_z/z), this uses image disparity, i.e. lateral parallax as well.
Usage: s5tri.py [limit=N]  -> experiments/tri_pairs.jsonl (one row per pair; keypoint arrays in experiments/tri_kp/*.npz)"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import cv2
import torch
sys.path.insert(0, str(Path(__file__).parent))
import s5common as S
from depthModelMax.v6.mv import geometry as G

DT = torch.float64


def skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def match(a, b, ratio=0.8):
    sift = cv2.SIFT_create(nfeatures=4000)
    ga, gb = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    ka, da = sift.detectAndCompute(ga, None)
    kb, db = sift.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    m12 = bf.knnMatch(da, db, k=2)
    good = {m[0].queryIdx: m[0].trainIdx for m in m12 if len(m) == 2 and m[0].distance < ratio * m[1].distance}
    m21 = bf.knnMatch(db, da, k=1)
    back = {m[0].queryIdx: m[0].trainIdx for m in m21 if m}
    pairs = [(i, j) for i, j in good.items() if back.get(j) == i]
    if len(pairs) < 20:
        return None
    pa = np.array([ka[i].pt for i, _ in pairs]); pb = np.array([kb[j].pt for _, j in pairs])
    return pa, pb                                       # OpenCV keypoint coordinates are pixel-centre = integer (same convention as K in V6)


def triangulate(pa, pb, KA, KB, R, t, epi_px=1.5, min_deg=1.0, max_reproj=2.0):
    fa, fb = np.array([[KA[0], 0, KA[2]], [0, KA[1], KA[3]], [0, 0, 1]]), np.array([[KB[0], 0, KB[2]], [0, KB[1], KB[3]], [0, 0, 1]])
    F = np.linalg.inv(fb).T @ skew(t) @ R @ np.linalg.inv(fa)
    xa = np.c_[pa, np.ones(len(pa))]; xb = np.c_[pb, np.ones(len(pb))]
    l = xa @ F.T                                         # epipolar lines in B
    d = np.abs((l * xb).sum(1)) / np.sqrt(l[:, 0] ** 2 + l[:, 1] ** 2 + 1e-12)
    keep = d < epi_px
    ra = (np.linalg.inv(fa) @ xa.T).T; rb = (np.linalg.inv(fb) @ xb.T).T
    Rra = ra @ R.T
    # solve lam_a * (R ra) - lam_b * rb = -t  (least squares)
    A1, A2 = Rra, -rb
    M11, M12, M22 = (A1 * A1).sum(1), (A1 * A2).sum(1), (A2 * A2).sum(1)
    b1, b2 = -(A1 * t).sum(1), -(A2 * t).sum(1)
    det = M11 * M22 - M12 ** 2
    ok_det = np.abs(det) > 1e-12
    la = np.where(ok_det, (b1 * M22 - b2 * M12) / np.where(ok_det, det, 1), np.nan)
    lb = np.where(ok_det, (M11 * b2 - M12 * b1) / np.where(ok_det, det, 1), np.nan)
    Xa = ra * la[:, None]
    Xb = Xa @ R.T + t
    ang = np.degrees(np.arccos(np.clip((Rra * rb).sum(1) / (np.linalg.norm(Rra, axis=1) * np.linalg.norm(rb, axis=1)), -1, 1)))
    # reprojection error in B
    zb = Xb[:, 2]
    ub = KB[0] * Xb[:, 0] / np.where(zb == 0, 1e-9, zb) + KB[2]; vb = KB[1] * Xb[:, 1] / np.where(zb == 0, 1e-9, zb) + KB[3]
    rep = np.hypot(ub - pb[:, 0], vb - pb[:, 1])
    good = keep & ok_det & (la > 0.05) & (zb > 0.05) & (ang >= min_deg) & (rep < max_reproj)
    return good, la, ang, rep


def run_pair(A, B, mask_a=None, mask_b=None):
    m = match(A['rgb'], B['rgb'])
    if m is None:
        return None
    pa, pb = m
    T = G.rel_pose(torch.from_numpy(A['T_wc']), torch.from_numpy(B['T_wc'])).numpy()
    R, t = T[:3, :3], T[:3, 3]
    good, la, ang, rep = triangulate(pa, pb, A['K'], B['K'], R, t)
    if mask_a is not None:
        ia = np.clip(np.round(pa).astype(int), 0, np.array(mask_a.shape)[::-1] - 1)
        good &= ~mask_a[ia[:, 1], ia[:, 0]]
    if mask_b is not None:
        ib = np.clip(np.round(pb).astype(int), 0, np.array(mask_b.shape)[::-1] - 1)
        good &= ~mask_b[ib[:, 1], ib[:, 0]]
    if good.sum() < 10:
        return {'n_match': int(len(pa)), 'n_good': int(good.sum())}
    lat = float(np.linalg.norm(t[:2]) / max(np.linalg.norm(t), 1e-12))
    return {'n_match': int(len(pa)), 'n_good': int(good.sum()), 'pa': pa[good], 'z': la[good], 'ang': ang[good], 'baseline': float(np.linalg.norm(t)), 'lateral_frac': lat, 'tz': float(t[2])}


def pred_sampler(foundation, vid, regime, hw):
    import s5diag
    p = s5diag.Pred(foundation, vid, regime, hw)
    return p


def main(argc, *argv):
    import s5diag
    o = dict(a.split('=', 1) for a in argv[1:argc])
    pairs = [{'anchor': p['anchor'], 'partner': p['partner'], 'kind': 'av2', 'log': p['log'], 'camera': p['camera']} for p in S.av2_pairs()]
    pairs += [{**p, 'kind': 'eth3d'} for p in json.loads((S.S5 / 'manifests' / 'eth3d_pairs.json').read_text())]
    if 'limit' in o:
        pairs = pairs[::max(1, len(pairs) // int(o['limit']))]
    out = S.S5 / 'experiments' / 'tri_pairs.jsonl'
    (S.S5 / 'experiments' / 'tri_kp').mkdir(exist_ok=True)
    rows, cache_mv, t0 = [], {}, time.time()
    for k, p in enumerate(pairs):
        A, B = S.load_view(p['anchor']), S.load_view(p['partner'])
        ma = mb = None
        if p['kind'] == 'av2':
            lg = S.log_of(p['log'])
            mv = cache_mv.setdefault(p['log'], lg.moving_tracks())
            ma, mb = lg.moving_cuboid_mask(p['camera'], A['ts'], A['K'], A['hw'], mv), lg.moving_cuboid_mask(p['camera'], B['ts'], B['K'], B['hw'], mv)
        r = run_pair(A, B, ma, mb)
        row = {'anchor': p['anchor'], 'partner': p['partner'], 'kind': p['kind'], 'group': A['group']}
        if r is None:
            row.update({'n_good': 0, 'n_match': 0})
        else:
            row.update({kk: v for kk, v in r.items() if not isinstance(v, np.ndarray)})
            if 'pa' in r:
                gt = A['depth']
                h, w = gt.shape
                ui, vi = np.clip(np.round(r['pa'][:, 0]).astype(int), 0, w - 1), np.clip(np.round(r['pa'][:, 1]).astype(int), 0, h - 1)
                # nearest valid GT within a 3x3 window (AV2 LiDAR is sparse)
                g = np.zeros(len(ui))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        gv = gt[np.clip(vi + dy, 0, h - 1), np.clip(ui + dx, 0, w - 1)]
                        g = np.where((g == 0) & (gv > 0), gv, g)
                np.savez_compressed(S.S5 / 'experiments' / 'tri_kp' / f"{p['anchor']}__{p['partner']}.npz", pa=r['pa'], z=r['z'], ang=r['ang'], gt=g)
                m = g > 0
                row['n_with_gt'] = int(m.sum())
                if m.sum() >= 5:
                    lr = np.log(r['z'][m]) - np.log(g[m])
                    row['tri_vs_gt_median_logratio'] = float(np.median(lr)); row['tri_vs_gt_median_abs'] = float(np.median(np.abs(lr)))
        rows.append(row)
        if (k + 1) % 100 == 0:
            print(k + 1, len(pairs), f'{time.time() - t0:.0f}s', flush=True)
    out.write_text('\n'.join(json.dumps(r) for r in rows))
    print('done', len(rows))
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
