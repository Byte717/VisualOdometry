"""V6S2-02d: independent decoding verification of ARKitScenes samples. Compares the FARO-mesh highres depth (saved sample, upright) with the INDEPENDENT Apple-LiDAR lowres depth
(256x192, same wide camera) re-read from the same zip and rotated identically. Tests: (1) unit/scale: median ratio highres/LiDAR over mutually valid, high-confidence pixels;
(2) planar-z vs range: slope b of log(ratio) against log(r), r = sqrt(1+((u-cx)/fx)^2+((v-cy)/fy)^2) (b ~ 0 -> same convention; b ~ 1 -> highres is range);
(3) registration: best integer shift (in lowres pixels) of the LiDAR map maximising agreement. Usage: b05_verify_arkit.py [n=60]"""
import json
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))
BASE = 'https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1'


def main(argc, *argv):
    import cv2
    import numpy as np
    from b04_fetch_arkit import rotate_upright
    from depthModelMax.v6 import campaign as C, data as D
    from depthModelMax.v6.remotezip import RangeFile
    n = int(argv[1]) if argc > 1 else 60
    recs = [json.loads(l) for l in (C.CAMPAIGN / 'manifests' / 'arkitscenes_samples.jsonl').read_text().splitlines()]
    recs = D.stable_pick(recs, lambda r: r['id'], n, 'verify')
    zips, rows, nbytes = {}, [], 0
    for r in recs:
        vid = r['source_video']
        if vid not in zips:
            zips[vid] = RangeFile(f"{BASE}/upsampling/{r['fold_apple']}/{vid}.zip")
        z = zipfile.ZipFile(zips[vid])
        t = r['source_frame']
        lo = cv2.imdecode(np.frombuffer(z.read(f'{vid}/lowres_depth/{t}.png'), np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        cf = cv2.imdecode(np.frombuffer(z.read(f'{vid}/confidence/{t}.png'), np.uint8), cv2.IMREAD_UNCHANGED)
        dummy = np.zeros(lo.shape + (3,), np.uint8)
        _, lo_u, _ = rotate_upright(dummy, lo, (1, 1, 0, 0), r['sky_direction'])
        _, cf_u, _ = rotate_upright(dummy, cf.astype(np.float32), (1, 1, 0, 0), r['sky_direction'])
        rgb, hi = D.load_sample(C.SCRATCH / 'data' / 'arkitscenes', r['id'])
        H, W = hi.shape
        lo_big = cv2.resize(lo_u, (W, H), interpolation=cv2.INTER_NEAREST)
        cf_big = cv2.resize(cf_u, (W, H), interpolation=cv2.INTER_NEAREST)
        ok = (hi > 0.2) & (lo_big > 0.2) & (cf_big >= 2) & (hi < 6) & (lo_big < 6)
        if ok.sum() < 5000:
            continue
        fx, fy, cx, cy = r['K']
        vv, uu = np.mgrid[0:H, 0:W]
        rr = np.sqrt(1 + ((uu - cx) / fx) ** 2 + ((vv - cy) / fy) ** 2)
        lr = np.log(hi[ok] / lo_big[ok])
        A = np.stack([np.ones(ok.sum()), np.log(rr[ok])], 1)
        coef = np.linalg.lstsq(A, lr, rcond=None)[0]
        # registration: shift the lowres map by up to +-3 lowres pixels (scale H/lo_h) and compare the median absolute log ratio
        best = (9, 0, 0)
        sy, sx = H / lo_u.shape[0], W / lo_u.shape[1]
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                sh = np.roll(lo_big, (int(dy * sy), int(dx * sx)), (0, 1))
                m2 = (hi > 0.2) & (sh > 0.2) & (hi < 6) & (sh < 6) & (cf_big >= 2)
                e = float(np.median(np.abs(np.log(hi[m2] / sh[m2])))) if m2.sum() > 5000 else 9
                best = min(best, (e, dy, dx))
        rows.append({'id': r['id'], 'median_ratio_hi_over_lidar': float(np.exp(np.median(lr))), 'log_ratio_intercept': float(coef[0]), 'slope_vs_log_range_factor': float(coef[1]),
                     'median_abs_log_ratio': float(np.median(np.abs(lr))), 'best_shift_lowres_px': (best[1], best[2]), 'n_px': int(ok.sum()), 'r_max': float(rr.max())})
    nbytes = sum(z.bytes_fetched for z in zips.values())
    C.ledger_add({'kind': 'download', 'what': f'ARKitScenes verification reads (lowres_depth/confidence, {len(rows)} frames)', 'source': BASE, 'actual_bytes': nbytes,
                  'purpose': 'V6S2-02 decoding verification', 'license': 'Apple ARKitScenes licence', 'cleanup': 'nothing stored'})
    ratios = np.array([r['median_ratio_hi_over_lidar'] for r in rows]); sl = np.array([r['slope_vs_log_range_factor'] for r in rows])
    summ = {'n_frames': len(rows), 'median_ratio_median': float(np.median(ratios)), 'ratio_p10_p90': [float(np.percentile(ratios, 10)), float(np.percentile(ratios, 90))],
            'slope_median': float(np.median(sl)), 'slope_p10_p90': [float(np.percentile(sl, 10)), float(np.percentile(sl, 90))],
            'median_abs_log_ratio_median': float(np.median([r['median_abs_log_ratio'] for r in rows])),
            'shift_mode': max(set(map(tuple, [r['best_shift_lowres_px'] for r in rows])), key=[tuple(r['best_shift_lowres_px']) for r in rows].count), 'bytes': nbytes}
    print(summ)
    C.save_json(C.CAMPAIGN / 'session2' / 'experiments' / 'V6S2-02_data_verification' / 'arkit_verification.json', {'summary': summ, 'per_frame': rows})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
