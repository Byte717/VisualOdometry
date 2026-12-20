"""V6S2-02a: selective acquisition of ARKitScenes (upsampling subset: 1920x1440 wide RGB + FARO-mesh highres depth; raw wide_intrinsics).
Per selected video: ranged reads of the zip central directory + a few frames (never the whole archive); bytes counted through RangeFile.
Group = visit_id (venue). Partition by depthModelMax.v6.data.bucket('arkitscenes', visit_id); the `final` bucket is never fetched.
Orientation: images are rotated to upright from metadata sky_direction (Up: none, Left: 90 deg clockwise, Right: 90 deg counter-clockwise, Down: 180) and K is
transformed accordingly. Usage: b04_fetch_arkit.py [n_train=150] [n_dev=80] [n_confirm=40] [frames=3] [byte_cap=3.0e9]"""
import csv
import io
import json
import sys
import threading
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
BASE = 'https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1'


def rotate_upright(rgb, depth, K, sky):
    """Rotate to upright. K=(fx,fy,cx,cy) in the pixel-corner convention of the pincam file on the stored (h,w) grid; pixel-centre rotation by k*90 deg."""
    import numpy as np
    h, w = depth.shape
    fx, fy, cx, cy = K
    if sky == 'Up':
        return rgb, depth, K
    if sky == 'Down':                       # 180
        return rgb[::-1, ::-1].copy(), depth[::-1, ::-1].copy(), (fx, fy, w - cx, h - cy)
    if sky == 'Left':                       # sky at the left of the stored image -> rotate clockwise 90: new(u',v') = (h - v, u)
        return np.rot90(rgb, -1).copy(), np.rot90(depth, -1).copy(), (fy, fx, h - cy, cx)
    if sky == 'Right':                      # counter-clockwise 90: new(u',v') = (v, w - u)
        return np.rot90(rgb, 1).copy(), np.rot90(depth, 1).copy(), (fy, fx, cy, w - cx)
    raise ValueError(sky)


def main(argc, *argv):
    import cv2
    import numpy as np
    from depthModelMax.v6 import campaign as C, data as D
    from depthModelMax.v6.remotezip import RangeFile
    o = dict(a.split('=', 1) for a in argv[1:argc])
    quota = {'train': int(o.get('n_train', 150)), 'dev': int(o.get('n_dev', 80)), 'confirm': int(o.get('n_confirm', 40))}
    nfr = int(o.get('frames', 3))
    cap = float(o.get('byte_cap', 3.0e9))
    meta_txt = urllib.request.urlopen(f'{BASE}/upsampling/metadata.csv', timeout=60).read().decode()
    rows = list(csv.DictReader(meta_txt.splitlines()))
    by_visit = {}
    for r in rows:
        by_visit.setdefault(r['visit_id'], []).append(r)
    plan = []
    for b, n in quota.items():
        visits = [v for v in by_visit if D.bucket('arkitscenes', v) == b]
        for v in D.stable_pick(visits, lambda x: x, n, 'ark_visit'):
            r = D.stable_pick(by_visit[v], lambda x: x['video_id'], 1, 'ark_video')[0]
            plan.append((b, v, r))
    out_dir = C.SCRATCH / 'data' / 'arkitscenes'
    man_path = C.CAMPAIGN / 'manifests' / 'arkitscenes_samples.jsonl'
    done = {json.loads(l)['source_video'] for l in man_path.read_text().splitlines()} if man_path.exists() else set()
    plan = [p for p in plan if p[2]['video_id'] not in done]
    print('visits available', len(by_visit), 'planned videos', len(plan), flush=True)
    lock = threading.Lock()
    tot = {'bytes': len(meta_txt), 'ok': 0, 'skip': 0}

    def work(item):
        b, visit, r = item
        vid, sky, fold = r['video_id'], r['sky_direction'], r['fold']
        if tot['bytes'] > cap:
            return None
        try:
            zf = RangeFile(f'{BASE}/upsampling/{fold}/{vid}.zip')
            z = zipfile.ZipFile(zf)
            names = sorted(n for n in z.namelist() if n.startswith(f'{vid}/wide/') and n.endswith('.png'))
            ts = [n.split('/')[-1][:-4] for n in names]
            if len(ts) < 6:
                return None
            cand = [ts[int(i)] for i in np.linspace(0.08 * (len(ts) - 1), 0.92 * (len(ts) - 1), 8)]
            cov = {}
            deps = {}
            for t in cand:
                dd = cv2.imdecode(np.frombuffer(z.read(f'{vid}/highres_depth/{t}.png'), np.uint8), cv2.IMREAD_UNCHANGED)
                deps[t] = dd
                cov[t] = float(((dd > 100) & (dd < 10000)).mean())
            order = sorted(cand, key=lambda t: -cov[t])
            chosen = []
            for t in order:
                if cov[t] < 0.25:
                    continue
                if all(abs(cand.index(t) - cand.index(c)) >= 2 for c in chosen):
                    chosen.append(t)
                if len(chosen) == nfr:
                    break
            if not chosen:
                with lock:
                    tot['skip'] += 1
                    tot['bytes'] += zf.bytes_fetched
                return None
            ki = RangeFile(f'{BASE}/raw/{fold}/{vid}/wide_intrinsics.zip')
            kz = zipfile.ZipFile(ki)
            kn = {n.split('/')[-1][:-7]: n for n in kz.namelist() if n.endswith('.pincam')}
            recs = []
            for t in chosen:
                rgb = cv2.imdecode(np.frombuffer(z.read(f'{vid}/wide/{t}.png'), np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
                dmm = deps[t]
                # intrinsics file name has the same timestamp stem; fall back to nearest timestamp within 20 ms
                key = f'{vid}_{t.split("_")[1]}'
                if key not in kn:
                    tt = float(t.split('_')[1])
                    near = min(kn, key=lambda s: abs(float(s.split('_')[1]) - tt))
                    if abs(float(near.split('_')[1]) - tt) > 0.02:
                        continue
                    key = near
                wdt, hgt, fx, fy, cx, cy = [float(x) for x in kz.read(kn[key]).decode().split()]
                assert (int(wdt), int(hgt)) == (rgb.shape[1], rgb.shape[0]), (wdt, hgt, rgb.shape)
                depth = dmm.astype(np.float32) / 1000.0
                rgb_u, depth_u, K_u = rotate_upright(np.ascontiguousarray(rgb), depth, (fx, fy, cx, cy), sky)
                sid = f'ark_{vid}_{t.split("_")[1]}'
                D.save_sample(out_dir, sid, rgb_u, np.where((depth_u > 0.05) & (depth_u < 12.0), depth_u, 0.0))
                valid = (depth_u > 0.1) & (depth_u < 12.0)
                recs.append({'id': sid, 'dataset': 'arkitscenes', 'camera_id': 'arkitscenes/ipad_wide', 'sensor': 'ipad_pro_wide', 'group': visit, 'bucket': b,
                             'K': list(K_u), 'hw': list(depth_u.shape), 'n_gt_px': int(valid.sum()), 'depth_median': float(np.median(depth_u[valid])) if valid.any() else None,
                             'source_video': vid, 'source_frame': t, 'sky_direction': sky, 'fold_apple': fold, 'heldout_camera': False, 'gt_coverage': cov[t]})
            with lock:
                tot['bytes'] += zf.bytes_fetched + ki.bytes_fetched
                tot['ok'] += 1
                with open(man_path, 'a') as fh:
                    for rc in recs:
                        fh.write(json.dumps(rc) + '\n')
                if tot['ok'] % 20 == 0:
                    print(f"{tot['ok']} videos, {tot['bytes'] / 1e6:.0f} MB, skipped {tot['skip']}", flush=True)
            return len(recs)
        except Exception as e:
            print('ERROR', vid, repr(e)[:200], flush=True)
            return None

    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(work, plan))
    n_views = sum(x for x in res if x)
    C.ledger_add({'kind': 'download', 'what': f'ARKitScenes selective ranged reads ({tot["ok"]} videos, {n_views} views)', 'source': BASE, 'actual_bytes': tot['bytes'],
                  'dest': str(out_dir), 'purpose': 'V6S2 new training/dev population (iPad LiDAR/FARO)', 'license': 'Apple ARKitScenes licence (non-commercial research)',
                  'cleanup': 'retain (compact samples) until closeout'})
    C.event('v6s2_arkit_fetch', videos=tot['ok'], views=n_views, bytes=tot['bytes'], skipped=tot['skip'])
    print('DONE', tot, n_views)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
