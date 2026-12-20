"""Gate B / acquisition 1: Argoverse 2 Sensor (CC BY-NC-SA 4.0, anonymous S3 over HTTPS), selective per-file download.

Per selected log: 3 lidar sweeps (20/50/80 % of the log), for each the nearest image of 8 cameras (7 ring + stereo_front_left; the two
rear ring cameras are fetched for dev/confirm logs only: HELD-OUT CAMERAS). Depth = lidar projected into the (motion-compensated)
camera, z-buffered, planar z, occlusion-filtered. Images and depth are stored at 0.5 x native resolution.

Usage: b01_fetch_av2.py n_train=50 n_dev=16 n_confirm=8 [distort=0]
"""
import concurrent.futures as cf
import io
import json
import math
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

BASE = 'https://s3.amazonaws.com/argoverse/'
CAMS = ['ring_front_center', 'ring_front_left', 'ring_front_right', 'ring_side_left', 'ring_side_right', 'ring_rear_left', 'ring_rear_right',
        'stereo_front_left']
HELD_OUT = {'ring_rear_left', 'ring_rear_right'}
SCALE = 0.5
MAX_DEPTH, MIN_DEPTH = 100.0, 0.5


def http(url, retries=4):
    for k in range(retries):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(1 + k)


def ls(prefix, delimiter=None):
    keys, prefixes, token = [], [], None
    while True:
        u = f'https://s3.amazonaws.com/argoverse?list-type=2&prefix={prefix}&max-keys=1000'
        if delimiter:
            u += f'&delimiter={delimiter}'
        if token:
            u += '&continuation-token=' + urllib.parse.quote(token)
        t = http(u).decode()
        keys += re.findall(r'<Key>([^<]+)</Key>', t)
        prefixes += re.findall(r'<CommonPrefixes><Prefix>([^<]+)</Prefix>', t)
        tr = re.findall(r'<NextContinuationToken>([^<]+)', t)
        token = tr[0] if tr else None
        if not token:
            return keys, prefixes


def quat_to_R(q):
    import numpy as np
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_at(poses, ts):
    """(R, t) of city_SE3_ego at ts: exact row if present else linear interpolation of t and normalised-lerp of the quaternion."""
    import numpy as np
    T = poses['timestamp_ns'].values
    i = int(np.searchsorted(T, ts))
    if i < len(T) and T[i] == ts:
        r = poses.iloc[i]
        return quat_to_R([r.qw, r.qx, r.qy, r.qz]), np.array([r.tx_m, r.ty_m, r.tz_m])
    i = min(max(i, 1), len(T) - 1)
    a, b = poses.iloc[i - 1], poses.iloc[i]
    f = (ts - T[i - 1]) / max(T[i] - T[i - 1], 1)
    qa, qb = np.array([a.qw, a.qx, a.qy, a.qz]), np.array([b.qw, b.qx, b.qy, b.qz])
    if qa @ qb < 0:
        qb = -qb
    q = (1 - f) * qa + f * qb
    q /= np.linalg.norm(q)
    t = (1 - f) * np.array([a.tx_m, a.ty_m, a.tz_m]) + f * np.array([b.tx_m, b.ty_m, b.tz_m])
    return quat_to_R(q), t


def project(points_ego_lidar, lidar_ts, cam_ts, poses, sensor_pose, K, dist, hw, distort):
    """Lidar points (ego frame at lidar_ts) -> pixels and planar depth in the camera at cam_ts."""
    import numpy as np
    Rl, tl = pose_at(poses, lidar_ts)
    Rc, tc = pose_at(poses, cam_ts)
    city = points_ego_lidar @ Rl.T + tl
    ego_c = (city - tc) @ Rc                                    # R^T (p - t)
    Rs, ts = sensor_pose
    cam = (ego_c - ts) @ Rs                                     # sensor -> ego inverse
    z = cam[:, 2]
    ok = z > 0.1
    x, y = cam[ok, 0] / z[ok], cam[ok, 1] / z[ok]
    if distort:
        r2 = x * x + y * y
        s = 1 + dist[0] * r2 + dist[1] * r2 ** 2 + dist[2] * r2 ** 3
        x, y = x * s, y * s
    fx, fy, cx, cy = K
    u, v = fx * x + cx, fy * y + cy
    return u, v, z[ok]


def sparse_depth(u, v, z, shape, filt=True):
    import numpy as np
    from scipy.ndimage import minimum_filter
    h, w = shape
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h) & (z >= MIN_DEPTH) & (z <= MAX_DEPTH)
    ui, vi, z = ui[ok], vi[ok], z[ok]
    D = np.full((h, w), np.inf, np.float32)
    order = np.argsort(-z)                                      # far first, near last wins
    D[vi[order], ui[order]] = z[order]
    if filt:                                                    # drop points far behind the local nearest surface (lidar/camera parallax)
        near = minimum_filter(np.where(np.isfinite(D), D, 1e9), size=7)
        D = np.where(np.isfinite(D) & (D <= 1.25 * near + 0.5), D, np.inf)
    D[~np.isfinite(D)] = 0
    return D


def process_log(split, log, rng_state, distort, out_dir, bucket_name):
    import numpy as np
    import pandas as pd
    import pyarrow.feather as pf
    import cv2
    from depthModelMax.v6 import data as D
    pre = f'datasets/av2/sensor/{split}/{log}/'
    nbytes = 0

    def get(rel):
        nonlocal nbytes
        b = http(BASE + pre + rel)
        nbytes += len(b)
        return b

    intr = pf.read_table(io.BytesIO(get('calibration/intrinsics.feather'))).to_pandas().set_index('sensor_name')
    ext = pf.read_table(io.BytesIO(get('calibration/egovehicle_SE3_sensor.feather'))).to_pandas().set_index('sensor_name')
    poses = pf.read_table(io.BytesIO(get('city_SE3_egovehicle.feather'))).to_pandas().sort_values('timestamp_ns').reset_index(drop=True)
    lid_keys, _ = ls(pre + 'sensors/lidar/')
    lid_ts = sorted(int(Path(k).stem) for k in lid_keys if k.endswith('.feather'))
    pick = [lid_ts[int(q * (len(lid_ts) - 1))] for q in (0.2, 0.5, 0.8)]
    cams = [c for c in CAMS if c in intr.index and c in ext.index and not (c in HELD_OUT and bucket_name == 'train')]   # some early logs lack the stereo pair
    cam_ts = {}
    for c in cams:
        ks, _ = ls(pre + f'sensors/cameras/{c}/')
        cam_ts[c] = np.array(sorted(int(Path(k).stem) for k in ks if k.endswith('.jpg')))
    recs = []
    for lts in pick:
        lidar = pf.read_table(io.BytesIO(get(f'sensors/lidar/{lts}.feather'))).to_pandas()
        P = lidar[['x', 'y', 'z']].values.astype(np.float64)
        for c in cams:
            arr = cam_ts[c]
            j = int(np.argmin(np.abs(arr - lts)))
            if abs(int(arr[j]) - lts) > 30_000_000:
                continue
            jpg = get(f'sensors/cameras/{c}/{int(arr[j])}.jpg')
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
            H, W = img.shape[:2]
            row = intr.loc[c]
            assert (H, W) == (int(row.height_px), int(row.width_px)), (c, H, W)
            q = ext.loc[c]
            sp = (quat_to_R([q.qw, q.qx, q.qy, q.qz]), np.array([q.tx_m, q.ty_m, q.tz_m]))
            K = (float(row.fx_px), float(row.fy_px), float(row.cx_px), float(row.cy_px))
            u, v, z = project(P, lts, int(arr[j]), poses, sp, K, (row.k1, row.k2, row.k3), (H, W), distort)
            h2, w2 = int(round(H * SCALE)), int(round(W * SCALE))
            K2 = D.scale_K(K, w2 / W, h2 / H)
            u2, v2 = (u + .5) * (w2 / W) - .5, (v + .5) * (h2 / H) - .5
            depth = sparse_depth(u2, v2, z, (h2, w2))
            img2 = cv2.resize(np.ascontiguousarray(img), (w2, h2), interpolation=cv2.INTER_AREA)
            sid = f'{log[:8]}_{lts}_{c}'
            D.save_sample(out_dir, sid, img2, depth)
            recs.append({'id': sid, 'dataset': 'av2', 'camera_id': f'av2/{c}', 'group': log, 'bucket': bucket_name, 'split': split,
                         'K': K2, 'hw': [h2, w2], 'K_native': K, 'hw_native': [H, W], 'distortion_k123': [float(row.k1), float(row.k2), float(row.k3)],
                         'n_gt_px': int((depth > 0).sum()), 'depth_median': float(np.median(depth[depth > 0])) if (depth > 0).any() else None,
                         'lidar_ts': int(lts), 'cam_ts': int(arr[j]), 'heldout_camera': c in HELD_OUT, 'distort_hypothesis': bool(distort),
                         'url': BASE + pre + f'sensors/cameras/{c}/{int(arr[j])}.jpg'})
    return recs, nbytes


def main(argc, *argv):
    from depthModelMax.v6 import campaign as C, data as D
    opts = dict(a.split('=', 1) for a in argv[1:argc])
    want = {'train': int(opts.get('n_train', 50)), 'dev': int(opts.get('n_dev', 16)), 'confirm': int(opts.get('n_confirm', 8))}
    distort = int(opts.get('distort', 0))
    out_dir = C.SCRATCH / 'data' / 'av2'
    man_path = C.CAMPAIGN / 'manifests' / 'av2_samples.jsonl'
    logs = []
    for split in ('train', 'val'):
        _, pre = ls(f'datasets/av2/sensor/{split}/', '/')
        logs += [(split, p.rstrip('/').split('/')[-1]) for p in pre]
    print('logs listed', len(logs))
    by = {'train': [], 'dev': [], 'confirm': [], 'final': []}
    for split, log in logs:
        by[D.bucket('av2', log)].append((split, log))
    C.save_json(C.CAMPAIGN / 'manifests' / 'av2_log_buckets.json', {k: len(v) for k, v in by.items()})
    chosen = []
    for b, n in want.items():
        chosen += [(b, s, l) for s, l in D.stable_pick(by[b], lambda x: x[1], n, 'v6-av2-pick')]
    print('chosen', len(chosen), {b: sum(1 for c in chosen if c[0] == b) for b in want})
    done = set()
    if man_path.exists():
        done = {json.loads(l)['group'] for l in man_path.read_text().splitlines()}
    total_bytes, t0 = 0, time.time()
    with cf.ThreadPoolExecutor(6) as ex:
        futs = {ex.submit(process_log, s, l, None, distort, out_dir, b): (b, s, l) for b, s, l in chosen if l not in done}
        for f in cf.as_completed(futs):
            b, s, l = futs[f]
            try:
                recs, nb = f.result()
            except Exception as e:
                print('FAIL', l, repr(e), flush=True)
                C.event('av2_fail', log=l, err=repr(e))
                continue
            total_bytes += nb
            with open(man_path, 'a') as fh:
                for r in recs:
                    fh.write(json.dumps(r) + '\n')
            print(f'{b} {l[:8]} {len(recs)} samples {nb / 1e6:.1f} MB  total {total_bytes / 1e9:.2f} GB  {time.time() - t0:.0f}s', flush=True)
            if C.downloaded_total() + total_bytes > C.LIMIT_BYTES - 1e9:
                print('BUDGET GUARD: stopping'); break
    C.ledger_add({'kind': 'download', 'what': 'Argoverse 2 sensor: selected files (calibration, poses, lidar sweeps, camera JPEGs)',
                  'source': BASE + 'datasets/av2/sensor/', 'actual_bytes': total_bytes, 'dest': str(out_dir),
                  'purpose': 'V6 training/dev/confirm data (outdoor, 8 cameras, lidar depth)', 'license': 'CC BY-NC-SA 4.0 (non-commercial research)',
                  'cleanup': 'processed samples retained in scratch until campaign close; raw downloads were in memory only'})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
