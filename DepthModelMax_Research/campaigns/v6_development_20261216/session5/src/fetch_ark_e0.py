"""E0-1: extra ARKitScenes `wide` frames + camera poses for the 144 ARKit TRAIN-bucket visits (`v6split1`; dev/confirm are never touched).
Per visit/video: ranged reads of raw/<fold>/<vid>/wide.zip (central directory + 5 frames), wide_intrinsics.zip (per-frame pincam), lowres_wide.traj (poses).
Extras: for each of the 3 cohort frames the temporally nearest non-cohort frame + the two midpoints between consecutive cohort frames (5 frames, never a cohort frame).
Accounting: every byte (RangeFile.bytes_fetched + small GETs) is booked to the ledger with phase='E0'; hard cap 2.0e9 B (E0 authorisation) and the live 30 GB limit."""
import json
import sys
import threading
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import s5net
from s5net import C, S5
from depthModelMax.v6.remotezip import RangeFile
from depthModelMax.v6 import data as D

BASE = 'https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1'
OUT = S5 / 'data' / 'ark_e0'
LIC = 'Apple ARKitScenes licence (non-commercial research)'
N_EXTRA = 5
CAP = 1_950_000_000


def rotate_upright_K(K, hw, sky):
    fx, fy, cx, cy = K
    h, w = hw
    if sky == 'Up':
        return K
    if sky == 'Down':
        return (fx, fy, w - cx, h - cy)
    if sky == 'Left':
        return (fy, fx, h - cy, cx)
    if sky == 'Right':
        return (fy, fx, cy, w - cx)
    raise ValueError(sky)


def main(argc, *argv):
    import cv2
    sys.path.insert(0, str(C.CAMPAIGN / 'session2' / 'src'))
    from b04_fetch_arkit import rotate_upright
    recs = [json.loads(l) for l in (C.CAMPAIGN / 'manifests' / 'arkitscenes_samples.jsonl').read_text().splitlines()]
    visits = {}
    for r in recs:
        assert r['bucket'] in ('train', 'dev', 'confirm')
        if r['bucket'] == 'train':
            visits.setdefault(r['group'], []).append(r)
    assert all(D.bucket('arkitscenes', v) == 'train' for v in visits)
    OUT.mkdir(parents=True, exist_ok=True)
    man = S5 / 'e0' / 'ark_views.jsonl'
    done = {json.loads(l)['visit'] for l in man.read_text().splitlines()} if man.exists() else set()
    batch, lock = [], threading.Lock()
    used = [0]
    stats = {'ok': 0, 'skip': 0}

    def book(what, url, nbytes):
        with lock:
            s5net.PENDING[0] += nbytes
            batch.append({'what': what, 'source': url, 'actual_bytes': nbytes, 'purpose': 'E0 ARKitScenes extra frames + poses (train bucket only)', 'license': LIC, 'phase': 'E0'})
            used[0] += nbytes

    def work(item):
        visit, rs = item
        vid, fold, sky = rs[0]['source_video'], rs[0]['fold_apple'], rs[0]['sky_direction']
        if used[0] > CAP:
            return None
        try:
            s5net._check(25_000_000, 'E0')
            coh = sorted(r['source_frame'].split('_')[1] for r in rs)
            zf = RangeFile(f'{BASE}/raw/{fold}/{vid}/wide.zip')
            z = zipfile.ZipFile(zf)
            ts_all = sorted(n.split('/')[-1][:-4].split('_')[1] for n in z.namelist() if n.endswith('.png'))
            others = [t for t in ts_all if t not in coh]
            fl = np.array([float(t) for t in others])
            cf = np.array([float(t) for t in coh])
            chosen = []
            targets = list(cf) + [(cf[0] + cf[1]) / 2, (cf[1] + cf[2]) / 2] if len(cf) == 3 else list(cf)
            for tg in targets:
                order = np.argsort(np.abs(fl - tg))
                for k in order:
                    if others[k] not in chosen:
                        chosen.append(others[k]); break
            chosen = chosen[:N_EXTRA]
            ki = RangeFile(f'{BASE}/raw/{fold}/{vid}/wide_intrinsics.zip')
            kz = zipfile.ZipFile(ki)
            kn = {n.split('/')[-1][:-7]: n for n in kz.namelist() if n.endswith('.pincam')}
            traj_url = f'{BASE}/raw/{fold}/{vid}/lowres_wide.traj'
            traj_b = urllib.request.urlopen(traj_url, timeout=120).read()
            book(f'ARKit traj {vid}', traj_url, len(traj_b))
            rows = np.array([[float(x) for x in l.split()] for l in traj_b.decode().strip().split('\n')])
            from scipy.spatial.transform import Rotation as Rot, Slerp
            tt = rows[:, 0]
            slerp = Slerp(tt, Rot.from_rotvec(rows[:, 1:4]))

            def pose_at(ts):
                ts = float(ts)
                if ts < tt[0] or ts > tt[-1]:
                    return None
                R = slerp([ts]).as_matrix()[0]
                t = np.array([np.interp(ts, tt, rows[:, 4 + i]) for i in range(3)])
                T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
                return T

            def K_of(ts):
                key = f'{vid}_{ts}'
                if key not in kn:
                    near = min(kn, key=lambda s: abs(float(s.split('_')[1]) - float(ts)))
                    if abs(float(near.split('_')[1]) - float(ts)) > 0.02:
                        return None
                    key = near
                w_, h_, fx, fy, cx, cy = [float(x) for x in kz.read(kn[key]).decode().split()]
                return (fx, fy, cx, cy), (int(h_), int(w_))
            out = []
            for t in coh + chosen:
                is_c = t in coh
                T = pose_at(t)
                kk = K_of(t)
                if T is None or kk is None:
                    continue
                K0, hw0 = kk
                sid = f'ark_{vid}_{t}'
                if not is_c:
                    png = z.read(f'wide/{vid}_{t}.png')
                    rgb = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
                    assert rgb.shape[:2] == hw0, (rgb.shape, hw0)
                    rgb_u, _, K_u = rotate_upright(np.ascontiguousarray(rgb), np.zeros(hw0, np.float32), K0, sky)
                    cv2.imwrite(str(OUT / f'{sid}.jpg'), rgb_u[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                    hw = list(rgb_u.shape[:2])
                else:
                    K_u = tuple(next(r for r in rs if r['source_frame'].endswith('_' + t))['K'])
                    hw = list(next(r for r in rs if r['source_frame'].endswith('_' + t))['hw'])
                out.append({'id': sid, 'visit': visit, 'video': vid, 'ts': t, 'cohort': is_c, 'K': list(map(float, K_u)), 'hw': hw, 'sky': sky, 'T_raw': T.tolist(), 'fold': fold})
            book(f'ARKit {vid} wide.zip ranged reads', f'{BASE}/raw/{fold}/{vid}/wide.zip', zf.bytes_fetched)
            book(f'ARKit {vid} wide_intrinsics.zip', f'{BASE}/raw/{fold}/{vid}/wide_intrinsics.zip', ki.bytes_fetched)
            with lock:
                with open(man, 'a') as fh:
                    for o in out:
                        fh.write(json.dumps(o) + '\n')
                stats['ok'] += 1
                if stats['ok'] % 10 == 0:
                    print(stats['ok'], 'videos', used[0] / 1e6, 'MB', flush=True)
            return len(out)
        except Exception as e:
            print('ERROR', vid, repr(e)[:200], flush=True)
            stats['skip'] += 1
            return None

    import os
    items = [(v, rs) for v, rs in sorted(visits.items()) if v not in done][:int(os.environ.get('LIMIT', 10 ** 9))]
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(work, items))
    s5net.flush_batch(batch, 'E0 ARKitScenes extra frames + poses (train bucket)', 'E0', LIC, phase='E0')
    print('DONE', stats, 'E0 bytes', s5net.e0_bytes(), 'session bytes', s5net.session_bytes())
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
