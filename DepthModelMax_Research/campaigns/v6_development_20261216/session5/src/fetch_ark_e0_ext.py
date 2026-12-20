"""E0 extension (the one pre-registered 'add frames per visit' step; rule in E0_PREREGISTRATION.md). GT-free selection of up to 6 `vga_wide` frames per scene by predicted co-visibility
with the cohort frames (committee depth + true poses), then ranged download. All bytes booked with phase='E0'; stops at the remaining E0 allowance."""
import json
import sys
import threading
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).parent))
import s5net
import s5common as S
import e0_pairs as P
from s5net import C
from depthModelMax.v6.remotezip import RangeFile
from depthModelMax.v6.mv import geometry as G
from scipy.spatial.transform import Rotation as Rot, Slerp

BASE = 'https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1'
OUT = S.S5 / 'data' / 'ark_e0'
LIC = 'Apple ARKitScenes licence (non-commercial research)'
CAP = s5net.E0_EXTRA_CAP - 12_000_000            # keep a margin below the hard cap
PER_COHORT, MIN_OVERLAP, B_LO, B_HI, MIN_DT = 2, 0.35, 0.08, 1.0, 0.4


def main(argc, *argv):
    import cv2
    sys.path.insert(0, str(C.CAMPAIGN / 'session2' / 'src'))
    from b04_fetch_arkit import rotate_upright
    recs = S.ark_records()
    base = [r for r in recs.values() if not r.get('vga')]
    by = {}
    for r in base:
        by.setdefault(r['visit'], []).append(r)
    man = S.S5 / 'e0' / 'ark_views.jsonl'
    done = {r['visit'] for r in recs.values() if r.get('vga')}
    batch, lock = [], threading.Lock()
    used = [s5net.e0_bytes()]
    stats = {'ok': 0, 'skip': 0, 'no_candidates': 0}

    def book(what, url, nbytes):
        with lock:
            s5net.PENDING[0] += nbytes
            batch.append({'what': what, 'source': url, 'actual_bytes': nbytes, 'purpose': 'E0 extension: co-visible vga_wide frames (train bucket only)', 'license': LIC, 'phase': 'E0'})
            used[0] += nbytes

    def work(item):
        visit, rs = item
        coh = [r for r in rs if r['cohort']]
        vid, fold, sky = coh[0]['video'], coh[0]['fold'], coh[0]['sky']
        if used[0] > CAP:
            stats['skip'] += 1
            return None
        try:
            s5net._check(8_000_000, 'E0')
            traj_url = f'{BASE}/raw/{fold}/{vid}/lowres_wide.traj'
            tb = urllib.request.urlopen(traj_url, timeout=120).read(); book(f'ARKit traj {vid} (ext)', traj_url, len(tb))
            rows = np.array([[float(x) for x in l.split()] for l in tb.decode().strip().split('\n')])
            tt = rows[:, 0]
            slerp = Slerp(tt, Rot.from_rotvec(rows[:, 1:4]))
            def T_raw_at(ts):
                R = slerp([ts]).as_matrix()[0]; t = np.array([np.interp(ts, tt, rows[:, 4 + i]) for i in range(3)])
                T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
                return T
            zf = RangeFile(f'{BASE}/raw/{fold}/{vid}/vga_wide.zip'); z = zipfile.ZipFile(zf)
            names = {float(n.split('_')[-1][:-4]): n for n in z.namelist() if n.endswith('.png')}
            tsl = np.array(sorted(t for t in names if tt[0] + 0.1 < t < tt[-1] - 0.1))
            cand_ts = tsl[::8]                                                   # ~0.27 s spacing
            existing = [float(r['ts']) for r in rs]
            # camera model of the vga stream: wide K / 3 (same sensor, 640x480), upright
            Kc = np.median(np.array([r['K'] for r in coh]), axis=0) / 3.0
            hw = (int(round(coh[0]['hw'][0] / 3)), int(round(coh[0]['hw'][1] / 3)))
            Kc_t = (float(Kc[0]), float(Kc[1]), float(Kc[2]), float(Kc[3]))
            chosen = []
            for r in coh:
                d, zp = P.depth_of('committee', r['id'], 'U')
                if d is None:
                    continue
                Dv = torch.from_numpy(d)
                fh, fw = Dv.shape
                Kf = P.K_fed_of(zp)
                T_v = S.ark_pose(r)
                ys, xs = torch.meshgrid(torch.arange(4, fh, 8), torch.arange(4, fw, 8), indexing='ij')
                zz = Dv[ys, xs]; m = zz > 0
                u, v_, z_ = xs[m].double(), ys[m].double(), zz[m].double()
                Pv = torch.stack([(u - Kf[2]) / Kf[0] * z_, (v_ - Kf[3]) / Kf[1] * z_, z_], -1)
                zmed = float(z_.median())
                scored = []
                for t in cand_ts:
                    if min(abs(t - e) for e in existing + [c[0] for c in chosen]) < MIN_DT:
                        continue
                    rec = {'T_raw': T_raw_at(t).tolist(), 'sky': sky}
                    Tc = S.ark_pose(rec)
                    T = G.rel_pose(torch.from_numpy(T_v), torch.from_numpy(Tc))
                    X = G.transform(Pv, T)
                    uu, vv, zc = G.project(X, Kc_t)
                    inside = (zc > 0.05) & (uu >= 0) & (uu <= hw[1] - 1) & (vv >= 0) & (vv <= hw[0] - 1)
                    ov = float(inside.double().mean())
                    bz = float(T[:3, 3].norm()) / zmed
                    if ov >= MIN_OVERLAP and B_LO <= bz <= B_HI:
                        scored.append((ov, t, bz, r['id']))
                scored.sort(reverse=True)
                picked = []
                for ov, t, bz, rid in scored:
                    if all(abs(t - p[0]) >= MIN_DT for p in picked):
                        picked.append((t, ov, bz, rid))
                    if len(picked) == PER_COHORT:
                        break
                chosen += picked
            if not chosen:
                stats['no_candidates'] += 1
                return None
            out = []
            for t, ov, bz, rid in chosen:
                png = z.read(names[t])
                rgb = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
                rgb_u, _, _ = rotate_upright(np.ascontiguousarray(rgb), np.zeros(rgb.shape[:2], np.float32), (1.0, 1.0, 0.0, 0.0), sky)
                assert rgb_u.shape[:2] == hw, (rgb_u.shape, hw)
                sid = f'ark_{vid}_{t:.3f}v'
                cv2.imwrite(str(OUT / f'{sid}.jpg'), rgb_u[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                out.append({'id': sid, 'visit': visit, 'video': vid, 'ts': f'{t:.3f}', 'cohort': False, 'vga': True, 'K': list(Kc_t), 'hw': list(hw), 'sky': sky, 'T_raw': T_raw_at(t).tolist(), 'fold': fold,
                            'selected_for': rid, 'pred_overlap': ov, 'pred_baseline_over_depth': bz})
            book(f'ARKit {vid} vga_wide.zip ranged reads', f'{BASE}/raw/{fold}/{vid}/vga_wide.zip', zf.bytes_fetched)
            with lock:
                with open(man, 'a') as fh:
                    for o in out:
                        fh.write(json.dumps(o) + '\n')
                stats['ok'] += 1
                if stats['ok'] % 10 == 0:
                    print(stats['ok'], 'scenes', (used[0] - 1605174112) / 1e6, 'MB (ext)', flush=True)
            return len(out)
        except Exception as e:
            print('ERROR', visit, repr(e)[:200], flush=True)
            stats['skip'] += 1
            return None

    items = [(v, rs) for v, rs in sorted(by.items()) if v not in done]
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(work, items))
    s5net.flush_batch(batch, 'E0 extension: ARKitScenes co-visible vga_wide frames + traj', 'E0', LIC, phase='E0')
    print('DONE', stats, 'E0 bytes', s5net.e0_bytes())
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
