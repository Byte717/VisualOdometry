"""Training family Hypersim (Apple, CC BY-SA 3.0): 5 frames per scene, read by byte range out of the per-scene zips, no login.
usage: python prep_hs.py fetch <raw dir> <out dir> [max scenes]   resumable; one .idx per scene, failures and rejected frames in fails.jsonl, bytes in bytes.jsonl
       python prep_hs.py same <raw dir> <out dir>                 do two scenes of one volume show one place? overlap of their object lists
       python prep_hs.py rays <raw dir> <out dir> [per scene]     is raw depth ray distance or z, and is each scene's K right? against the renderer's own world positions; rewrites the index
       python prep_hs.py look <out dir> <picture> [n] [ids file]  photo | depth over photo
       python prep_hs.py report <out dir> [predictions.jsonl]     counts, depth ranges, view angles, model check
Camera: the scene's own M_cam_from_uv from metadata_camera_parameters.csv, split by RQ into K and a rotation. A tilt-shifted film plane is a plain pinhole whose
principal point is off centre, so one number decides: scenes with the principal point more than 1% of the width (10.24 px) from the centre are skipped.
Raw depth_meters is distance to the camera centre d; z = d / |K^-1 (x, y, 1)| at pixel centres. K here puts the first pixel's centre at (.5, .5)."""
import collections
import csv
import io
import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import cv2
import h5py
import numpy as np
import requests
from remotezip import RemoteZip
from requests.adapters import HTTPAdapter, Retry

GIT = 'https://raw.githubusercontent.com/apple/ml-hypersim/main/'
META = dict(cam='contrib/mikeroberts3000/metadata_camera_parameters.csv', split='evermotion_dataset/analysis/metadata_images_split_scene_v1.csv', urls='code/python/tools/dataset_download_images.py')
W, H, N, OFF = 1024, 768, 5, .01*1024
cv2.setNumThreads(1)


def meta(raw):
    os.makedirs(raw, exist_ok=True); p = {}
    for k, u in META.items():
        p[k] = f'{raw}/{os.path.basename(u)}'
        if not os.path.exists(p[k]):
            open(p[k], 'wb').write(urllib.request.urlopen(GIT+u, timeout=90).read())
    url = {re.search(r'(ai_\d+_\d+)\.zip', u).group(1): u for u in re.findall(r'"(https://[^"]+\.zip)"', open(p['urls']).read())}
    cam = {r['scene_name']: np.array([[float(r[f'M_cam_from_uv_{i}{j}']) for j in range(3)] for i in range(3)]) for r in csv.DictReader(open(p['cam'])) if r['scene_name'] in url}
    pub = collections.defaultdict(list); [pub[r['scene_name'], r['camera_name']].append(int(r['frame_id'])) for r in csv.DictReader(open(p['split'])) if r['included_in_public_release'] == 'True']
    return url, cam, pub


def intrinsics(M):
    """ray (x right, y down, z forward) = A (px, py, 1); inverse(A) = K R with K upper triangular."""
    A = np.diag([1., -1, -1])@M@np.array([[2/W, 0, -1], [0, -2/H, 1], [0, 0, 1]]); P = np.linalg.inv(A); J = np.eye(3)[::-1]
    q, r = np.linalg.qr((J@P).T); K, R = J@r.T@J, J@q.T; S = np.diag(np.sign(np.diag(K))); K, R = K@S, S@R
    return K/K[2, 2], R*np.sign(np.linalg.det(R))


def zip_open(u, n):
    s = requests.Session(); s.mount('https://', HTTPAdapter(max_retries=Retry(total=5, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504]))); s.hooks['response'].append(lambda r, *a, **k: n.__setitem__(0, n[0]+int(r.headers.get('Content-Length', 0)))); return RemoteZip(u, session=s, timeout=90)


def h5(b):
    return h5py.File(io.BytesIO(b), 'r')['dataset'][:]


def ray_len(K):
    x, y = np.meshgrid(np.arange(W)+.5, np.arange(H)+.5); q = np.linalg.inv(K)@np.stack([x, y, np.ones_like(x)]).reshape(3, -1); return np.linalg.norm(q/q[2], axis=0).reshape(H, W)


def tilt(z, s, c, i, memo={}):
    """Roll of the camera (degrees, 0 = upright) and pitch of its axis (positive = up). World up is +z; the camera looks along -z with y up."""
    if (s, c) not in memo:
        t = f'{s}/_detail/{c}/camera_keyframe_'; memo[s, c] = h5(z.read(t+'frame_indices.hdf5')).ravel(), h5(z.read(t+'orientations.hdf5'))
    f, O = memo[s, c]; R = O[int(np.where(f == i)[0][0])]; return float(np.degrees(np.arctan2(R[2, 0], R[2, 1]))), float(np.degrees(np.arcsin(np.clip(-R[2, 2], -1, 1))))


def picks(pub, s):
    """5 frames over the camera paths: paths in turn (5 spread ones if there are more), evenly spaced in time inside each."""
    C = sorted(c for t, c in pub if t == s); C = [C[i] for i in sorted(set(np.linspace(0, len(C)-1, min(N, len(C))).round().astype(int)))]; k = [sum(i % len(C) == j for i in range(N)) for j in range(len(C))]
    return [(c, sorted(pub[s, c]), (j+.5)/m) for c, m in zip(C, k) for j in range(m)]


def reject(rgb, z):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); v = z > 0
    return 'little depth' if v.mean() < .5 else 'dark' if np.percentile(g, 90) < 25 else 'blown out' if (g > 250).mean() > .5 else 'blank' if cv2.Laplacian(g, cv2.CV_32F).std() < 1.5 else 'too close' if np.median(z[v]) < .3 else None


def job(a):
    s, u, M, F, out = a; n = [0]; rows, bad, used, T = [], [], set(), []; K = intrinsics(M)[0]; L = ray_len(K); err = None
    if os.path.exists(f'{out}/{s}.idx'):
        return s, -1, [], 0, []
    try:
        with zip_open(u, n) as z:
            for c, fr, q in F:
                j0 = min(int(q*len(fr)), len(fr)-1)
                for step in (0, 4, -4, 8, -8, 12, -12):          # a rejected frame is replaced by a neighbour on the same path
                    j = j0+step
                    if not 0 <= j < len(fr) or (c, fr[j]) in used:
                        continue
                    i = fr[j]; used.add((c, i)); name = f'{s}__{c}__{i:04d}'; p = f'{s}/images/scene_{c}_'
                    try:
                        rgb = cv2.imdecode(np.frombuffer(z.read(f'{p}final_preview/frame.{i:04d}.tonemap.jpg'), np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy(); d = h5(z.read(f'{p}geometry_hdf5/frame.{i:04d}.depth_meters.hdf5')).astype(np.float64); ro, pi = tilt(z, s, c, i)
                    except Exception as e:
                        bad.append(dict(id=name, why='read: '+repr(e)[:150])); continue
                    if rgb.shape != (H, W, 3) or d.shape != (H, W):
                        bad.append(dict(id=name, why=f'shape {rgb.shape} {d.shape}')); continue
                    g = np.where(np.isfinite(d) & (d > 0), d/L, 0).astype(np.float32); why = reject(rgb, g) or ('not upright' if abs(ro) > 45 else None)
                    if why:
                        bad.append(dict(id=name, why=why)); continue
                    np.savez(f'{out}/{name}.npz', rgb=rgb, depth=g, K=K.astype(np.float32)); rows.append(dict(id=f'{s}/{c}/{i:04d}', family='Hypersim', scene=s, npz=name+'.npz')); T.append([f'{s}/{c}/{i:04d}', round(ro, 1), round(pi, 1)]); break
    except Exception as e:
        err = repr(e)[:200]; bad.append(dict(id=s, why='scene: '+err))
    if err is None:
        open(f'{out}/{s}.tmp', 'w').writelines(json.dumps(r)+'\n' for r in rows); os.replace(f'{out}/{s}.tmp', f'{out}/{s}.idx')
    return s, len(rows) if err is None else -2, bad, n[0], T


def fetch(raw, out, mx=10**9):
    os.makedirs(out, exist_ok=True); url, cam, pub = meta(raw); off = {s: float(np.hypot(*(intrinsics(M)[0][:2, 2]-[W/2, H/2]))) for s, M in cam.items()}; keep = sorted(s for s in url if off[s] <= OFF)
    print(len(url), 'scenes', len(keep), 'with a centred projection', len(url)-len(keep), 'skipped as off-centre or tilt-shifted', flush=True)
    keep = [keep[i] for i in sorted(set(np.linspace(0, len(keep)-1, min(mx, len(keep))).round().astype(int)))]; cnt = collections.Counter(); tot = 0
    with ProcessPoolExecutor(6) as e, open(f'{out}/fails.jsonl', 'a') as f, open(f'{out}/bytes.jsonl', 'a') as b:
        for k, (s, n, bad, by, T) in enumerate(e.map(job, [(s, url[s], cam[s], picks(pub, s), out) for s in keep])):
            cnt['done before' if n == -1 else 'failed' if n == -2 else f'{n} frames'] += 1; tot += by; f.writelines(json.dumps(x)+'\n' for x in bad); f.flush()
            if n != -1:
                b.write(json.dumps(dict(scene=s, bytes=by, frames=n, roll_pitch=T))+'\n'); b.flush()
            if k % 20 == 19:
                print(k+1, dict(cnt), round(tot/1e9, 3), 'GB', flush=True)
    index(out); print('DONE', dict(cnt), 'downloaded now', round(tot/1e9, 3), 'GB', flush=True); return 1 if cnt['failed'] else 0


def nodes(a):
    s, u, raw = a; p = f'{raw}/nodes/{s}.csv'; n = [0]
    if not os.path.exists(p):
        try:
            with zip_open(u, n) as z:
                b = z.read(f'{s}/_detail/metadata_nodes.csv'); q = z.read(f'{s}/_detail/metadata_scene.csv'); open(f'{raw}/nodes/{s}.scene.csv', 'wb').write(q); open(p, 'wb').write(b)
        except Exception as e:
            return s, None, repr(e)[:150], n[0]
    r = list(csv.DictReader(open(p, errors='replace'))); return s, sorted({x['node_name'].split('@')[0] for x in r}), '', n[0]          # after @ comes a running number, new in every export


def same(raw, out):
    os.makedirs(f'{raw}/nodes', exist_ok=True); url, cam, _ = meta(raw); S, bad, by = {}, [], 0
    with ProcessPoolExecutor(6) as e:
        for s, v, c, n in e.map(nodes, [(s, u, raw) for s, u in sorted(url.items())]):
            by += n; S[s] = set(v or []); bad += [] if v else [(s, c)]
    print(len(S), 'scenes', len(bad), 'without a node list', bad[:5], 'MB', round(by/1e6), flush=True); df = collections.Counter(x for v in S.values() for x in v); k = sorted(S); R = []
    for i, a in enumerate(k):                      # names that occur in more than 5 scenes (Box01, Line01) say nothing about the place
        A = {x for x in S[a] if df[x] <= 5}
        for b in k[i+1:]:
            B = {x for x in S[b] if df[x] <= 5}; m = min(len(A), len(B))
            if m >= 10:
                R.append((len(A & B)/m, a[:6] == b[:6], len(A & B), m, a, b))
    for w in (True, False):
        v = np.array([r[0] for r in R if r[1] == w]); print('same volume' if w else 'other volume', len(v), 'pairs, shared share of rare names: median %.3f p95 %.3f p99 %.3f max %.3f' % (*np.percentile(v, [50, 95, 99]), v.max()))
    for r in sorted(R, reverse=True)[:40]:
        print('%.2f same_volume=%s %d of %d %s %s' % r)
    json.dump([r for r in sorted(R, reverse=True) if r[0] > .1], open(f'{raw}/same.json', 'w')); return 0


def ray1(a):
    """One frame against the renderer: P = its world position per pixel, moved into the film-plane camera (x right, y down, z forward), in metres."""
    r, u, M, out = a; s, c, i = r['id'].split('/'); i = int(i); K, Q = intrinsics(M); by = [0]
    try:
        with zip_open(u, by) as z:
            g = f'{s}/images/scene_{c}_geometry_hdf5/frame.{i:04d}.'; d = h5(z.read(g+'depth_meters.hdf5')).astype(float); X = h5(z.read(g+'position.hdf5')).astype(float); t = f'{s}/_detail/{c}/camera_keyframe_'
            f = h5(z.read(t+'frame_indices.hdf5')).ravel(); k = int(np.where(f == i)[0][0]); C = h5(z.read(t+'positions.hdf5'))[k]; O = h5(z.read(t+'orientations.hdf5'))[k]; q = list(csv.reader(io.StringIO(z.read(f'{s}/_detail/metadata_scene.csv').decode()))); m = float({x[0]: x[1] for x in q if len(x) > 1}['meters_per_asset_unit'])
        P = (X-C)@O*m@np.diag([1., -1, -1])@Q.T; z0 = np.load(f"{out}/{r['npz']}")['depth']; v = np.isfinite(d) & (d > 0) & np.isfinite(P).all(-1) & (P[..., 2] > 0); x, y = np.meshgrid(np.arange(W)+.5, np.arange(H)+.5); x, y, P = x[v], y[v], P[v]
        px = P@K.T; px = px[:, :2]/px[:, 2:]; e = np.hypot(px[:, 0]-x, px[:, 1]-y); med = lambda q: float(np.median(np.abs(np.log(q)))); A = np.array([np.polyfit(P[:, j]/P[:, 2], w, 1) for j, w in ((0, x), (1, y))])
        return dict(id=r['id'], m=m, ray=med(d[v]/np.linalg.norm(P, axis=-1)), z=med(d[v]/P[:, 2]), saved=med(z0[v]/P[:, 2]), px=float(np.median(e)), px95=float(np.percentile(e, 95)), K=[K[0, 0], K[1, 1], K[0, 2], K[1, 2]], fit=[A[0, 0], A[1, 0], A[0, 1], A[1, 1]], bytes=by[0])
    except Exception as e:
        return dict(id=r['id'], fail=repr(e)[:200], bytes=by[0])


def rays(raw, out, per=1):
    """`per` frames of every scene. Scenes whose own camera misses its pixels by more than 2 px (median) are listed in badcam.json; `index` then leaves them out."""
    url, cam, _ = meta(raw); by = collections.defaultdict(list); [by[r['scene']].append(r) for r in map(json.loads, (x for p in sorted(os.listdir(out)) if p.endswith('.idx') for x in open(f'{out}/{p}')))]; done = {x['id']: x for x in map(json.loads, open(f'{out}/rays.jsonl')) if 'fail' not in x} if os.path.exists(f'{out}/rays.jsonl') else {}
    J = [(r, url[s], cam[s], out) for s in sorted(by) for r in [by[s][j] for j in sorted(set(np.linspace(0, len(by[s])-1, per+2)[1:-1].round().astype(int)))] if r['id'] not in done]
    with ProcessPoolExecutor(6) as e, open(f'{out}/rays.jsonl', 'a') as f:
        for x in e.map(ray1, J):
            f.write(json.dumps(x)+'\n'); f.flush(); done[x['id']] = x
    T = [x for x in done.values() if 'fail' not in x]; print('frames', len(T), 'of', len({x['id'].split('/')[0] for x in T}), 'scenes, failed', [x for x in done.values() if 'fail' in x], 'GB', round(sum(x['bytes'] for x in done.values())/1e9, 3))
    for k in ('ray', 'z', 'saved', 'px', 'px95'):
        print(k, 'median %.5f p5 %.5f p95 %.5f max %.5f' % (*np.percentile([x[k] for x in T], [50, 5, 95]), max(x[k] for x in T)))
    for x in sorted(T, key=lambda x: -x['px'])[:15]:
        print(x['id'], 'm/unit %.4f px %.2f p95 %.1f saved %.4f' % (x['m'], x['px'], x['px95'], x['saved']), 'K', np.round(x['K'], 1).tolist(), 'fitted', np.round(x['fit'], 1).tolist())
    json.dump(sorted({x['id'].split('/')[0] for x in T if x['px'] > 2}), open(f'{out}/badcam.json', 'w')); return index(out)


def index(out):
    bad = set(json.load(open(f'{out}/badcam.json'))) if os.path.exists(f'{out}/badcam.json') else set(); L = [x for p in sorted(os.listdir(out)) if p.endswith('.idx') and p[:-4] not in bad for x in open(f'{out}/{p}')]
    open(f'{out}/index.tmp', 'w').writelines(L); os.replace(f'{out}/index.tmp', f'{out}/index.jsonl'); print('index', len(L), 'frames, scenes left out for a wrong camera:', sorted(bad), flush=True); return 0


def look(out, pic, n=12, ids=None):
    R = [json.loads(x) for x in open(f'{out}/index.jsonl')]; T = []
    R = [r for q in open(ids).read().split() for r in R if r['id'] == q] if ids else [R[i] for i in np.linspace(0, len(R)-1, n).round().astype(int)]
    for r in R:
        z = np.load(f"{out}/{r['npz']}"); im, d = z['rgb'][..., ::-1], z['depth']; v = d > 0; lo, hi = np.log(np.percentile(d[v], [2, 98])); q = cv2.applyColorMap((255*np.clip((np.log(np.maximum(d, 1e-3))-lo)/max(hi-lo, 1e-3), 0, 1)).astype(np.uint8), cv2.COLORMAP_TURBO)
        o = np.where(v[..., None], .55*q+.45*im, (255, 0, 255)).astype(np.uint8); t = np.hstack([cv2.resize(im, (400, 300), interpolation=cv2.INTER_AREA), cv2.resize(o, (400, 300), interpolation=cv2.INTER_AREA)]); cv2.putText(t, f"{r['id']}  {np.exp(lo):.1f}-{np.exp(hi):.1f} m  valid {v.mean():.2f}", (6, 292), 0, .5, (0, 0, 0), 3); cv2.putText(t, f"{r['id']}  {np.exp(lo):.1f}-{np.exp(hi):.1f} m  valid {v.mean():.2f}", (6, 292), 0, .5, (255, 255, 255), 1); T.append(t)
    T += [np.zeros_like(T[0])]*(-len(T) % 2); cv2.imwrite(pic, np.vstack([np.hstack(T[i:i+2]) for i in range(0, len(T), 2)]), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(pic, len(R)); return 0


def report(out, pred=None):
    R = [json.loads(x) for x in open(f'{out}/index.jsonl')]; V = []
    for r in R:
        z = np.load(f"{out}/{r['npz']}"); d = z['depth'].astype(float); v = d > 0; V.append((v.mean(), *np.percentile(d[v], [1, 50, 99]), d.max(), np.degrees(2*np.arctan(W/2/z['K'][0, 0])), z['K'][0, 2]-W/2, z['K'][1, 2]-H/2, np.isfinite(d).all()))
    V = np.array(V, float); S = collections.Counter(r['scene'] for r in R); print('frames', len(R), 'sites', len(S), 'volumes', len({s[:6] for s in S}), 'frames per site', dict(collections.Counter(S.values())), 'all finite', bool(V[:, 8].all()))
    for k, i in dict(valid=0, p1=1, median=2, p99=3, max=4, hfov=5, dcx=6, dcy=7).items():
        print(k, 'min %.3f p5 %.3f median %.3f p95 %.3f max %.3f' % (V[:, i].min(), *np.percentile(V[:, i], [5, 50, 95]), V[:, i].max()))
    print('distinct horizontal angles (.1 deg)', dict(collections.Counter(V[:, 5].round(1)))); F = [json.loads(x) for x in open(f'{out}/fails.jsonl')]; print('rejected or failed', len(F), dict(collections.Counter(x['why'][:20] for x in F)))
    B = [json.loads(x) for x in open(f'{out}/bytes.jsonl')]; T = {t[0]: t[1:] for b in B for t in b['roll_pitch']}; T = np.array([T[r['id']] for r in R if r['id'] in T]); print('camera roll known for', len(T), '| |roll| median %.1f p90 %.1f max %.1f | pitch p5 %.1f median %.1f p95 %.1f' % (*np.percentile(abs(T[:, 0]), [50, 90, 100]), *np.percentile(T[:, 1], [5, 50, 95]))); print('downloaded GB', round(sum(b['bytes'] for b in B)/1e9, 3), 'stored GB', round(sum(os.path.getsize(f'{out}/{p}') for p in os.listdir(out))/1e9, 3))
    if pred:
        I = {r['id'] for r in R}; Q = [json.loads(x) for x in open(pred)]; print('predictions', len(Q), 'of which in the index', sum(q['id'] in I for q in Q), 'failed', sum('fail' in q for q in Q)); Q = [q for q in Q if q['id'] in I]
        for g in sorted({q['reg'] for q in Q}):
            q = [x for x in Q if x['reg'] == g and 'fail' not in x]; e = np.array([x['e_med'] for x in q]); a = np.array([x['al'] for x in q]); f = np.array([x['fov']-x['fov_gt'] for x in q])
            print(g, len(q), 'frames', len({x['scene'] for x in q}), 'sites | e_med median %.3f sd %.3f p5 %.3f p95 %.3f median|e| %.3f | al median %.3f p90 %.3f max %.3f, share above .15: %.3f | rel median %.3f | view angle error median %.1f sd %.1f deg' % (np.median(e), e.std(), *np.percentile(e, [5, 95]), np.median(abs(e)), np.median(a), np.percentile(a, 90), a.max(), (a > .15).mean(), np.median([x['rel'] for x in q]), np.median(f), f.std()))
            print('  worst scale', [(x['id'], round(x['e_med'], 2)) for x in sorted(q, key=lambda x: -abs(x['e_med']))[:12]]); print('  worst al', [(x['id'], round(x['al'], 2)) for x in sorted(q, key=lambda x: -x['al'])[:12]])
    return 0


def main(argc, *argv):
    a = argv[2:]
    return dict(fetch=lambda: fetch(a[0], a[1], int(a[2]) if len(a) > 2 else 10**9), same=lambda: same(a[0], a[1]), rays=lambda: rays(a[0], a[1], int(a[2]) if len(a) > 2 else 1), look=lambda: look(a[0], a[1], int(a[2]) if len(a) > 2 else 12, a[3] if len(a) > 3 else None), report=lambda: report(a[0], a[1] if len(a) > 1 else None))[argv[1]]()


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
