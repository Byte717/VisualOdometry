"""Gate 2 frames -> panel. usage: python prep_video.py ark|arkv|av2|eth3d <groups.json> <panel dir>   (resumable per scene)
Images longer side 1024, no recentring. Depth z in metres, 0 = none. index rows are written in capture order."""
import csv
import hashlib
import io
import json
import os
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

from remotezip import RemoteZip

ARK = 'https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1'
S3, ROOT = 'https://argoverse.s3.amazonaws.com/', 'datasets/av2/sensor/'
N, SIDE = 40, 1024
cv2.setNumThreads(1)          # default is one thread per core; the cluster allows 2,000 threads per user


def get(u):
    for k in range(4):
        try:
            return urllib.request.urlopen(u, timeout=90).read()
        except Exception:
            if k == 3:
                raise


def shrink(rgb, K):
    h, w = rgb.shape[:2]; k = SIDE/max(h, w); W, H = round(w*k), round(h*k); K = K.astype(np.float32).copy(); K[0] *= W/w; K[1] *= H/h
    return cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA), K, (H, W)


def ark(g):
    v, sky, fold = g['info']['video'], g['info']['sky'], g['info']['fold']; out = []
    with RemoteZip(f'{ARK}/upsampling/{fold}/{v}.zip') as z, RemoteZip(f'{ARK}/raw/{fold}/{v}/wide_intrinsics.zip') as kz:
        t = sorted(n.split('/')[-1][:-4] for n in z.namelist() if n.startswith(f'{v}/wide/') and n.endswith('.png'))
        kn = {float(n.split('_')[-1][:-7]): n for n in kz.namelist() if n.endswith('.pincam')}; kt = np.array(sorted(kn))
        for i in np.unique(np.linspace(0, len(t)-1, min(N, len(t))).round().astype(int)):
            s = t[i]; tt = float(s.split('_')[1]); q = kt[np.abs(kt-tt).argmin()]
            if abs(q-tt) > .02:
                continue
            rgb = cv2.imdecode(np.frombuffer(z.read(f'{v}/wide/{s}.png'), np.uint8), 1)[..., ::-1]; d = cv2.imdecode(np.frombuffer(z.read(f'{v}/highres_depth/{s}.png'), np.uint8), -1).astype(np.float32)/1000
            w, h, fx, fy, cx, cy = [float(x) for x in kz.read(kn[q]).decode().split()]; assert (int(w), int(h)) == rgb.shape[1::-1]
            r = {'Up': 0, 'Left': -1, 'Down': 2, 'Right': 1}[sky]; rgb, d = np.rot90(rgb, r), np.rot90(d, r)
            fx, fy, cx, cy = {'Up': (fx, fy, cx, cy), 'Down': (fx, fy, w-cx, h-cy), 'Left': (fy, fx, h-cy, cx), 'Right': (fy, fx, cy, w-cx)}[sky]
            rgb, K, hw = shrink(np.ascontiguousarray(rgb), np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])); d = cv2.resize(np.ascontiguousarray(d), hw[::-1], interpolation=cv2.INTER_NEAREST)
            out.append((s, rgb, np.where((d > .1) & (d < 12), d, 0), K))
    return out


def arkv(g):
    v, sky, fold = g['info']['video'], g['info']['sky'], g['info']['fold']; out = []; b = f'{ARK}/raw/{fold}/{v}/'; ts = lambda n: float(n.rsplit('_', 1)[-1].rsplit('.', 1)[0])
    with RemoteZip(b+'vga_wide.zip') as z, RemoteZip(b+'lowres_depth.zip') as dz, RemoteZip(b+'vga_wide_intrinsics.zip') as kz:
        im, dp, kn = [{ts(n): n for n in q.namelist() if n.endswith(e)} for q, e in ((z, '.png'), (dz, '.png'), (kz, '.pincam'))]; it, dt, kt = [np.array(sorted(q)) for q in (im, dp, kn)]
        c = (it[0]+it[-1])/2; w = np.linspace(max(it[0], c-10), min(it[-1], c+10), N)
        for t in np.unique([it[np.abs(it-x).argmin()] for x in w]):
            a, q = dt[np.abs(dt-t).argmin()], kt[np.abs(kt-t).argmin()]
            if abs(a-t) > .02 or abs(q-t) > .02:
                continue
            rgb = cv2.imdecode(np.frombuffer(z.read(im[t]), np.uint8), 1)[..., ::-1]; h, w0 = rgb.shape[:2]; d = cv2.imdecode(np.frombuffer(dz.read(dp[a]), np.uint8), -1).astype(np.float32)/1000; d = cv2.resize(d, (w0, h), interpolation=cv2.INTER_NEAREST)
            W, H, fx, fy, cx, cy = [float(x) for x in kz.read(kn[q]).decode().split()]; assert (int(W), int(H)) == (w0, h)
            r = {'Up': 0, 'Left': -1, 'Down': 2, 'Right': 1}[sky]; rgb, d = np.rot90(rgb, r).copy(), np.rot90(d, r).copy()
            fx, fy, cx, cy = {'Up': (fx, fy, cx, cy), 'Down': (fx, fy, W-cx, H-cy), 'Left': (fy, fx, H-cy, cx), 'Right': (fy, fx, cy, W-cx)}[sky]
            out.append(('%.3f' % t, rgb, np.where((d > .1) & (d < 5), d, 0), np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])))
    return out


def ls(prefix):
    ns = {'s': 'http://s3.amazonaws.com/doc/2006-03-01/'}; tok, r = '', []
    while True:
        t = ET.fromstring(get(f'{S3}?list-type=2&prefix={prefix}&max-keys=1000'+(f'&continuation-token={urllib.parse.quote(tok)}' if tok else '')))
        r += [c.find('s:Key', ns).text for c in t.findall('s:Contents', ns)]; tok = t.findtext('s:NextContinuationToken', namespaces=ns)
        if not tok:
            return r


def R(q):
    w, x, y, z = np.asarray(q, float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def T(r):
    m = np.eye(4); m[:3, :3] = R(r[:4]); m[:3, 3] = r[4:]; return m


def av2(g):
    b = f"{ROOT}{g['info']['split']}/{g['scene']}/"; f = lambda p: pd.read_feather(io.BytesIO(get(S3+b+p))); c = 'ring_front_center'; col = ['qw', 'qx', 'qy', 'qz', 'tx_m', 'ty_m', 'tz_m']
    I = f('calibration/intrinsics.feather').set_index('sensor_name').loc[c]; X = T(f('calibration/egovehicle_SE3_sensor.feather').set_index('sensor_name').loc[c][col].values.astype(float))
    P = f('city_SE3_egovehicle.feather').sort_values('timestamp_ns'); pt, pv = P.timestamp_ns.values, P[col].values
    pose = lambda t: T(pv[np.abs(pt-t).argmin()])          # poses are logged at every sensor timestamp
    ct = np.array(sorted(int(re.search(r'(\d+)\.jpg$', k).group(1)) for k in ls(b+f'sensors/cameras/{c}/'))); lt = np.array(sorted(int(re.search(r'(\d+)\.feather$', k).group(1)) for k in ls(b+'sensors/lidar/')))
    def one(l):
        t = ct[np.abs(ct-l).argmin()]
        if abs(t-l) > 40_000_000:
            return None
        rgb = cv2.imdecode(np.frombuffer(get(f'{S3}{b}sensors/cameras/{c}/{t}.jpg'), np.uint8), 1)[..., ::-1]; K = np.array([[I.fx_px, 0, I.cx_px], [0, I.fy_px, I.cy_px], [0, 0, 1]]); rgb, K, (h, w) = shrink(rgb, K)
        p = f(f'sensors/lidar/{l}.feather')[['x', 'y', 'z']].values.astype(float); M = np.linalg.inv(pose(t)@X)@pose(l); q = p@M[:3, :3].T+M[:3, 3]; q = q[q[:, 2] > 1]
        u = np.floor(K[0, 0]*q[:, 0]/q[:, 2]+K[0, 2]).astype(int); v = np.floor(K[1, 1]*q[:, 1]/q[:, 2]+K[1, 2]).astype(int); m = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        d = np.full((h, w), np.inf); np.minimum.at(d, (v[m], u[m]), q[m, 2]); d[~np.isfinite(d) | (d > 150)] = 0
        # drop returns seen through nearer surfaces
        near = np.where(d > 0, d, np.inf).astype(np.float32); near = cv2.erode(near, np.ones((15, 7), np.uint8)); d[d > near*1.1] = 0
        return str(t), rgb, d.astype(np.float32), K
    with ThreadPoolExecutor(4) as ex:
        return [x for x in ex.map(one, lt[np.unique(np.linspace(0, len(lt)-1, N).round().astype(int))]) if x]


def eth(src):
    sys.path.insert(0, os.path.dirname(__file__)); from prep_dimed_tum import read_depth; from PIL import Image
    ids = open(f'{src}/.index.txt').read().split(); by = {}
    for s in ids:
        c = s.split('/')[0]
        if int(hashlib.sha256(f'v6split1:eth3d:{c}'.encode()).hexdigest(), 16) % 100 < 80 and c not in ('delivery_area', 'terrace', 'pipes'):
            by.setdefault(c, []).append(s)
    for c, l in by.items():
        out = []
        for s in sorted(l):
            rgb = np.asarray(Image.open(f'{src}/{s}/image.jpg').convert('RGB')); d = read_depth(f'{src}/{s}/depth.png'); K = np.array(json.load(open(f'{src}/{s}/meta.json'))['intrinsics']); K[0] *= rgb.shape[1]; K[1] *= rgb.shape[0]
            rgb, K, hw = shrink(rgb, K); out.append((s.split('/', 1)[1].replace('/', '_'), rgb, cv2.resize(d, hw[::-1], interpolation=cv2.INTER_NEAREST), K))
        yield c, out


def save(out, fam, scene, rows):
    with open(f'{out}/{scene}.part', 'w') as f:
        for t, rgb, d, K in rows:
            n = f'{scene}__{t}.npz'; np.savez(f'{out}/{n}', rgb=rgb, depth=d.astype(np.float32), K=K.astype(np.float32)); f.write(json.dumps(dict(id=f'{scene}/{t}', family=fam, scene=scene, npz=n))+'\n')
    os.replace(f'{out}/{scene}.part', f'{out}/{scene}.idx'); print(fam, scene, len(rows), 'valid %.3f' % np.mean([(r[2] > 0).mean() for r in rows]), flush=True)


def job(a):
    kind, g, out = a
    if not os.path.exists(f"{out}/{g['scene']}.idx"):
        save(out, g['dataset']+('-video' if kind == 'arkv' else ''), g['scene'], dict(ark=ark, av2=av2, arkv=arkv)[kind](g))


def main(argc, *argv):
    kind, src, out = argv[1:4]; os.makedirs(out, exist_ok=True)
    if kind == 'eth3d':
        for c, rows in eth(src):
            save(out, 'ETH3D-outdoor' if c in ('courtyard', 'electro', 'facade', 'meadow', 'playground') else 'ETH3D-indoor', c, rows)
    else:
        gs = [g for g in json.load(open(src)) if g['dataset'] == {'ark': 'ARKitScenes', 'arkv': 'ARKitScenes', 'av2': 'Argoverse2'}[kind]]
        with ProcessPoolExecutor(8) as ex:
            list(ex.map(job, [(kind, g, out) for g in gs]))
    with open(f'{out}/index.jsonl', 'w') as f:
        for p in sorted(x for x in os.listdir(out) if x.endswith('.idx')):
            f.write(open(f'{out}/{p}').read())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
