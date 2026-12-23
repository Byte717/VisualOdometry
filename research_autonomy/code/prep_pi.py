"""Training family PanoInfinigen (huggingface.co/datasets/prs-eth/PanoInfinigen, configurations indoor and nature, BSD-3-Clause; urban is CC BY-NC and is not touched).
One panorama per shard is read by HTTP range (image and depth columns only) and cut into five upright pinhole views. All steps are resumable and count their failures.
usage: python prep_pi.py fetch <raw dir> <n indoor> <n nature>   |   cut <raw dir> <out dir>   |   check <raw dir> <out dir> <report dir>   |   rows <report dir> <config> <shard> <row,row,...>   |   subset <out dir> <panel dir> <n>   |   errors <out dir> <predict.py jsonl>
Raw depth is RAY distance in metres (step `check` tests this), clipped at 75 m. Set to 0 = unknown: everything at the clip, and the flat fog lid that some nature scenes have 50 to 75 m above the camera and that stands in for sky.
Rows of a shard lie in generation order, a few in a row from one house or landscape, so the row is taken from the middle 60% of the shard and neighbouring picks are never close (indoor: exactly 6 rows a house). scene = configuration, shard, row.
A view is dropped if under 60% of it has depth ('valid'), if its median depth is under .4 m ('near'), or if under 60% of it has both depth and a picture that is not pure black ('black': the camera sits inside an object)."""
import collections
import hashlib
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np

REPO, REV = 'prs-eth/PanoInfinigen', '2c90878f6b6a44f00708e4e622030de4f669416b'
SHARDS = dict(indoor=567, nature=431)
CLIP, SIDE, NV = 74.5, 768, 5
ASPECT = {'4:3': (4, 3), '3:2': (3, 2), '16:9': (16, 9), '3:4': (3, 4)}
cv2.setNumThreads(1)


def rng(s):
    return np.random.default_rng(int(hashlib.sha256(('r4pi:'+s).encode()).hexdigest()[:12], 16))


class Part(io.RawIOBase):
    """Read-only file that holds only bytes lo..hi of a larger one; anything outside is an error, never a silent download."""
    def __init__(self, b, lo):
        self.b, self.lo, self.p = b, lo, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.p

    def seek(self, o, w=0):
        self.p = o if w == 0 else self.p+o if w == 1 else self.lo+len(self.b)+o; return self.p

    def read(self, n=-1):
        n = self.lo+len(self.b)-self.p if n < 0 else n; a = self.p-self.lo
        if a < 0 or a+n > len(self.b):
            raise IOError(f'outside the part: {self.p} {n}')
        self.p += n; return self.b[a:a+n]


def http(s, u, r, redirect=True):
    for k in range(6):
        try:
            q = s.get(u, headers={'Range': r}, allow_redirects=redirect, timeout=120)
            if q.status_code in (206, 302, 307):
                return q
            err = f'HTTP {q.status_code}'; w = 60 if q.status_code == 429 else 5*(k+1)
        except Exception as e:
            err = repr(e)[:150]; w = 5*(k+1)
        print('retry', k, err, flush=True); time.sleep(w)
    raise IOError(err)


class Shard:
    """Footer once, then single row groups: one request each for image and depth, normals never requested."""
    def __init__(self, cfg, i):
        import pyarrow.parquet as pq
        import requests
        self.pq, self.s, self.n = pq, requests.Session(), 0; self.s.headers['User-Agent'] = 'python-requests'
        self.u = http(self.s, f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/data/{cfg}/train-{i:05d}.parquet', 'bytes=0-0', False).headers['location']
        b = http(self.s, self.u, 'bytes=-131072').content; self.n += len(b); self.m = pq.read_metadata(io.BytesIO(b)); self.rows = self.m.num_row_groups
        assert self.m.num_rows == self.rows, 'expected one panorama per row group'

    def row(self, g):
        G = self.m.row_group(g); c = {G.column(k).path_in_schema: G.column(k) for k in range(G.num_columns)}; off = lambda q: q.dictionary_page_offset if q.has_dictionary_page else q.data_page_offset
        lo = off(c['image.bytes']); hi = off(c['depth'])+c['depth'].total_compressed_size; assert 0 < hi-lo < 60e6
        b = http(self.s, self.u, f'bytes={lo}-{hi-1}').content; self.n += len(b); assert len(b) == hi-lo
        r = self.pq.ParquetFile(Part(b, lo), metadata=self.m, pre_buffer=False).read_row_group(g, columns=['image', 'depth']).to_pylist()[0]
        d = np.load(io.BytesIO(r['depth'])); assert d.dtype == np.float16 and d.shape[1] == 2*d.shape[0], (d.dtype, d.shape)
        return r['image']['bytes'], d


def fetch(a):
    raw, cfg, i = a; tag = f'{cfg}_{i:05d}'
    if os.path.exists(f'{raw}/{tag}.json'):
        return tag, None
    try:
        s = Shard(cfg, i); g = int(rng(tag).integers(int(.2*s.rows), max(int(.8*s.rows), int(.2*s.rows)+1))); png, d = s.row(g); open(f'{raw}/{tag}.png', 'wb').write(png); np.save(f'{raw}/{tag}.npy', d)
        json.dump(dict(scene=f'{tag}_r{g:03d}', config=cfg, shard=i, row=g, rows=s.rows, bytes=s.n), open(f'{raw}/{tag}.part', 'w')); os.replace(f'{raw}/{tag}.part', f'{raw}/{tag}.json'); return tag, None
    except Exception as e:
        return tag, repr(e)[:300]


def dirs(h, w):
    """Unit rays of an equirectangular grid: x right, y down, z at the image centre."""
    lon = ((np.arange(w)+.5)/w-.5)*2*np.pi; lat = (.5-(np.arange(h)+.5)/h)*np.pi
    return np.stack([np.cos(lat)[:, None]*np.sin(lon), np.repeat(-np.sin(lat)[:, None], w, 1), np.cos(lat)[:, None]*np.cos(lon)], -1).astype(np.float32)


def lid(d):
    """Height of the flat fog lid above the camera, or None. A lid is one exact height above 30 m: a .3 m slice that fills over .2% of the upper half and holds over half of everything within 3 m of it. No real surface does that."""
    h, w = d.shape; up = np.sin((.5-(np.arange(h//2)+.5)/h)*np.pi)[:, None]; q = d[:h//2][::4, ::4]; y = q*up[::4]; far = y[(q > 30) & (q < CLIP) & (y > 30)]
    if len(far) < .002*y.size:
        return None
    n, e = np.histogram(far, np.arange(30, 75.2, .15)); n2 = n[:-1]+n[1:]; k = int(n2.argmax()); H = float(e[k+1])
    return H if n2[k] > .002*y.size and n2[k] > .5*(abs(far-H) < 3).sum() else None


def clean(d):
    d = d.astype(np.float32); H = lid(d); bad = ~np.isfinite(d) | (d >= CLIP) | (d <= 0); up = np.sin((.5-(np.arange(d.shape[0])+.5)/d.shape[0])*np.pi)[:, None]; fog = np.zeros_like(bad) if H is None else (abs(d*up-H) < .4) & ~bad
    return np.where(bad | fog, 0, d), H, float(fog.mean())


def view(r, k, base):
    """Random camera of view k: yaw spread over the circle, the rest as the task fixes it."""
    a = list(ASPECT)[r.integers(4)]; p, q = ASPECT[a]; W, H = (SIDE, round(SIDE*q/p)) if p > q else (round(SIDE*p/q), SIDE); hf = float(r.uniform(35, 100))
    return dict(aspect=a, W=W, H=H, hfov=hf, yaw=float((base+k*360/NV+r.uniform(-15, 15)) % 360), pitch=float(np.clip(r.normal(0, 8), -25, 25)), roll=float(r.normal(0, 2)), f=W/2/np.tan(np.radians(hf/2)))


def rays(c, s=1):
    """Rays (z = 1 before rotation) of the pinhole at s samples per pixel side, in panorama axes, and their length."""
    x, y = np.meshgrid(((np.arange(c['W']*s)+.5)/s-c['W']/2)/c['f'], ((np.arange(c['H']*s)+.5)/s-c['H']/2)/c['f']); v = np.stack([x, y, np.ones_like(x)], -1); n = np.linalg.norm(v, axis=-1)
    a, b, g = np.radians([c['yaw'], c['pitch'], c['roll']]); Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]); Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]); Rz = np.array([[np.cos(g), -np.sin(g), 0], [np.sin(g), np.cos(g), 0], [0, 0, 1]])
    return (v/n[..., None])@(Ry@Rx@Rz).T, n


def uv(d, h, w):
    return (np.arctan2(d[..., 0], d[..., 2])/(2*np.pi)+.5)*w, (.5-np.arcsin(np.clip(-d[..., 1], -1, 1))/np.pi)*h


def cut(pano, ray, c):
    """Colour bilinear, two samples per pixel side where the panorama is denser than the view; depth nearest, ray distance to z."""
    h, w = ray.shape; s = 2 if w/(2*np.pi)/c['f'] > 1.2 else 1; u, v = uv(rays(c, s)[0], h, w); P = np.concatenate([pano[:, -8:], pano, pano[:, :8]], 1)
    im = cv2.remap(P, (u-.5+8).astype(np.float32), (v-.5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if s > 1:
        im = cv2.resize(im, (c['W'], c['H']), interpolation=cv2.INTER_AREA)
    d, n = rays(c); u, v = uv(d, h, w); r = ray[np.clip(v.astype(int), 0, h-1), u.astype(int) % w]
    return im, (r/n).astype(np.float32), r.astype(np.float32)


def cam(c):
    return np.array([[c['f'], 0, c['W']/2], [0, c['f'], c['H']/2], [0, 0, 1]], np.float32)


def slice_(a):
    raw, out, tag = a; g = json.load(open(f'{raw}/{tag}.json')); sc = g['scene']
    if os.path.exists(f'{out}/{sc}.idx'):
        return sc, None
    try:
        pano = cv2.imread(f'{raw}/{tag}.png', 1)[..., ::-1]; d0 = np.load(f'{raw}/{tag}.npy'); assert pano.shape[:2] == d0.shape, (pano.shape, d0.shape); d, H, fog = clean(d0); r = rng(sc); base = r.uniform(0, 72); L, M = [], []
        for k in range(NV):
            c = view(r, k, base); im, z, _ = cut(pano, d, c); v = z > 0; med = float(np.median(z[v])) if v.any() else 0.; dk = im.max(-1) <= 2; why = 'valid' if v.mean() < .6 else 'near' if med < .4 else 'black' if (v & ~dk).mean() < .6 else None; i = f'{sc}/v{k}'
            M.append(dict(id=i, scene=sc, config=g['config'], reject=why, valid=float(v.mean()), median=med, lo=float(np.percentile(z[v], 1)) if v.any() else 0., hi=float(np.percentile(z[v], 99)) if v.any() else 0., black=float(dk.mean()), luma=float(im.mean()), cam_height=float(d0[-1, 0]), lid=H, fog=fog, **c))
            if why is None:
                n = f'{sc}__v{k}.npz'; np.savez(f'{out}/{n}', rgb=im, depth=z, K=cam(c)); L.append(dict(id=i, family='PanoInfinigen', scene=sc, npz=n))
        open(f'{out}/{sc}.meta', 'w').writelines(json.dumps(x)+'\n' for x in M); open(f'{out}/{sc}.part', 'w').writelines(json.dumps(x)+'\n' for x in L); os.replace(f'{out}/{sc}.part', f'{out}/{sc}.idx'); return sc, None
    except Exception as e:
        return sc, repr(e)[:300]


def flat(a):
    """Two tests of the depth convention on one panorama (nature: the first only, which speaks where water or sand is flat). (1) Floor 20 to 50 degrees from straight down: share within 2% of the height straight down, if raw depth is ray distance, and if it is z on cube faces.
    (2) One cut view: share of pixels within 1% of depth of the best plane (RANSAC), if raw is ray distance, and if raw is already z."""
    raw, tag = a; d = np.load(f'{raw}/{tag}.npy').astype(np.float32)[::4, ::4]; D = dirs(*d.shape); t = np.degrees(np.arccos(np.clip(D[..., 1], -1, 1))); m = (t > 20) & (t < 50); h0 = float(np.median(d[t < 5])); R = d*D[..., 1]; C = R/abs(D).max(-1); o = [float((abs(q[m]/h0-1) < .02).mean()) for q in (R, C)]
    if tag.startswith('nature'):
        return o
    r = rng('flat'+tag); c = dict(view(r, 0, r.uniform(0, 360)), pitch=0., roll=0., hfov=90., W=768, H=576, f=384.); full = np.load(f'{raw}/{tag}.npy').astype(np.float32); _, z, ry = cut(np.zeros(full.shape+(3,), np.uint8), full, c); x, y = np.meshgrid((np.arange(768)+.5-384)/384, (np.arange(576)+.5-288)/384); s = r.integers(0, z.size, 6000); q = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3)[s]
    for zz in (z, ry):
        P = q*zz.reshape(-1)[s, None]; best = 0
        for _ in range(400):
            p = P[r.integers(0, len(P), 3)]; n = np.cross(p[1]-p[0], p[2]-p[0]); l = np.linalg.norm(n)
            if l > 1e-6:
                best = max(best, float((abs((P-p[0])@(n/l)) < .01*P[:, 2]).mean()))
        o.append(best)
    return o


def label(im, t):
    im[:26] = im[:26]//4; cv2.putText(im, t, (6, 19), 0, .5, (255, 255, 255), 1); return im


def paint(z, lo=None, hi=None):
    v = z > 0; q = np.log(np.where(v, z, 1)); lo, hi = np.percentile(q[v], [1, 99]) if v.any() and lo is None else (lo or 0, hi or 1); c = cv2.applyColorMap((np.clip((q-lo)/max(hi-lo, 1e-6), 0, 1)*255).astype(np.uint8), cv2.COLORMAP_TURBO); c[~v] = 0; return c


def sheet(rows, out, path, wide=360, high=270):
    """Pairs of picture (above) and depth laid over the picture (below), each fitted into one cell; black = unknown."""
    T = []
    for r in rows:
        z = np.load(f"{out}/{r['npz']}"); im, d = z['rgb'][..., ::-1], z['depth']; o = cv2.addWeighted(im, .4, paint(d), .6, 0); k = min(wide/im.shape[1], high/im.shape[0]); hf = 2*np.degrees(np.arctan(im.shape[1]/2/z['K'][0, 0])); C = np.zeros((2*high, wide, 3), np.uint8)
        for j, q in enumerate((im, o)):
            q = cv2.resize(q, (round(im.shape[1]*k), round(im.shape[0]*k)), interpolation=cv2.INTER_AREA); x = (wide-q.shape[1])//2; C[j*high:j*high+q.shape[0], x:x+q.shape[1]] = q
        label(C, r['id']); label(C[high:], 'fov %.0f med %.2f max %.1f' % (hf, np.median(d[d > 0]), d.max())); T.append(C)
    n = 6; T += [np.zeros_like(T[0])]*(-len(T) % n); cv2.imwrite(path, np.vstack([np.hstack(T[i:i+n]) for i in range(0, len(T), n)]), [1, 85])


def thumb(a):
    raw, tag = a; im = cv2.resize(cv2.imread(f'{raw}/{tag}.png', 1), (64, 32), interpolation=cv2.INTER_AREA).astype(np.float32)+np.random.default_rng(0).normal(0, .01, (32, 64, 3)).astype(np.float32); d = np.log(np.clip(np.load(f'{raw}/{tag}.npy').astype(np.float32), .1, 75)); return tag, im, cv2.resize(d, (64, 32), interpolation=cv2.INTER_AREA), float(np.exp(d[-1, 0])), float(np.exp(d[0, 0]))


def twins(T):
    """For every pair of panoramas, the best correlation over all turns about the vertical, of colour and of log depth; a pair must agree in both, so the lower of the two is kept."""
    def ft(x):
        x = x.reshape(32, 64, -1); w = np.sqrt(np.cos((.5-(np.arange(32)+.5)/32)*np.pi))[:, None, None]; x = (x-(x*w**2).mean((0, 1), keepdims=True)/(w**2).mean())*w; return np.fft.rfft(x/np.linalg.norm(x), axis=1)
    A, B = [np.stack([ft(t[k]) for t in T]) for k in (1, 2)]; n = len(T); S = np.zeros((n, n), np.float32)
    for i in range(n):
        ca, cb = [np.fft.irfft((np.conj(q[i])[None]*q).sum((1, 3)), n=64, axis=1) for q in (A, B)]; S[i] = np.minimum(ca, cb).max(1)
    return S


def main(argc, *argv):
    step = argv[1]
    if step == 'fetch':
        raw = argv[2]; os.makedirs(raw, exist_ok=True); J = [(raw, c, int(i)) for c, n in zip(('indoor', 'nature'), map(int, argv[3:5])) for i in np.unique(np.linspace(0, SHARDS[c]-1, n).round().astype(int))]; t0 = time.time(); bad = {}
        with ThreadPoolExecutor(4) as ex:
            for k, (t, e) in enumerate(ex.map(fetch, J)):
                if e:
                    bad[t] = e; print('FAILED', t, e, flush=True)
                if k % 50 == 49:
                    print(k+1, 'of', len(J), 'failed', len(bad), round(time.time()-t0), 's', flush=True)
        G = [json.load(open(f'{raw}/{p}')) for p in sorted(os.listdir(raw)) if p.endswith('.json')]; print('DONE fetch', dict(collections.Counter(g['config'] for g in G)), 'GB %.2f' % (sum(g['bytes'] for g in G)/1e9), 'failed', len(bad)); return int(bool(bad))
    if step == 'cut':
        raw, out = argv[2:4]; os.makedirs(out, exist_ok=True); T = sorted(p[:-5] for p in os.listdir(raw) if p.endswith('.json')); bad = {}
        with ProcessPoolExecutor(4) as ex:
            for k, (t, e) in enumerate(ex.map(slice_, [(raw, out, t) for t in T])):
                if e:
                    bad[t] = e; print('FAILED', t, e, flush=True)
                if k % 100 == 99:
                    print(k+1, 'of', len(T), flush=True)
        for x, y in (('.idx', 'index.jsonl'), ('.meta', 'meta.jsonl')):
            open(f'{out}/{y}.part', 'w').writelines(open(f'{out}/{p}').read() for p in sorted(os.listdir(out)) if p.endswith(x)); os.replace(f'{out}/{y}.part', f'{out}/{y}')
        M = [json.loads(x) for x in open(f'{out}/meta.jsonl')]
        for c in SHARDS:
            q = [m for m in M if m['config'] == c]; ok = [m for m in q if m['reject'] is None]; print(c, 'sites cut', len({m['scene'] for m in q}), 'views', len(q), 'rejected', dict(collections.Counter(m['reject'] for m in q if m['reject'])), 'kept', len(ok), 'on sites', len({m['scene'] for m in ok}), 'views per site', dict(sorted(collections.Counter(collections.Counter(m['scene'] for m in ok).values()).items())))
        print('DONE cut, panoramas', len(T), 'failed', len(bad)); return int(bool(bad))
    if step == 'rows':
        rep, c, i, g = argv[2:6]; os.makedirs(rep, exist_ok=True); s = Shard(c, int(i)); T = []
        for k in map(int, g.split(',')):
            b, d = s.row(k); a = clean(d); im = cv2.resize(cv2.imdecode(np.frombuffer(b, np.uint8), 1), (640, 320), interpolation=cv2.INTER_AREA); T.append(np.hstack([label(im, f'{c} {i} row {k} below {d[-1, 0]:.2f} above {d[0, 0]:.2f}'), paint(cv2.resize(a[0], (640, 320), interpolation=cv2.INTER_NEAREST), np.log(.2), np.log(75))])); print(c, i, k, 'of', s.rows, 'below %.3f above %.3f sum %.3f' % (d[-1, 0], d[0, 0], float(d[-1, 0])+float(d[0, 0])), 'lid', a[1], 'fog %.3f' % a[2], 'unknown %.3f' % (a[0] == 0).mean(), flush=True)
        cv2.imwrite(f'{rep}/rows_{c}_{i}.jpg', np.vstack(T), [1, 85]); print('bytes', s.n); return 0
    if step == 'subset':
        out, pan, n = argv[2], argv[3], int(argv[4]); os.makedirs(pan, exist_ok=True); by = collections.defaultdict(list); [by[r['scene'].split('_')[0]].append(r) for r in map(json.loads, open(f'{out}/index.jsonl'))]
        L = [dict(r, npz=os.path.relpath(f"{out}/{r['npz']}", pan)) for v in by.values() for r in sorted(v, key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())[:n//len(by)]]; open(f'{pan}/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in L); print(len(L), collections.Counter(r['scene'].split('_')[0] for r in L)); return 0
    if step == 'errors':
        M = {m['id']: m for m in map(json.loads, open(f'{argv[2]}/meta.jsonl'))}; P = [json.loads(x) for x in open(argv[3])]; print('rows', len(P), 'failed', sum('fail' in p for p in P)); med = lambda v: float(np.median(v)) if len(v) else float('nan')
        for q in ('U', 'K'):
            for c in ('all', 'indoor', 'nature'):
                v = [p for p in P if p['reg'] == q and 'e_med' in p and (c == 'all' or M[p['id']]['config'] == c)]; e = np.array([p['e_med'] for p in v]); al = np.array([p['al'] for p in v]); ft = np.array([np.log(np.tan(np.radians(p['fov'])/2)/np.tan(np.radians(p['fov_gt'])/2)) for p in v]); X = {k: np.array([M[p['id']][k] for p in v]) for k in ('hfov', 'cam_height', 'median', 'pitch', 'valid')}
                print(q, c, len(v), 'e_med median %.3f sd %.3f robust sd %.3f p5 %.2f p95 %.2f' % (med(e), e.std(), 1.4826*med(abs(e-med(e))), *np.percentile(e, [5, 95])), '| al median %.3f p90 %.3f over .15 %.2f' % (med(al), np.percentile(al, 90), (al > .15).mean()), '| ln tan(half angle) error median %.3f sd %.3f' % (med(ft), ft.std()), '| corr of e with', {k: round(float(np.corrcoef(e, np.log(x) if k in ('cam_height', 'median') else x)[0, 1]), 2) for k, x in X.items()})
                print('    e by camera height', [(round(float(a), 2), round(med(e[g]), 3)) for g in np.array_split(np.argsort(X['cam_height']), 4) for a in [X['cam_height'][g].mean()]], 'e and al by view angle', [(round(float(a)), round(med(e[g]), 3), round(med(al[g]), 3)) for g in np.array_split(np.argsort(X['hfov']), 4) for a in [X['hfov'][g].mean()]])
        for p in sorted((p for p in P if p['reg'] == 'K' and 'al' in p), key=lambda p: -p['al'])[:12]:
            print('worst al', p['id'], round(p['al'], 3), 'e %.2f' % p['e_med'], 'median %.2f' % M[p['id']]['median'], 'fov %.0f' % M[p['id']]['hfov'])
        return 0
    raw, out, rep = argv[2:5]; os.makedirs(rep, exist_ok=True); G = {p[:-5]: json.load(open(f'{raw}/{p}')) for p in sorted(os.listdir(raw)) if p.endswith('.json')}; R = [json.loads(x) for x in open(f'{out}/index.jsonl')]; M = {m['id']: m for m in map(json.loads, open(f'{out}/meta.jsonl'))}; o = {}
    with ProcessPoolExecutor(4) as ex:
        I = [t for t in G if t.startswith('indoor')]; F = np.array(list(ex.map(flat, [(raw, t) for t in I[::max(1, len(I)//60)]]))); NF = list(ex.map(flat, [(raw, t) for t in G if t.startswith('nature')])); T = list(ex.map(thumb, [(raw, t) for t in G]))
    F2 = np.array(NF); o['convention_nature'] = dict(n=len(F2), flat_ground_if_ray=int((F2[:, 0] > .9).sum()), flat_ground_if_cube_z=int((F2[:, 1] > .9).sum()))
    o['convention'] = dict(n=len(F), floor_share_within_2pct=dict(ray=float(np.median(F[:, 0])), cube_z=float(np.median(F[:, 1]))), best_plane_share_within_1pct=dict(ray=float(np.median(F[:, 2])), already_z=float(np.median(F[:, 3]))), ray_better=dict(floor=int((F[:, 0] > F[:, 1]).sum()), plane=int((F[:, 2] > F[:, 3]).sum())))
    for c in SHARDS:
        q = [M[r['id']] for r in R if M[r['id']]['config'] == c]
        if q:
            pc = lambda k, p=(5, 50, 95): [round(float(x), 3) for x in np.percentile([m[k] for m in q], p)]
            o[c] = dict(frames=len(q), sites=len({m['scene'] for m in q}), valid=pc('valid'), median=pc('median'), near1=pc('lo'), far99=pc('hi'), farmost=max(m['hi'] for m in q), hfov=pc('hfov', (0, 50, 100)), vfov=[round(float(x), 1) for x in np.percentile([2*np.degrees(np.arctan(m['H']/2/m['f'])) for m in q], (0, 50, 100))], cam_height=pc('cam_height'), black_over_5pct=sum(m['black'] > .05 for m in q), dark=sum(m['luma'] < 25 for m in q), lid_sites=len({m['scene'] for m in q if m['lid']}), aspect=dict(collections.Counter(m['aspect'] for m in q)))
    o['distinct_hfov'] = len({round(M[r['id']]['hfov'], 3) for r in R}); o['bytes_down'] = sum(g['bytes'] for g in G.values()); o['bytes_raw'] = sum(os.path.getsize(f'{raw}/{p}') for p in os.listdir(raw)); o['bytes_out'] = sum(os.path.getsize(f'{out}/{p}') for p in os.listdir(out))
    for c in SHARDS:
        Q = [t for t in T if t[0].startswith(c)]
        if len(Q) > 2:
            S = twins(Q); np.fill_diagonal(S, -1); a, b = np.triu_indices(len(Q), 1); s = S[a, b]; nb = s[b == a+1]; k = s.argsort()[::-1][:12]; o['twins_'+c] = dict(pairs=len(s), neighbour_pct50_95_100=np.percentile(nb, [50, 95, 100]).round(3).tolist(), all_pct50_95_100=np.percentile(s, [50, 95, 100]).round(3).tolist(), top=[(Q[a[j]][0], Q[b[j]][0], round(float(s[j]), 3), [round(x, 3) for x in Q[a[j]][3:]+Q[b[j]][3:]]) for j in k])
            if c == 'indoor':          # rooms of one house share the height from floor to ceiling to about 1 mm: among picks that agree in it, do any look alike?
                z = np.array([t[3]+t[4] for t in Q]); m = np.flatnonzero(abs(z[a]-z[b]) < .003); m = m[s[m].argsort()[::-1]]; o['same_height'] = dict(pairs=len(m), top=[(Q[a[j]][0], Q[b[j]][0], round(float(s[j]), 3), round(float(z[a[j]]), 3)) for j in m[:6]]); near = abs(np.diff(z)) < .003; o['same_height']['adjacent_picks'] = int(near.sum())
            p = lambda t: label(cv2.resize(cv2.imread(f'{raw}/{t}.png', 1), (640, 320), interpolation=cv2.INTER_AREA), f"{t} r{G[t]['row']}"); cv2.imwrite(f'{rep}/twins_{c}.jpg', np.vstack([np.hstack([p(Q[a[j]][0]), p(Q[b[j]][0])]) for j in k[:6]]), [1, 85]); cv2.imwrite(f'{rep}/neighbours_{c}.jpg', np.vstack([np.hstack([p(Q[j][0]), p(Q[j+1][0])]) for j in np.linspace(0, len(Q)-2, 6).astype(int)]), [1, 85])
    if 'same_height' in o:
        cv2.imwrite(f'{rep}/same_height.jpg', np.vstack([np.hstack([p(x[0]), p(x[1])]) for x in o['same_height']['top']]), [1, 85])
    json.dump(o, open(f'{rep}/check.json', 'w'), indent=1); print(json.dumps(o, indent=1)); r = np.random.default_rng(0)
    for c in SHARDS:
        q = [x for x in R if x['scene'].startswith(c)]
        if q:
            sheet([q[i] for i in r.permutation(len(q))[:12]], out, f'{rep}/frames_{c}.jpg')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
