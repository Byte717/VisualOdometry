"""Claim 1, sections 4 and 5: photo cuts, laser truth on the 48 x 36 grid, and the ruler's own error. No depth model runs here.
Choices and file format assumptions: experiments/X6_claim1/NOTES_truth.md.

usage: python x6_truth.py cut wanderland <root> <names.txt> <work dir>              one scene name per line
       python x6_truth.py cut straight <root> <names.txt> <work dir>                the makers' straightened photos of the same scenes
       python x6_truth.py cut trucks <root> <names.txt> <work dir> <meta dir>       one "scene name [sample token]" per line
       python x6_truth.py truth <root> <work dir> <mask dir|none> [cut=16-30]       cut = distance bands to leave out, in metres
       python x6_truth.py ruler <root> <work dir> <mask dir|none> <places.txt> <out.json>    only for scenes that are never scored
       python x6_truth.py selftest
places.txt: one "scene place [area]" per line; place = truck place or capture group; area "motorway" is in no bound.
Work dir: photos.jsonl and <id>.png from cut; truth.jsonl and <id>.npz (d = depth along the axis in metres or nan, u, v = pixel to read the prediction at; 36 x 48) from truth."""
import functools
import glob
import json
import os
import sys
import tempfile

import cv2
import numpy as np
from scipy.ndimage import minimum_filter
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
from scipy.stats import chi2, norm

GX, GY, HALF = 48, 36, np.tan(np.radians(32.5))
BANDS = {'wanderland': (.5, 1, 2, 4, 8, 16, 30), 'trucks': (2, 5, 10, 20, 40, 80)}       # first and last = the plan's range
SIDE = {'CAMERA_LEFT_FRONT': 'LIDAR_LEFT', 'CAMERA_RIGHT_FRONT': 'LIDAR_RIGHT'}
ROOF = ('LIDAR_TOP_FRONT', 'LIDAR_TOP_LEFT', 'LIDAR_TOP_RIGHT')
MIDROW_US = 0                                  # photo time stamp to the photo's middle row; not documented, taken as 0
DEAD, MARGIN, GAPLESS_US = .3, .5, 50000       # laser returns nearer than this are no returns; border around the truck's sensors; largest hole in the poses
STEP = np.r_[[.05]*3, [np.radians(.2)]*3, 1.]  # fit units: 5 cm, .2 degrees, 10 ms
PULL, BANDMIN, SEED, DRAWS = .005, 20, 0, 2000
COLS = ('a_first', 'a', 'b', 'c', 'c_far')      # (a) as first written, (a), (b), (c) from the roof cells, (c) with every truth cell beyond 40 m at the 20-40 m value
READ = {'wanderland': [(1, 2)], 'trucks': [(1, 2, 3), (1, 2, 4)]}       # parts that are added up; trucks: two readings of (c), the larger tau counts
ROOFMAX, LENT, FEW, STOP, CUT, NORUN = 40, (20, 40), 10, 20, .03, .025       # section 5: reach of part (c) in m; band that lends its value beyond it; places for a band, for a run; tau_place that cuts a band; tau_total that stops the run (D56)


# ---- files ----
def lzf(b):
    o, i = bytearray(), 0
    while i < len(b):
        c = b[i]; i += 1
        if c < 32:
            o += b[i:i+c+1]; i += c+1; continue
        n = c >> 5
        if n == 7:
            n += b[i]; i += 1
        s = o[len(o)-((c & 31) << 8)-b[i]-1:]; i += 1; n += 2; o += (s*(n//len(s)+1))[:n]
    return bytes(o)


def pcd(path):
    """Points in the laser's frame (n, 3) and their time stamps in microseconds."""
    b = open(path, 'rb').read(); h, i = {}, 0
    while 'DATA' not in h:
        j = b.index(b'\n', i); w = b[i:j].decode().split(); i = j+1; h.update({w[0]: w[1:]} if w else {})
    n = int(h['POINTS'][0]); T = [f'<{t.lower()}{s}' for t, s in zip(h['TYPE'], h['SIZE'])]; assert set(h.get('COUNT', ['1'])) == {'1'}, path
    if h['DATA'][0] == 'binary_compressed':
        c = int(np.frombuffer(b, '<u4', 1, i)[0]); b = lzf(b[i+8:i+8+c]); at = np.cumsum([0]+[n*int(s) for s in h['SIZE']]); a = {f: np.frombuffer(b, t, n, k) for f, t, k in zip(h['FIELDS'], T, at)}
    else:
        assert h['DATA'][0] == 'binary', path; a = np.frombuffer(b, list(zip(h['FIELDS'], T)), n, i)
    return np.stack([a[k].astype(float) for k in 'xyz'], 1), a['timestamp'].astype(float)


@functools.lru_cache(1)
def ply(path):
    with open(path, 'rb') as f:
        L = []
        while not L or L[-1] != ['end_header']:
            L.append(f.readline().decode().split())
        at = f.tell()
    assert ['format', 'binary_little_endian', '1.0'] in L, path; n = next(int(w[2]) for w in L if w[:2] == ['element', 'vertex']); i = next(k for k, w in enumerate(L) if w[:2] == ['element', 'vertex'])+1; T = []
    while L[i][0] == 'property':
        T.append((L[i][2], {'float': '<f4', 'float32': '<f4', 'double': '<f8', 'float64': '<f8', 'uchar': 'u1', 'uint8': 'u1', 'int': '<i4', 'uint': '<u4', 'short': '<i2', 'ushort': '<u2'}[L[i][1]])); i += 1
    a = np.memmap(path, T, 'r', at, (n,)); return np.stack([a[k] for k in 'xyz'], 1).astype(np.float32)


def colmap(path):
    """images.bin -> {photo stem: (R, t)}, world to camera."""
    b = open(path, 'rb').read(); o, i = {}, 8
    for _ in range(int(np.frombuffer(b, '<u8', 1)[0])):
        q = np.frombuffer(b, '<f8', 7, i+4); j = b.index(b'\0', i+64); o[os.path.splitext(b[i+64:j].decode().replace('/', '_'))[0]] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix(), q[4:]; i = j+9+24*int(np.frombuffer(b, '<u8', 1, j+1)[0])
    return o


def tables(meta, name):
    return [r for p in sorted(glob.glob(f'{meta}/**/{name}.json', recursive=True)) for r in json.load(open(p))]


def rows_of(path):
    return [json.loads(x) for x in open(path)]


# ---- cut ----
def cut(img, K, D, fish):
    """65-degree 4:3 cut around the camera axis, at the raw photo's own scale on the axis. Returns the cut, its K, and the largest stretch of a raw pixel."""
    h, w = img.shape[:2]; f = min(K[0, 0], K[1, 1]); W = 4*round(f*HALF/2); H = W*3//4; C = np.array([[f, 0, (W-1)/2], [0, f, (H-1)/2], [0, 0, 1.]])
    if not fish and K[0, 0] == K[1, 1] and not np.any(D):       # nothing to straighten: whole pixels are copied
        C[:2, 2] = K[:2, 2]-np.round(K[:2, 2]-C[:2, 2])
    x, y = (cv2.fisheye if fish else cv2).initUndistortRectifyMap(K, np.array(D, float), np.eye(3), C, (W, H), cv2.CV_32FC1)
    assert x.min() > -.5 and y.min() > -.5 and x.max() < w-.5 and y.max() < h-.5, 'the 65-degree cut leaves the photo'
    return cv2.remap(img, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), C, float(1/np.hypot(np.diff(x, axis=1), np.diff(y, axis=1)).min())


def list_wanderland(root, names, straight=False):
    for s in names:
        p = glob.glob(f'{root}/**/{s}/transforms.json', recursive=True); assert len(p) == 1, f'{s}: {len(p)} folders'; d = os.path.dirname(p[0]); T = json.load(open(p[0]))
        assert os.path.exists(f'{d}/raw_pcd.ply') and os.path.exists(f'{d}/sparse/0/images.bin'), f'{s}: no raw_pcd.ply or sparse/0 (a v2 scene?); not built'
        cam = {os.path.splitext(f['file_path'].replace('\\', '/').replace('/', '_'))[0]: {**T, **f} for f in T['frames']}; pose = colmap(f'{d}/sparse/0/images.bin'); J = sorted(glob.glob(f'{d}/images/*.png' if straight else f'{d}/fisheye/*.jpg')); assert J, f'{s}: no photo'
        for j in J:
            k = os.path.splitext(os.path.basename(j))[0]; c = dict(w=800, h=800, fl_x=400, fl_y=400, cx=400, cy=400, k1=0, k2=0, k3=0, k4=0) if straight else cam[k]; R, t = pose[k]
            yield dict(id=f'{s}__{k}', set='wanderland', scene=s, raw=os.path.relpath(j, root), cloud=os.path.relpath(f'{d}/raw_pcd.ply', root), R=R.tolist(), t=t.tolist(), lean=float(np.degrees(np.arccos(np.clip(-R[1, 1], -1, 1))))), \
                np.array([[c['fl_x'], 0, c['cx']], [0, c['fl_y'], c['cy']], [0, 0, 1.]]), [c['k1'], c['k2'], c['k3'], c['k4']], (c['w'], c['h'])


def list_trucks(root, names, meta):
    want = dict((n.split()+[None])[:2] for n in names); sc = {r['token']: r['name'] for r in tables(meta, 'scene') if r['name'] in want}; assert len(sc) == len(want), 'scene names not found'
    sm = {r['token']: sc[r['scene_token']] for r in tables(meta, 'sample') if r['scene_token'] in sc}; ch = {r['token']: r['channel'] for r in tables(meta, 'sensor')}; cal = {r['token']: r for r in tables(meta, 'calibrated_sensor')}; by = {}
    for r in tables(meta, 'sample_data'):
        if r['is_key_frame'] and r['sample_token'] in sm:
            by.setdefault(sm[r['sample_token']], {}).setdefault(r['sample_token'], {})[ch[cal[r['calibrated_sensor_token']]['sensor_token']]] = r
    P = {r['timestamp']: r['translation']+r['rotation'] for r in tables(meta, 'ego_pose')}; T = np.array(sorted(P)); fit = lambda r: dict(file=r['filename'], q=cal[r['calibrated_sensor_token']]['rotation'], t=cal[r['calibrated_sensor_token']]['translation'])
    for s, tok in want.items():
        S = [k for k, v in by[s].items() if k == tok or tok is None and all(c in v and os.path.exists(f"{root}/{v[c]['filename']}") for c in SIDE)]; assert len(S) == 1, f'{s}: {len(S)} key frames'; v = by[s][S[0]]
        body = np.array([cal[r['calibrated_sensor_token']]['translation'] for r in v.values()])
        for c in SIDE:
            t0 = v[c]['timestamp']+MIDROW_US; a, b = np.searchsorted(T, (t0-250000, t0+250000)); K = np.array(cal[v[c]['calibrated_sensor_token']]['camera_intrinsic'], float)
            yield dict(id=f'{s}__{c}', set='trucks', scene=s, channel=c, sample=S[0], raw=v[c]['filename'], t=int(t0), cam=fit(v[c]), side=[fit(v[SIDE[c]])], roof=[fit(v[l]) for l in ROOF], poses=[[int(x-t0)]+P[int(x)] for x in T[a:b]], body=[body.min(0).tolist(), body.max(0).tolist()]), \
                K, [0., 0, 0, 0], (v[c]['width'], v[c]['height'])


def make_cuts(kind, root, names, work, *meta):
    assert kind in ('wanderland', 'straight', 'trucks'), kind; os.makedirs(work, exist_ok=True); N = [x.strip() for x in open(names) if x.strip()]; O = []
    for r, K, D, wh in list_trucks(root, N, *meta) if kind == 'trucks' else list_wanderland(root, N, kind == 'straight'):
        img = cv2.imread(f"{root}/{r['raw']}", cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION); s = img.shape[1]/wh[0]; assert abs(img.shape[0]/wh[1]-s) < .01, r['id']; K = np.diag([s, s, 1])@K
        c, C, grow = cut(img, K, D, kind == 'wanderland'); cv2.imwrite(f"{work}/{r['id']}.png", c); O.append(dict(r, K=C.tolist(), wh=[c.shape[1], c.shape[0]], raw_wh=[img.shape[1], img.shape[0]], stretch=round(grow, 3)))
    open(f'{work}/photos.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in O); print('photos', len(O), 'scenes', len({r['scene'] for r in O}), 'cut sizes', sorted({tuple(r['wh']) for r in O}), 'largest stretch', max(r['stretch'] for r in O), 'largest lean', max((r['lean'] for r in O if 'lean' in r), default=None))


# ---- truth ----
def ego(poses, t):
    """Truck pose at times t (microseconds from the photo's middle row), between its neighbours in time."""
    P = np.array(poses, float); assert P[0, 0] <= np.min(t) and np.max(t) <= P[-1, 0] and np.diff(P[:, 0]).max() <= GAPLESS_US, 'poses do not cover the sweep'
    return Slerp(P[:, 0], Rotation.from_quat(P[:, [5, 6, 7, 4]]))(t), np.stack([np.interp(t, P[:, 0], P[:, k]-P[len(P)//2, k]) for k in (1, 2, 3)], -1)


def points(r, root, which='side', move=True):
    """Laser points in the camera's frame at the time of the photo's middle row, and which of them lie on the truck."""
    if r['set'] == 'wanderland':
        P = ply(f"{root}/{r['cloud']}")@np.array(r['R'], np.float32).T+np.array(r['t'], np.float32); P = P[P[:, 2] > 0]; return P, np.zeros(len(P), bool)
    O, B = [], []; R0, T0 = ego(r['poses'], 0.)
    for l in r[which]:
        p, t = pcd(f"{root}/{l['file']}"); k = np.isfinite(p).all(1) & (np.linalg.norm(p, axis=1) > DEAD); p = Rotation.from_quat(np.array(l['q'])[[1, 2, 3, 0]]).apply(p[k])+l['t']; t = t[k]-r['t']
        B.append(((p > np.array(r['body'][0])-MARGIN) & (p < np.array(r['body'][1])+MARGIN)).all(1)); R, T = ego(r['poses'], t if move else np.zeros(len(t))); O.append(R0.inv().apply(R.apply(p)+T-T0))
    return Rotation.from_quat(np.array(r['cam']['q'])[[1, 2, 3, 0]]).inv().apply(np.concatenate(O)-r['cam']['t']), np.concatenate(B)


def view(P, r, m=0):
    """Points inside the cut (or up to m pixels beside it): their numbers, pixels and grid cells."""
    K, (W, H) = np.array(r['K']), r['wh']; k = np.flatnonzero(P[:, 2] > .01); z = P[k, 2]; u = K[0, 0]*P[k, 0]/z+K[0, 2]; v = K[1, 1]*P[k, 1]/z+K[1, 2]
    s = (u >= -.5-m) & (u < W-.5+m) & (v >= -.5-m) & (v < H-.5+m); k, u, v = k[s], u[s], v[s]; return k, u, v, ((v+.5)*GY/H).astype(int)*GX+((u+.5)*GX/W).astype(int)


def nearest(z, c):
    o = np.lexsort((z, c)); return o[np.r_[True, np.diff(c[o]) > 0]] if len(o) else o


def cells(P, bad, r, mask=None, drop=()):
    """The nearest point of each cell is taken first; if it is out of range, on the truck or masked, the cell has no truth."""
    k, u, v, c = view(P, r); z = P[k, 2]; i = nearest(z, c); z, u, v, c, b = z[i], u[i], v[i], c[i], bad[k[i]]; lo, hi = BANDS[r['set']][0], BANDS[r['set']][-1]
    m = np.zeros(len(z), bool) if mask is None else mask[np.round(v).astype(int), np.round(u).astype(int)] == 0; far = z > hi; gone = np.any([(z >= a) & (z < e) for a, e in drop], 0) if drop else np.zeros(len(z), bool); ok = (z >= lo) & ~far & ~b & ~m & ~gone
    G = np.full((3, GY*GX), np.nan, np.float32); G[:, c[ok]] = z[ok], u[ok], v[ok]; n = GX*GY
    return G.reshape(3, GY, GX), k[i[ok]], dict(cover=round(ok.sum()/n, 4), empty=round(1-len(z)/n, 4), near=round((z < lo).mean() if len(z) else 0, 4), truck=round(b.sum()/n, 4), masked=round(m.sum()/n, 4))


def spacing(P, at, r):
    """Distance between neighbouring points on the surface at the truth points: from the circle that holds the 12 nearest; right for even and for random clouds."""
    return cKDTree(P[view(P, r)[0]]).query(P[at], 13)[0][:, -1]*np.sqrt(np.pi/12)


def read_mask(r, d):
    if d == 'none':
        return None
    p = [f'{d}/{k}.png' for k in (r['id'], r.get('channel')) if k and os.path.exists(f'{d}/{k}.png')]; assert p, f"{r['id']}: no mask"; m = cv2.imread(p[0], 0); assert m.shape == tuple(r['wh'][::-1]), p[0]; return m


def make_truth(root, work, masks, *a):
    drop = [tuple(map(float, x.split('-'))) for x in a[0][4:].split(',')] if a else []; O = []
    for r in rows_of(f'{work}/photos.jsonl'):
        P, bad = points(r, root); G, at, q = cells(P, bad, r, read_mask(r, masks), drop); np.savez_compressed(f"{work}/{r['id']}.npz", d=G[0], u=G[1], v=G[2]); q.update(id=r['id'], set=r['set'], scene=r['scene'], ok=bool(q['cover'] >= .1), mask=masks != 'none')
        if r['set'] == 'wanderland':
            q['mm'] = round(1000*float(np.median(spacing(P, at, r))), 1) if len(at) else None
        O.append(q)
    for s in {q['scene'] for q in O if q.get('mm')}:
        S = [q for q in O if q['scene'] == s]; x = np.median([q['mm'] for q in S if q['mm']]); [q.update(ok=q['ok'] and bool(x <= 50), scene_mm=float(x)) for q in S]
    open(f'{work}/truth.jsonl', 'w').writelines(json.dumps(q)+'\n' for q in O); print('photos', len(O), 'with truth', sum(q['ok'] for q in O), 'scenes left', len({q['scene'] for q in O if q['ok']}), 'median cover', np.median([q['cover'] for q in O]))


# ---- ruler ----
def front(P, r, strict=False):
    """The nearest points on a grid 16 times finer, without those seen through a surface: a point goes if points 10% nearer lie in all eight boxes of 1.5 cells around it; strict, for part (a): on its left, right, upper and lower side, three boxes each. Beside a straight edge one side is empty. Returns pixels, depths, the fine step and the points' numbers."""
    q = r['wh'][0]/GX/8; k, u, v, _ = view(P, r, 11.9*q); z = P[k, 2]; y, x = ((v+.5)//q).astype(int)+18, ((u+.5)//q).astype(int)+18; i = nearest(z, ((v+.5)//(q/2)).astype(int)*10000+((u+.5)//(q/2)).astype(int)); x, y, z = x[i], y[i], z[i]; D = np.full((GY*8+36, GX*8+36), np.inf); np.minimum.at(D, (y, x), z)
    M = minimum_filter(D, 11, mode='constant', cval=np.inf); s = (y >= 18) & (y < GY*8+18) & (x >= 18) & (x < GX*8+18); x, y, z, i = x[s], y[s], z[s], i[s]; N = np.array([[M[y+a, x+b] for b in (-6, 0, 6)] for a in (-6, 0, 6)]); N[1, 1] = 0; m = np.max([N[0].min(0), N[2].min(0), N[:, 0].min(0), N[:, 2].min(0)], 0) if strict else N.max((0, 1))
    s = z <= 1.1*m; return np.stack([u, v], 1)[i[s]], z[s], q, k[i[s]]


def change(P, r, G):
    """ln of the depths in grid G over the depth that cloud P shows at the same pixels, from a plane through its 12 nearest front points (those within 20% of the nearest one)."""
    X, z, q, _ = front(P, r); h = np.isfinite(G[0]); Q = np.stack([G[1][h], G[2][h]], 1); d, j = cKDTree(X).query(Q, 12); o = np.full(G[0].shape, np.nan); w = 1/z[j]; s = (abs(w/w[:, :1]-1) < .2)[..., None]
    A = np.concatenate([(X[j]-Q[:, None])/q, np.ones(j.shape+(1,))], -1)*s; M = np.linalg.inv(np.einsum('nki,nkj->nij', A, A)+1e-6*np.eye(3)); w0 = np.einsum('ni,nki,nk->n', M[:, 2], A, w)
    ok = (d[:, -1] < 16*q) & (w0 > 0) & (M[:, 2, 2] < 1)       # the last: the pixel lies among the points, not off to one side
    o[h] = np.where(ok, np.log(G[0][h]*np.where(ok, w0, 1)), np.nan); return o


def edge_points(P, r):
    """Outlines of near things in the laser: an outermost near point with neighbours over 20% farther, moved outward by half the distance between points, and the outward direction. The far points are not used for the place, because laser and camera see different ones. At most 2,500."""
    X, z, q, _ = front(P, r); d, j = cKDTree(X).query(X, 13, distance_upper_bound=5*q); w = 1/np.r_[z, np.inf][j]; D = np.r_[X, [[0, 0]]][j]-X[:, None]; far = (w < w[:, :1]/1.2) & np.isfinite(d); near = np.isfinite(d) & ~far; near[:, 0] = False; k = near.sum(1); i = np.flatnonzero(far.any(1) & (k >= 3))
    d, w, D, far, near, k = d[i], w[i], D[i], far[i], near[i], k[i]; n = (D*far[..., None]).sum(1); n /= np.linalg.norm(n, axis=1)[:, None]+1e-9; gap = np.where(near, d, 0).max(1)*np.sqrt(np.pi/2/k); out = np.where(near, np.einsum('nki,ni->nk', D, n), -np.inf).max(1)
    s = (out < .5*gap) & (w[:, 0]-np.where(far, w, 0).max(1) > 3*np.where(near, abs(w-w[:, :1]), 0).max(1)); s = np.flatnonzero(s); s = s[::len(s)//2500+1]; m = X[i[s]]+n[s]*gap[s, None]/2; K = np.array(r['K'])       # the second test drops slopes, where depth changes as fast on the near side
    return np.stack([(m[:, 0]-K[0, 2])/K[0, 0], (m[:, 1]-K[1, 2])/K[1, 1], np.ones(len(m))], 1)*z[i[s]][:, None], n[s]


def moved(P, x, V):
    x = np.r_[x, np.zeros(7-len(x))]*STEP; return Rotation.from_rotvec(x[3:6]+x[6]*V[3:]).apply(P)+x[:3]+x[6]*V[:3]


def fit(P, r, img, mask=None):
    """(b) Shift, turn and (trucks) time that lay the laser's depth steps best on the photo's edges of the same direction. Steps on or beside masked things are left out, since those may move. Returns the settings in units of STEP, the motion of points in 10 ms, the number of steps."""
    V = np.zeros(6); n = 6; K = np.array(r['K'])
    if r['set'] == 'trucks':
        (Ra, Rb), T = ego(r['poses'], np.array([0., 1e4])); C = Rotation.from_quat(np.array(r['cam']['q'])[[1, 2, 3, 0]]); c = np.array(r['cam']['t']); D = C.inv()*Rb.inv()*Ra*C; V = np.r_[C.inv().apply(Rb.inv().apply(Ra.apply(c)+T[0]-T[1])-c), D.as_rotvec()]; n = 7
    E, N = edge_points(P, r); L = {}
    if mask is not None:
        m = cv2.erode((mask > 0).astype(np.uint8), np.ones((2*(r['wh'][0]//80)+1,)*2)); u, v = ((K[i, i]*E[:, i]/E[:, 2]+K[i, 2]).round().astype(int).clip(0, r['wh'][i]-1) for i in (0, 1)); s = m[v, u] > 0; E, N = E[s], N[s]
    if len(E) < 50:
        return None, V, len(E)
    for s in (8, 4, 2, 1):
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), s*r['wh'][0]/800); G = [cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)]; m = np.hypot(*G); L[s] = [x/(m+np.quantile(m, .9)) for x in G]

    def loss(x, s):
        Q = moved(E, x, V); u, v = (K[0, 0]*Q[:, 0]/Q[:, 2]+K[0, 2]).astype(np.float32), (K[1, 1]*Q[:, 1]/Q[:, 2]+K[1, 2]).astype(np.float32)
        return PULL*(x@x)+np.maximum(abs(x)-3, 0).sum()-float(abs(sum(cv2.remap(g, u, v, cv2.INTER_LINEAR).ravel()*N[:, k] for k, g in enumerate(L[s]))).mean())
    best = []
    for chain in ((8, 4, 2, 1), (4, 2, 1), (2, 1), (1,)):       # from coarse to fine, entered at each level; the best at the finest level counts
        x = np.zeros(n)
        for s in chain:
            x = minimize(loss, x, (s,), 'Powell', options=dict(xtol=.02, ftol=1e-5)).x
        best.append((loss(x, 1), tuple(x)))
    return np.array(min(best)[1]), V, len(E)


def parts(r, root, work, masks):
    """For each part of section 5: ln change of depth at the same pixel per cell (nan = none) and the distance there."""
    P, bad = points(r, root); mask = read_mask(r, masks); G, _, q = cells(P, bad, r, mask); k = front(P, r, True)[3]; s = cells(P[k], bad[k], r, mask)[0][0]; o = dict(a=(np.log(s/G[0]), G[0])); x, V, q['steps'] = fit(P, r, cv2.imread(f"{work}/{r['id']}.png"), mask)
    q['fit'] = None if x is None else (np.r_[x, np.zeros(7-len(x))]*np.r_[[50]*3, [.2]*3, 10]).round(2).tolist()       # mm right, down, ahead; degrees; ms
    for n, C in (('b', None if x is None else (moved(P, x, V), bad)), ('c', points(r, root, 'roof') if 'roof' in r else None)):
        if C is not None:
            g = cells(*C, r, mask)[0]; e = change(P, r, g); o[n] = e, g[0]/np.exp(e)
    return o, q


def mid(x):
    x = x[~np.isnan(x)]; return np.median(x) if len(x) >= BANDMIN else np.nan


def pull(x):
    """(a): how far the cells that the strict filter changes or empties (x not 0) can pull the median, for cell errors of 10%. No limit from half of the cells on. Minus: seen through a surface means too far."""
    return -.1*norm.ppf(.5/max((x == 0).mean(), .5))


def values(L, scenes, bands):
    """Scenes x COLS: median over the cells in these distance bands, then the mean over the scene's photos; nan = no value, inf = no limit. For (a) the 20 cells are counted before the filter. No (c) is read beyond 40 m."""
    A = np.full((len(L), len(COLS)), np.nan); near, far = [b for b in bands if b[1] <= ROOFMAX], [b for b in bands if b[1] > ROOFMAX]; inside = lambda d, w: np.isfinite(d) & np.any([(d >= lo) & (d < hi) for lo, hi in w], 0)
    for i, o in enumerate(L):
        at = lambda n, w: o[n][0][inside(o[n][1], w)]; x = at('a', bands); A[i, 0] = mid(x)
        if len(x) >= BANDMIN:
            A[i, 1] = pull(x)
        if 'b' in o:
            A[i, 2] = mid(at('b', bands))
        if 'c' in o:
            A[i, 3] = mid(at('c', near+[LENT]*bool(far))); n = inside(o['a'][1], far).sum(); lent = mid(at('c', [LENT])); n *= n >= BANDMIN
            if n == 0 or lent == lent:
                A[i, 4] = mid(np.r_[at('c', near), np.full(n, lent)])
    return np.array([mean(A[[s == t for t in scenes]]) for s in dict.fromkeys(scenes)])


def mean(A):
    """Over the first axis, without the missing ones; nan if all are missing."""
    n = (~np.isnan(A)).sum(0); return np.nansum(A, 0)/np.where(n, n, np.nan)


def tau(A, place):
    """A = scenes x parts. Squares are averaged inside a place, then over places, all equal; parts are added; root. For "place" each part's average over places is taken off first. Two upper 95% bounds, the larger counts: 1 from redraws of whole places, 2 from chi-square. n = fewest places behind any part."""
    I = [[p == q for q in place] for p in dict.fromkeys(place)]; M, Q = (np.array([mean(B[i]) for i in I]) for B in (A, A**2)); n = int((~np.isnan(M)).sum(0).min()); D = np.random.default_rng(SEED).integers(len(M), size=(DRAWS, len(M))); o = dict(n=n)
    with np.errstate(invalid='ignore', divide='ignore'):
        m, q = (np.stack([mean(X), *mean(X[D].swapaxes(0, 1))]) for X in (M, Q)); s = q-m**2; T = np.sqrt(np.stack([q.sum(1), np.where(s < 1e-12, 0, s).sum(1)]))       # value first, then the redraws; under 1e-12 is rounding noise of equal places
        for i, k in enumerate(('total', 'place')):
            up = [T[i, 0]**2/np.quantile(T[i, 1:], .05)*n/(n-1), T[i, 0]*np.sqrt(n/chi2.ppf(.05, n-i))] if n > 1 else [np.nan]*2
            o[k] = dict(value=num(T[i, 0]), bounds=[num(x) for x in up], tau=num(np.max(up)))
    return o


def num(x):
    """All digits, because the limits of section 5 are compared with it; None = no value or no limit."""
    return float(x) if np.isfinite(x) else None


def shown(o):
    """For printing only: 4 digits, rounded up."""
    return json.loads(json.dumps(o), parse_float=lambda x: float(np.ceil(round(float(x)*1e4, 6))/1e4))


def verdict(L, S, W, kind, speed):
    """Section 5's rules. L = parts of each photo, S = its scene, W = scene -> (place, area), speed = scene -> m/s."""
    U = np.array(list(dict.fromkeys(S))); area = np.array([W[s][1] for s in U]); place = np.array([W[s][0] for s in U]); E = BANDS[kind]; B = list(zip(E, E[1:])); C = sorted({i for r in READ[kind] for i in r}); name = lambda b: f'{b[0]:g}-{b[1]:g}'; road = area != 'motorway'; worst = lambda T: dict(n=min(t['n'] for t in T), **{k: max((t[k] for t in T), key=lambda x: (x['tau'] is None, x['tau'] or 0)) for k in ('total', 'place')})
    def look(bands, k):
        A = values(L, S, bands)[k]; w = place[k]; P = np.array([mean(A[w == p]**2) for p in dict.fromkeys(w)]); by = lambda x: {COLS[i]: x[i] for i in [0]+C}
        return dict(scenes=len(A), places=by((~np.isnan(P)).sum(0).tolist()), rms=by([num(x) for x in np.sqrt(mean(P))]), **worst([tau(A[:, r], w) for r in READ[kind]]), scenes_half_changed=U[k][np.isinf(A[:, 1])].tolist(), with_a_as_first_written=worst([tau(A[:, (0, *r[1:])], w) for r in READ[kind]]))
    whole = look(B, road); bands = {name(b): look(B[i:i+1], road) for i, b in enumerate(B)}; bad = lambda t: t['n'] < FEW or t['place']['tau'] is None or t['place']['tau'] > CUT; keep = [b for b in B if not bad(bands[name(b)])]; rest = look(keep, road) if keep else None
    why = [x for x, no in ((f"{whole['n']} places over the whole range, under {STOP}", whole['n'] < STOP), ('no band left', not keep), (f"{rest and rest['n']} places after the cut, under {STOP}", rest and rest['n'] < STOP), ('a bound has no value', rest and None in (rest['total']['tau'], rest['place']['tau'])), (f"tau_total {shown(rest and rest['total']['tau'])} is above {NORUN}", rest and (rest['total']['tau'] or 0) > NORUN)) if no]
    A = values(L, S, B); P = {p: mean(A[(place == p) & road]**2) for p in dict.fromkeys(place[road])}; size = lambda p: float(np.sqrt(max(np.nansum(P[p][list(r)]) for r in READ[kind]))); v = lambda p: num(np.mean([speed[s] for s in W if W[s][0] == p and s in speed] or [np.nan])); plain = lambda t: {k: t[k] for k in ('scenes', 'places', 'rms')} | {k: t[k]['value'] for k in ('total', 'place')}
    o = dict(set=kind, slots=dict(tau_total=rest and rest['total']['tau'], tau_place=rest and rest['place']['tau'], bands_cut=[name(b) for b in B if b not in keep]), no_run=why, after_cut=rest, whole=whole, bands=bands, areas={a: plain(look(B, area == a)) for a in sorted(set(area[road]))}, motorway=plain(look(B, ~road)) if (~road).any() else None,
             largest_places=[(p, 'no limit' if np.isinf(size(p)) else size(p)) for p in sorted(P, key=size, reverse=True)[:3]], places_without_a_value=[(p, 'm/s', v(p)) for p in dict.fromkeys(q for q, a in W.values() if a != 'motorway') if p not in P or np.isnan(P[p][C]).any()], seed=SEED, draws=DRAWS)
    if kind == 'trucks':
        far = [(o['c'][0][(o['c'][1] >= ROOFMAX) & np.isfinite(o['c'][0])], np.isfinite(o['c'][0]).sum()) for o in L]; in_band = lambda k, b: sum(int((np.isfinite(o['c' if k else 'a'][1]) & (~np.isnan(o['c'][0]) if k else True) & (o['c' if k else 'a'][1] >= b[0]) & (o['c' if k else 'a'][1] < b[1])).sum()) for o in L); o['cells_with_c_per_truth_cell'] = {name(b): num(in_band(1, b)/max(in_band(0, b), 1)) for b in B}; o['c_beyond_40_m'] = dict(share_of_cells=num(np.mean([len(x)/n for x, n in far if n] or [np.nan])), median_by_photo=[num(np.median(x)) if len(x) >= BANDMIN else None for x, _ in far])
    return o, dict(zip(U.tolist(), [{COLS[i]: num(a[i]) for i in C} for a in A]))


def make_ruler(root, work, masks, places, out):
    W = {w[0]: (w[1], (w[2:] or [''])[0]) for w in map(str.split, open(places)) if w}; ok = {q['id'] for q in rows_of(f'{work}/truth.jsonl') if q['ok']}; R0 = rows_of(f'{work}/photos.jsonl'); R = [r for r in R0 if r['id'] in ok]; lost = sorted({r['scene'] for r in R0}-set(W)); assert R and not lost, f'not in {places}: {lost}'
    speed = {r['scene']: float(np.hypot(*(np.array(r['poses'][-1][1:3])-r['poses'][0][1:3]))/(r['poses'][-1][0]-r['poses'][0][0])*1e6) for r in R0 if 'poses' in r}; L, Q = zip(*[parts(r, root, work, masks) for r in R]); o, scenes = verdict(L, [r['scene'] for r in R], W, R[0]['set'], speed)
    o.update(photos=len(R), photos_without_truth=[r['id'] for r in R0 if r['id'] not in ok], scenes_without_photo=sorted(set(W)-{r['scene'] for r in R0}), masks=masks != 'none', per_scene=scenes, per_photo={r['id']: q for r, q in zip(R, Q)}); json.dump(o, open(out, 'w'), indent=1); print(o['set'], 'photos', len(R), 'slots', shown(o['slots']), 'no run:', o['no_run'] or 'nothing stops it', '| (a) as first written:', shown(o['after_cut'] and o['after_cut']['with_a_as_first_written']))


# ---- made-up scenes ----
def cast(o, d, S):
    """Boxes (low corner, high corner, grey); the first is the room, seen from inside. Distance in units of d, and the grey value."""
    for i, (a, b, c) in enumerate(S):
        with np.errstate(divide='ignore', invalid='ignore'):
            x, y = (np.array(a)-o)/d, (np.array(b)-o)/d; n, f = np.minimum(x, y), np.maximum(x, y)
        if i == 0:
            t = f.min(-1); g = c+20.*np.argmin(f, -1)
        else:
            m = n.max(-1); h = (m > 0) & (m <= f.min(-1)) & (m < t); t = np.where(h, m, t); g = np.where(h, c+15.*np.argmax(n, -1), g)
    return t, g+8*((np.floor((o+d*t[..., None])*2.02).sum(-1) % 2) > 0)


def sprinkle(S, mm, G):
    """A cloud with this mean spacing over every face, seen or not."""
    O = []
    for a, b, _ in S:
        a, b = np.array(a, float), np.array(b, float)
        for k in range(3):
            i, j = [x for x in range(3) if x != k]
            for e in (a, b):
                p = a+(b-a)*G.random((int((b-a)[i]*(b-a)[j]/(mm/1000)**2), 3)); p[:, k] = e[k]; O.append(p)
    return np.concatenate(O)


def room(G, n=6):
    """World axes = camera axes: x right, y down, z ahead."""
    S = [((-3, -1.3, -1), (3, 1.25, 8), 90)]
    for _ in range(n):
        w, h, z = G.uniform(.4, 1.2), G.uniform(.6, 1.8), G.uniform(1.2, 4); x = G.uniform(-.6, .6)*z; S.append(((x-w/2, 1.25-h, z), (x+w/2, 1.25, z+.3), G.uniform(20, 200)))
    return S


def photo_row(f=450., R=np.eye(3), t=np.zeros(3), **k):
    W = 4*round(f*HALF/2); H = W*3//4; return dict(id='x', set='wanderland', scene='s', K=[[f, 0, (W-1)/2], [0, f, (H-1)/2], [0, 0, 1.]], wh=[W, H], R=R.tolist(), t=t.tolist(), **k)


def see(r, S, R, c):
    """Depth and grey photo of the cut camera; R turns camera into world, c is its place."""
    K = np.array(r['K']); v, u = np.mgrid[:r['wh'][1], :r['wh'][0]]; t, g = cast(np.array(c, float), np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones(u.shape)], -1)@R.T, S); return t, cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def true_at(r, S, R, c, G):
    K = np.array(r['K']); return cast(np.array(c, float), np.stack([(G[1]-K[0, 2])/K[0, 0], (G[2]-K[1, 2])/K[1, 1], np.ones(G[1].shape)], -1)@R.T, S)[0]


LAY = np.array([[0, 0, 1.], [-1, 0, 0], [0, -1, 0]])       # camera axes (right, down, ahead) in truck axes (ahead, left, up)
RINGS = {'side': np.radians(np.r_[-25, -19, -14:-6, np.linspace(-6, 3, 50), 5, 8, 11, 15]), 'roof': np.radians(np.linspace(-45, 45, 64))}


def street(G):
    S = [((-60, -30, 0), (200, 30, 25), 90)]
    for _ in range(40):
        x, y = G.uniform(8, 60), G.choice([-1, 1])*G.uniform(3, 14); w, l, h = G.uniform(.3, 2.5), G.uniform(.3, 6), G.uniform(1, 5); S.append(((x, y-w/2, 0), (x+l, y+w/2, h), G.uniform(20, 200)))
    return S


def truck(speed=25., rate=0., f=640.):
    """One made-up truck photo: poses every 10 ms around it, camera 2.1 m up, turned 15 degrees to the left."""
    t = np.arange(-150000, 150001, 10000); a = rate*t*1e-6; o = np.array([6e5, 5.3e6, 0]); Q = lambda R: Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]].tolist(); P = [[int(x), *(o+[speed*x*1e-6, 0, 0]), np.cos(b/2), 0, 0, np.sin(b/2)] for x, b in zip(t, a)]
    r = photo_row(f); r.update(set='trucks', channel='CAMERA_LEFT_FRONT', t=1695473372698161, poses=P, cam=dict(q=Q(Rotation.from_euler('z', 15, degrees=True).as_matrix()@LAY), t=[5.1, 1.4, 2.1]), body=[[-8, -1.4, .3], [5.2, 1.4, 3.2]]); return r, o


def sweep(r, o, S, kind, at, lag_us, tilt=0., turn=0.):
    """One turn of a laser, clockwise in 100 ms, passing the camera's axis lag_us after the photo; each ray leaves from where the truck is at that moment. Points in the laser's frame."""
    az = np.radians(np.arange(75, -45, -.2)); T = np.round(lag_us+(np.radians(15)-az)/(2*np.pi)*1e5); e, a = np.meshgrid(RINGS[kind], az, indexing='ij'); t = np.tile(T, len(e)); d = np.stack([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)], -1).reshape(-1, 3)
    C = Rotation.from_euler('zy', [turn, tilt], degrees=True); R, X = ego(r['poses'], t); X = X-ego(r['poses'], 0.)[1]; w, _ = cast(R.apply(at)+X, R.apply(C.apply(d)), S); return d*w[:, None], t, C


def put_pcd(path, p, t):
    """Compressed as the maker does; only plain runs, so any reader can open it."""
    b = b''.join(p[:, k].astype('<f4').tobytes() for k in range(3))+np.zeros(len(p), '<f4').tobytes()+t.astype('<u8').tobytes(); c = b''.join(bytes([len(b[i:i+32])-1])+b[i:i+32] for i in range(0, len(b), 32))
    open(path, 'wb').write((f'# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity timestamp\nSIZE 4 4 4 4 8\nTYPE F F F F U\nCOUNT 1 1 1 1 1\nWIDTH {len(p)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(p)}\nDATA binary_compressed\n').encode()+np.array([len(c), len(b)], '<u4').tobytes()+c)


def add_lasers(r, o, S, d, lag=-12000):
    r['side'], r['roof'] = [], []
    for k, at, tilt, turn in (('side', [5., 1.3, 2.2], 0, 0), ('roof', [4.5, 0, 3.2], 25, 0), ('roof', [4., 1.2, 3.2], 25, 60), ('roof', [4., -1.2, 3.2], 25, -60)):
        p, t, C = sweep(r, o, S, k, np.array(at), lag, tilt, turn); f = f"{r['id']}_{k}{len(r[k])}.pcd"; s = np.linalg.norm(p, axis=1) < (200 if k == 'side' else 35); put_pcd(f'{d}/{f}', p[s], t[s]+r['t']); r[k].append(dict(file=f, q=C.as_quat()[[3, 0, 1, 2]].tolist(), t=at))


def put_street(d, G, name, S, **k):
    """A made-up truck photo with its laser files, and what the camera would truly see."""
    r, o = truck(**k); r['id'] = name; r['scene'] = name; add_lasers(r, o, S, d); R = Rotation.from_quat(np.array(r['cam']['q'])[[1, 2, 3, 0]]).as_matrix(); c = np.array(r['cam']['t']); r['true'] = R, c; return r


def files(d, G):
    """One made-up scene of each set in the public file formats, for a run through cut, truth and ruler."""
    s = f'{d}/w/data/v1/02_evaluation_ready/abc'; [os.makedirs(x) for x in (f'{s}/fisheye', f'{s}/images', f'{s}/sparse/0', f'{d}/t/meta', f'{d}/t/raw')]; S = room(G); F = np.diag([1., -1, -1]); w, h, f, k = 960, 540, 300., (.03, -.01, .002, 0.)
    P = sprinkle(S, 12, G)@F+[10, 1, -4]; open(f'{s}/raw_pcd.ply', 'wb').write(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nend_header\n'.encode()+np.rec.fromarrays([*P.T.astype('<f4'), np.zeros(len(P), 'u1')], dtype='<f4,<f4,<f4,u1').tobytes())
    v, u = np.mgrid[:h, :w]; x, y = (u-(w-1)/2)/f, (v-(h-1)/2)/f; q = np.hypot(x, y); a = np.linspace(0, 1.5, 3000); a = np.interp(q, a*(1+k[0]*a**2+k[1]*a**4+k[2]*a**6+k[3]*a**8), a); ray = np.stack([np.tan(a)*x/np.maximum(q, 1e-9), np.tan(a)*y/np.maximum(q, 1e-9), np.ones(q.shape)], -1)
    n = b''; J = []; v, u = np.mgrid[:800, :800]; cv2.imwrite(f'{s}/images/left_0.png', cast(np.array([-.1, 0, 0]), np.stack([(u-400)/400, (v-400)/400, np.ones(u.shape)], -1), S)[1].clip(0, 255).astype(np.uint8))
    for i in range(3):
        c = np.array([.1*i-.1, 0, 0]); cv2.imwrite(f'{s}/fisheye/left_{i}.jpg', cast(c, ray, S)[1].clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 98]); t = -F@(c@F+[10, 1, -4]); n += np.array([i], '<u4').tobytes()+np.array([0, 1., 0, 0, *t], '<f8').tobytes()+np.array([1], '<u4').tobytes()+f'left_{i}.jpg\0'.encode()+np.array([1], '<u8').tobytes()+bytes(24)
        J.append(dict(file_path=f'left/{i}.png', transform_matrix=np.eye(4).tolist(), w=2*w, h=2*h, fl_x=2*f, fl_y=2*f, cx=w-1, cy=h-1, k1=k[0], k2=k[1], k3=k[2], k4=k[3]))
    open(f'{s}/sparse/0/images.bin', 'wb').write(np.array([3], '<u8').tobytes()+n); json.dump(dict(frames=J), open(f'{s}/transforms.json', 'w')); open(f'{d}/w.txt', 'w').write('abc\n')
    S2 = street(G); r = put_street(f'{d}/t/raw', G, 'one', S2, rate=.05); c = r['cam']; _, img = see(photo_row(640., ), S2, *r['true']); big = np.zeros((943, 1980, 3), np.uint8); H, W = img.shape[:2]; big[160:160+H, 580:580+W] = img; K = [[640, 0, 580+(W-1)/2], [0, 640, 160+(H-1)/2], [0, 0, 1]]
    T = {n: [] for n in ('sample_data', 'calibrated_sensor', 'sensor')}; T['ego_pose'] = [dict(timestamp=p[0]+r['t'], translation=p[1:4], rotation=p[4:]) for p in r['poses']]; T['scene'] = [dict(token='s', name='one', description='area.city;weather.clear'), dict(token='z', name='two', description='area.highway;weather.clear'), dict(token='y', name='three', description='area.rural')]; T['sample'] = [dict(token='k', scene_token='s')]
    for ch, f, q, t in [(c0, f'{c0}.jpg', c['q'], c['t']) for c0 in SIDE]+[(l, x['file'], x['q'], x['t']) for l, x in zip(('LIDAR_LEFT', *ROOF), r['side']+r['roof'])]+[('LIDAR_RIGHT', r['side'][0]['file'], r['side'][0]['q'], r['side'][0]['t'])]:
        T['sensor'].append(dict(token=ch, channel=ch)); T['calibrated_sensor'].append(dict(token='c'+ch, sensor_token=ch, translation=t, rotation=q, camera_intrinsic=K if ch in SIDE else [])); T['sample_data'].append(dict(sample_token='k', calibrated_sensor_token='c'+ch, filename=f, timestamp=r['t'], is_key_frame=True, width=1980, height=943))
    [json.dump(v, open(f'{d}/t/meta/{n}.json', 'w')) for n, v in T.items()]; [cv2.imwrite(f'{d}/t/raw/{x}.jpg', big, [cv2.IMWRITE_JPEG_QUALITY, 98]) for x in SIDE]; open(f'{d}/t.txt', 'w').write('one\n'); return S, S2, r


def selftest():
    G = np.random.default_rng(7); med = lambda x: float(np.nanmedian(x)); I = np.eye(3)

    def say(name, ok, *a):
        print('ok  ' if ok else 'FAIL', name, *a, flush=True); bad.append(name) if not ok else None
    bad = []; say('lzf', lzf(b'\x00a\xe0\x00\x00') == b'a'*10 and lzf(b'\x02abc\x20\x02') == b'abcabc')
    with tempfile.TemporaryDirectory() as d:
        # files: cut, truth, ruler
        S, S2, r = files(d, G); make_cuts('wanderland', f'{d}/w', f'{d}/w.txt', f'{d}/ww'); make_cuts('straight', f'{d}/w', f'{d}/w.txt', f'{d}/ws'); make_cuts('trucks', f'{d}/t/raw', f'{d}/t.txt', f'{d}/tt', f'{d}/t/meta')
        for k, root, sc in (('ww', f'{d}/w', S), ('ws', f'{d}/w', S), ('tt', f'{d}/t/raw', S2)):
            make_truth(root, f'{d}/{k}', 'none'); R = rows_of(f'{d}/{k}/photos.jsonl')
            for i, q in enumerate(R[:2]):
                M, c = (I, np.array([.1*i-.1, 0, 0])) if k != 'tt' else r['true']; img = cv2.imread(f"{d}/{k}/{q['id']}.png"); z = np.load(f"{d}/{k}/{q['id']}.npz"); g = np.stack([z['d'], z['u'], z['v']]); e = np.log(g[0]/true_at(q, sc, M, c, g))
                say(f"files {k} {q['id']}: cut against a direct picture (mean grey difference), truth against real depth (median, share over 5% off)", abs(img.astype(float)-see(q, sc, M, c)[1]).mean() < 2 and abs(med(e)) < .002 and np.nanmean(abs(e) > .05) < .03, round(abs(img.astype(float)-see(q, sc, M, c)[1]).mean(), 2), round(med(e), 4), round(np.nanmean(abs(e) > .05), 3))
            if k == 'ws':
                continue
            open(f'{d}/pl.txt', 'w').write('abc p1\none p1 rural\n'); make_ruler(root, f'{d}/{k}', 'none', f'{d}/pl.txt', f'{d}/{k}.json')
        # a wall with a doorway, seen through sparse points
        for mm in (10, 30, 50):
            S = [((-3, -1.3, -1), (3, 1.25, 8), 90), ((-3, -1.3, 2), (-.45, 1.25, 2.5), 150), ((.45, -1.3, 2), (3, 1.25, 2.5), 150), ((-.45, -1.3, 2), (.45, -.8, 2.5), 150)]; r = photo_row(); P = sprinkle(S, mm, G); b = np.zeros(len(P), bool); g, at, q = cells(P, b, r); x = np.log(true_at(r, S, I, np.zeros(3), g)/g[0]); k = front(P, r, True)[3]; s = cells(P[k], b[k], r)[0]; y = np.log(true_at(r, S, I, np.zeros(3), s)/s[0]); noise = .1*G.standard_normal((400, *x.shape))
            e, a, a2 = med([med(x+n) for n in noise]), med(np.log(s[0]/g[0])), pull(np.log(s[0]/g[0])[np.isfinite(g[0])]); say(f'doorway, points {mm} mm apart', abs(1000*np.median(spacing(P, at, r))/mm-1) < .25 and a == 0 and abs(e-a2) < .01 and np.nanmean(y < -.05) <= np.nanmean(x < -.05), f'measured {1000*np.median(spacing(P, at, r)):.0f} mm; cells that show the room behind the wall {np.nanmean(x < -.05):.3f}, after the strict filter {np.nanmean(y < -.05):.3f}; real size error {e:+.4f}; (a) as written {a:+.4f}; a2 {a2:+.4f}')
        # a moving truck, laser 12 ms before the photo, a hall 12 m ahead
        S = [((-60, -30, 0), (200, 30, 25), 90), ((17, -30, 0), (20, 30, 12), 160)]
        for rate in (0., .2):
            r = put_street(d, G, 'hall', S, rate=rate); o = []
            for mv in (True, False):
                g = cells(*points(r, d, 'side', mv), r)[0]; e = np.log(g[0]/true_at(r, S, *r['true'], g)); h = g[2]*1. < (r['wh'][1]/2); o += [med(e[h]), med(e[~h & np.isfinite(e)])]
            say(f'truck at 25 m/s, turning {rate} rad/s: hall, road, corrected | not corrected', max(abs(o[0]), abs(o[1])) < .001 and abs(o[2]) > .01, *np.round(o, 4))
        # a cloud shifted by a known amount
        G = np.random.default_rng(3)
        for kind in ('street', 'room'):
            E = []
            for n in range(3 if kind == 'street' else 2):
                S = street(G) if kind == 'street' else room(G)
                if kind == 'street':
                    r = put_street(d, G, 'x', S); P, b = points(r, d); M, c = r['true']; c2 = cells(*points(r, d, 'roof'), r)[0]; E.append((9, med(change(P, r, c2)), 0, 0, 0, 0))
                else:
                    r, M, c = photo_row(), I, np.zeros(3); P = sprinkle(S, 10, G); P = P[P[:, 2] > .2]; b = np.zeros(len(P), bool)
                img = see(r, S, M, c)[1]
                for w, a, t in ((0, [0, 0, 0], [0, 0, 0]), (1, [.3, -.15, .1], [.04, -.03, .08] if kind == 'street' else [.02, -.015, .02])):
                    Q = Rotation.from_euler('xyz', a, degrees=True).apply(P)+t; g = cells(Q, b, r)[0]; x, V, _ = fit(Q, r, img); f, h = (change(Q, r, cells(A, b, r)[0]) for A in (moved(Q, x, V), P)); E.append((w, med(f), med(h), med(np.log(cells(P, b, r)[0][0]/g[0])), med(abs(h)), med(abs(f-h))))
            E = np.array(E); z, m = E[E[:, 0] == 0], E[E[:, 0] == 1]; rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
            say(f'{kind}: no shift: (b) says, rms', rms(z[:, 1]) < .005, round(rms(z[:, 1]), 4)); say(f'{kind}: known shift and turn: real change, (b) says, rms of the difference', rms(m[:, 1]-m[:, 2]) < .008 and m[:, 5].mean() < m[:, 4].mean()/2, *np.round([rms(m[:, 2]), rms(m[:, 1]), rms(m[:, 1]-m[:, 2])], 4), '| size of the change in a typical cell, before and after the fit', *np.round(m[:, 4:].mean(0), 4), '| each photo: (b), real, and the real one if cells are compared and not pixels', np.round(m[:, 1:4], 4).tolist())
            if kind == 'street':
                say('street: (c) without any error', abs(E[E[:, 0] == 9, 1]).max() < .002, np.round(E[E[:, 0] == 9, 1], 4))
        # two large cars drive on by .4 m between laser and photo; the mask covers them in both places
        E = []; G = np.random.default_rng(5); car = [((9, -2, 0), (13, 0, 1.8), 210), ((9, 2, 0), (13, 7, 2.5), 30)]; go = [((9, -1.6, 0), (13, .4, 1.8), 210), ((9, 2.4, 0), (13, 7.4, 2.5), 30)]
        for n in range(2):
            S = street(G); r = put_street(d, G, 'car', S+car); P, b = points(r, d); img = see(r, S+go, *r['true'])[1]; z = see(r, S, *r['true'])[0]; hide = np.where(np.any([abs(see(r, S+x, *r['true'])[0]-z) > .01 for x in (car, go)], 0), 0, 255).astype(np.uint8)
            for m in (None, hide):
                x, V, k = fit(P, r, img, m); E.append((k, np.nan if x is None else med(change(P, r, cells(moved(P, x, V), b, r, m)[0]))))
        E = np.array(E); say('street, two large cars moved .4 m, no other error: (b) says without a mask | with it', np.sqrt(np.mean(E[1::2, 1]**2)) < np.sqrt(np.mean(E[::2, 1]**2))/2, np.round(E[::2, 1], 4), np.round(E[1::2, 1], 4), 'outline points', E[::2, 0], E[1::2, 0])
        # one laser 2% too long: (c) must say 2%
        S = street(G); r = put_street(d, G, 'long', S); f = f"{d}/{r['side'][0]['file']}"; p, t = pcd(f); put_pcd(f, p*1.02, t); x = change(points(r, d)[0], r, cells(*points(r, d, 'roof'), r)[0]); say('street: side laser 2% too long, (c) says', abs(med(x)+np.log(1.02)) < .002, round(med(x), 4))
    # the rules of section 5, with made-up parts: 40 cells in each distance band of each photo
    z = np.repeat([3., 7, 15, 30, 60], 40); W = {f's{i}': (f'p{i}', 'rural') for i in range(26)}; N = list(W)
    def world(change=lambda b, c, i: None, more={}):
        w = {**W, **more}; L = []
        for i, k in enumerate(w):
            q, y = (np.repeat(.01*G.standard_normal(1), 200) for _ in range(2)); change(q, y, i); L.append(dict(a=(np.where(np.arange(200) % 50 == 0, np.nan, 0.), z), b=(q, z), c=(y, z)))
        return verdict(L, list(w), w, 'trucks', {k: 10. for k in w})[0]
    def put(x, v, m=slice(None)):
        x[m] = v
    o = world(); t = o['whole']; say('26 places: bound 2 over the value, total, place (1.30, 1.33 in the plan); the larger bound counts; nothing cut or stopped', all(abs(t[k]['bounds'][1]/t[k]['value']-f) < .01 and t[k]['tau'] == max(t[k]['bounds']) for k, f in (('total', 1.30), ('place', 1.334))) and not o['no_run'] and not o['slots']['bands_cut'], t['total'], t['place'])
    more = {f't{i}': ('p0', 'rural') for i in range(70)}; o = world(lambda b, c, i: (put(b, .02 if i in (0, *range(26, 96)) else 0), put(c, 0)), more); say('71 scenes at one place count once: b is .02 there and 0 at 25 others, rms', abs(o['whole']['rms']['b']-.02/26**.5) < 1e-4 and o['whole']['n'] == 26, o['whole']['rms']['b'])
    o = world(lambda b, c, i: put(c, np.nan) if i < 7 else None); say('7 of 26 places without (c): n, no run', o['whole']['n'] == 19 and len(o['no_run']) > 0 and len(o['places_without_a_value']) == 7, o['whole']['n'], o['no_run'])
    o = world(lambda b, c, i: (put(b, np.nan, z == 3) if i < 17 else None, put(b, .06*(-1)**i, z == 7), put(c, .5, z == 60))); say('bands: 9 places in 2-5, tau_place too large in 5-10, (c) wrong only at 60 m; cut', o['slots']['bands_cut'] == ['2-5', '5-10'] and o['bands']['40-80']['rms']['c'] == o['bands']['20-40']['rms']['c'], o['slots']['bands_cut'])
    o = world(lambda b, c, i: (put(b, 0, z == 3), put(c, 0, z == 3)) if i < 26 else None); say('a band whose bound cannot be read is cut; the same change at all 26 places gives no tau_place, not a tiny one', o['slots']['bands_cut'] == ['2-5'] and all(tau(np.full((26, 1), x), range(26))['place']['tau'] is None for x in (.0032, .0674, .0123)), o['bands']['2-5']['place'])
    o = world(lambda b, c, i: put(b, .5) if i > 25 else None, {f'm{i}': (f'm{i}', 'motorway') for i in range(30)}); say('30 motorway places with .5 stay out of tau', o['slots']['tau_total'] < .03 and o['motorway']['places']['b'] == 30, o['slots'], o['motorway']['rms'])
    o = world(lambda b, c, i: put(b, .03)); say('b = .03 everywhere: tau_place small, tau_total stops the run', o['slots']['tau_place'] < .02 and len(o['no_run']) == 1, o['slots'], o['no_run'])
    # the three faults found by the reviewer, answers worked out by hand: (value, metres, cells) per part, 26 places
    rows = lambda t: tuple(np.repeat([float(r[k]) for r in t], [r[2] for r in t]) for k in (0, 1)); one = lambda n, m=30: values([dict(a=rows([(np.nan, 7, n), (0, 7, m-n)]))], ['s'], [(5, 10)])[0, 1]; rule = lambda f: verdict([dict(zip('abc', map(rows, f(i, (-1)**i)))) for i in range(26)], N, W, 'trucks', {})[0]
    x = [one(10), one(11), one(15), one(0, 19)]; say('(a) of a photo with 30 truth cells, 10, 11 and 15 emptied: .0674, .0805, no limit; with 19 truth cells no value', np.allclose(x[:2], [-.06745, -.08046], atol=1e-5) and np.isinf(x[2]) and np.isnan(x[3]), *np.round(x, 4))
    hole = lambda n: rule(lambda i, s: ([(np.nan, 7, n(i)), (0, 7, 32-n(i)), (0, 15, 40)], [(.002*s, 7, 40), (.002*s, 15, 40)], [(0, 7, 40), (0, 15, 40)])); o, t = hole(lambda i: 14*(i < 14)), hole(lambda i: 16*(i == 3)); say('5-10 m: 14 of 32 cells emptied at 14 of 26 places, (a) .0896, cut; half emptied at one place: no limit, cut and named', abs(o['bands']['5-10']['rms']['a']-.08957) < 1e-5 and all('5-10' in q['slots']['bands_cut'] and '10-20' not in q['slots']['bands_cut'] for q in (o, t)) and t['bands']['5-10']['total']['tau'] is None and t['bands']['5-10']['scenes_half_changed'] == ['s3'], o['bands']['5-10']['rms']['a'], t['largest_places'][0])
    far = lambda *c: rule(lambda i, s: ([(0, 7, 120), (0, 30, 120), (0, 60, 300)], [(.002*s, 7, 120), (.002*s, 30, 120), (.002*s, 60, 300)], c)); x = [far((0, 7, 120), (.03, 30, 60)), far((.03, 7, 120), (0, 30, 60)), far((0, 7, 120))]; say('300 of 540 truth cells beyond 40 m, (c) .03 at 20-40 m only | at 5-10 m only: tau_total .0391, no run; no (c) at 20-40 m: no place counts', all(abs(o['whole']['total']['tau']-1.300231*(.03**2+.002**2)**.5) < 1e-6 and len(o['no_run']) == 1 for o in x[:2]) and x[2]['whole']['n'] == 0, *[o['no_run'] for o in x])
    x = [rule(lambda i, s: ([(0, 15, 100)], [(v*s, 15, 100)], [(0, 15, 100)])) for v in (.0192, .01926, .02251)]; say('no rounding: tau_total .02496 runs, .02504 does not; tau_place .03003 is cut', not x[0]['no_run'] and len(x[1]['no_run']) == 1 and '10-20' not in x[1]['slots']['bands_cut'] and '10-20' in x[2]['slots']['bands_cut'], x[0]['slots']['tau_total'], x[1]['slots']['tau_total'], x[2]['bands']['10-20']['place']['tau'])
    h = []
    for _ in range(100):
        A = np.stack([.01+.012*G.standard_normal(26), .008*G.standard_normal(26)], 1); t = tau(A, range(26)); h.append((t['total']['tau'] >= np.sqrt(.01**2+.012**2+.008**2), t['place']['tau'] >= np.sqrt(.012**2+.008**2)))
    say('26 places: how often tau is above the real total, place', min(np.mean(h, 0)) > .9, *np.mean(h, 0))
    print('failed:', bad or 'none'); return len(bad)


def main(argc, *argv):
    cv2.setNumThreads(1); m = argv[1] if argc > 1 else ''; run = dict(cut=make_cuts, truth=make_truth, ruler=make_ruler, selftest=selftest).get(m)
    if not run:
        print(__doc__); return 2
    return run(*argv[2:]) or 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
