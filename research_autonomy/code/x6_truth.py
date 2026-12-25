"""Claim 1, sections 4 and 5: photo cuts, laser truth on the 48 x 36 grid with the see-through rule, and the three parts of the ruler's error per cell. No depth model runs here.
Choices and file format assumptions: experiments/X6_claim1/NOTES_truth.md. Rulings: PROTOCOL.md there, RULER_READINGS_FINAL.md (D84), PHOTO_SIZES_FINAL.md (D85), D66, D69.

usage: python x6_truth.py cut wanderland|straight|wide_wanderland <root> <names.txt> <work dir>      one scene name per line
       python x6_truth.py cut trucks|wide_trucks <root> <names.txt> <work dir> <meta dir>            one "scene name [sample token]" per line
       python x6_truth.py truth <root> <work dir> <mask dir> [places.csv|json|jsonl] [jobs=1]              after x6_masks.py; places = list of scenes with their place or group, for the counts only
       python x6_truth.py dry <root> <work dir> <mask dir> <drawings dir>                            the four dry-run scenes and no other, after cut and x6_masks.py
       python x6_truth.py selftest [part ...]                                                        made-up data; without a part all parts run side by side
       python x6_truth.py ruler                                                                      refuses (D66): the ruler error comes from x6_tau.py alone
cut: wanderland = 65 degrees from the raw fisheye photos (they carry the marks); straight = the same cut from the makers' straightened photos; wide_* = the straightened photo, or the published truck photo, not cut. One work dir per kind.
Work dir: photos.jsonl and <id>.png from cut; truth.jsonl and <id>.npz from truth (d = depth along the axis in metres or nan, u, v = pixel to read the prediction at, seen = 1 where the strict filter picks another point or none; 36 x 48).
missing_cut.csv, missing_truth.csv: files that hold a data fault of section 5, with the reason in its words. Any other error stops the script."""
import contextlib
import csv
import functools
import glob
import hashlib
import io
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
from scipy.ndimage import minimum_filter
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
from scipy.stats import norm

GX, GY, HALF = 48, 36, np.tan(np.radians(32.5))
BANDS = {'wanderland': (.5, 1, 2, 4, 8, 16, 30), 'trucks': (2, 5, 10, 20, 40, 80)}       # first and last = the plan's range
SIDE = {'CAMERA_LEFT_FRONT': 'LIDAR_LEFT', 'CAMERA_RIGHT_FRONT': 'LIDAR_RIGHT'}
ROOF = ('LIDAR_TOP_FRONT', 'LIDAR_TOP_LEFT', 'LIDAR_TOP_RIGHT')
MIDROW_US = 0                                  # photo time stamp to the photo's middle row; not documented, taken as 0
DEAD, MARGIN, GAPLESS_US = .3, .5, 50000       # laser returns nearer than this are no returns; border around the truck's sensors; largest hole in the poses
STEP = np.r_[[.05]*3, [np.radians(.2)]*3, 1.]  # fit units: 5 cm, .2 degrees, 10 ms
PULL, BANDMIN = .005, 20
QUARTER = (380, 285)                           # 65-degree cut of a Wanderland photo stored at quarter size
KINDS = {'wanderland': 'wanderland', 'straight': 'wanderland', 'wide_wanderland': 'wanderland', 'trucks': 'trucks', 'wide_trucks': 'trucks'}; PHOTOS = {'wanderland': 3, 'trucks': 2}       # kind of cut -> set; photos per scene
GROUPS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../experiments/X6_claim1/groups')
REASONS = {'file': 'a file cannot be read', 'poses': 'the poses do not cover the laser sweep or have a hole over 50 ms', 'key frame': 'there is not exactly one key frame', 'cut': 'the 65-degree cut leaves the photo',
           'shape': "the photo's shape differs from the maker's table", 'table': "the maker's tables hold no pose or lens for the photo"}       # the closed list of section 5


# ---- files ----
class DataFault(Exception):
    """A fault of the data that section 5 allows as a reason for a missing scene. Everything else is a crash."""
    def __init__(self, why, photo, file, more=''):
        super().__init__(f"{photo}: {REASONS[why]}: {file}{more and f' ({more})'}"); self.why, self.photo, self.file, self.more = why, photo, file, more

    def __reduce__(self):
        return DataFault, (self.why, self.photo, self.file, self.more)

    def row(self, kind, scene):
        return dict(set=kind, scene=scene, file=self.file, reason=REASONS[self.why], message=str(self), photo=self.photo)


def stop(ok, why):
    if not ok:
        raise SystemExit('STOP: '+why)


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def read(photo, root, file, f):
    """f(path of the file); a file that is not there, is cut off or does not hold what its header says is a data fault. The message holds no folder names."""
    try:
        return f(f'{root}/{file}')
    except (OSError, EOFError, ValueError, IndexError) as x:
        raise DataFault('file', photo, file, f'{type(x).__name__}: {x.strerror if isinstance(x, OSError) and x.strerror else str(x).replace(str(root), "")[:150]}')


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


def short(have, want):
    if have != want:
        raise ValueError(f'{have} of {want} bytes')


def pcd(path):
    """Points in the laser's frame (n, 3) and their time stamps in microseconds."""
    b = open(path, 'rb').read(); h, i = {}, 0
    while 'DATA' not in h:
        j = b.index(b'\n', i); w = b[i:j].decode().split(); i = j+1; h.update({w[0]: w[1:]} if w else {})
    n = int(h['POINTS'][0]); T = [f'<{t.lower()}{s}' for t, s in zip(h['TYPE'], h['SIZE'])]; assert set(h.get('COUNT', ['1'])) == {'1'}, path
    if h['DATA'][0] == 'binary_compressed':
        c, full = map(int, np.frombuffer(b, '<u4', 2, i)); b = b[i+8:i+8+c]; short(len(b), c); b = lzf(b); short(len(b), full); at = np.cumsum([0]+[n*int(s) for s in h['SIZE']]); a = {f: np.frombuffer(b, t, n, k) for f, t, k in zip(h['FIELDS'], T, at)}
    else:
        assert h['DATA'][0] == 'binary', path; a = np.frombuffer(b, list(zip(h['FIELDS'], T)), n, i)
    return np.stack([a[k].astype(float) for k in 'xyz'], 1), a['timestamp'].astype(float)


@functools.lru_cache(1)
def ply(path):
    with open(path, 'rb') as f:
        L = []
        while not L or L[-1] != ['end_header']:
            x = f.readline(); L.append(x.decode().split())
            if not x:
                raise ValueError('the header is cut off')
        at = f.tell()
    assert ['format', 'binary_little_endian', '1.0'] in L, path; n = next(int(w[2]) for w in L if w[:2] == ['element', 'vertex']); i = next(k for k, w in enumerate(L) if w[:2] == ['element', 'vertex'])+1; T = []
    while L[i][0] == 'property':
        T.append((L[i][2], {'float': '<f4', 'float32': '<f4', 'double': '<f8', 'float64': '<f8', 'uchar': 'u1', 'uint8': 'u1', 'int': '<i4', 'uint': '<u4', 'short': '<i2', 'ushort': '<u2'}[L[i][1]])); i += 1
    short(min(os.path.getsize(path), at+n*np.dtype(T).itemsize), at+n*np.dtype(T).itemsize); a = np.memmap(path, T, 'r', at, (n,)); return np.stack([a[k] for k in 'xyz'], 1).astype(np.float32)


def colmap(path):
    """images.bin -> {photo stem: (R, t)}, world to camera."""
    b = open(path, 'rb').read(); o, i = {}, 8
    for _ in range(int(np.frombuffer(b, '<u8', 1)[0])):
        q = np.frombuffer(b, '<f8', 7, i+4); j = b.index(b'\0', i+64); o[os.path.splitext(b[i+64:j].decode().replace('/', '_'))[0]] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix(), q[4:]; i = j+9+24*int(np.frombuffer(b, '<u8', 1, j+1)[0])
    short(len(b), i); return o


def photo(path):
    """A colour photo as stored, not turned. OpenCV fills the rest of a cut-off file with grey, so the end mark of the file is asked too."""
    b = open(path, 'rb').read(); g = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) if b else None
    if g is None or not (b'\xff\xd9' in b[-4096:] if b[:2] == b'\xff\xd8' else b'IEND' in b[-4096:]):
        raise ValueError('no whole photo')
    return g


def tables(meta, name):
    return [r for p in sorted(glob.glob(f'{meta}/**/{name}.json', recursive=True)) for r in json.load(open(p))]


def rows_of(path):
    return [json.loads(x) for x in open(path)]


# ---- cut ----
def cut(img, K, D, fish, who='', file='', half=HALF):
    """65-degree 4:3 cut around the camera axis, at the raw photo's own scale on the axis. Returns the cut, its K, and the largest stretch of a raw pixel."""
    h, w = img.shape[:2]; f = min(K[0, 0], K[1, 1]); W = 4*round(f*half/2); H = W*3//4; C = np.array([[f, 0, (W-1)/2], [0, f, (H-1)/2], [0, 0, 1.]])
    if not fish and K[0, 0] == K[1, 1] and not np.any(D):       # nothing to straighten: whole pixels are copied
        C[:2, 2] = K[:2, 2]-np.round(K[:2, 2]-C[:2, 2])
    x, y = (cv2.fisheye if fish else cv2).initUndistortRectifyMap(K, np.array(D, float), np.eye(3), C, (W, H), cv2.CV_32FC1)
    if not (x.min() > -.5 and y.min() > -.5 and x.max() < w-.5 and y.max() < h-.5):
        raise DataFault('cut', who, file)
    return cv2.remap(img, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), C, float(1/np.hypot(np.diff(x, axis=1), np.diff(y, axis=1)).min())


def list_wanderland(root, names, straight, lost):
    """Photo rows, lens and the lens table's photo size. A photo or scene with a data fault goes to the list `lost`."""
    for s in names:
        p = glob.glob(f'{root}/**/{s}/transforms.json', recursive=True); assert len(p) < 2, f'{s}: {len(p)} folders'; d = os.path.relpath(os.path.dirname(p[0]), root) if p else s
        try:
            T = read(s, root, f'{d}/transforms.json', lambda x: json.load(open(x))); read(s, root, f'{d}/raw_pcd.ply', os.stat); pose = read(s, root, f'{d}/sparse/0/images.bin', colmap)
        except DataFault as x:
            lost.append(x.row('wanderland', s)); continue
        cam = {os.path.splitext(f['file_path'].replace('\\', '/').replace('/', '_'))[0]: {**T, **f} for f in T['frames']}; J = sorted(glob.glob(f'{root}/{d}/images/*.png') or glob.glob(f'{root}/{d}/*.png')) if straight else sorted(glob.glob(f'{root}/{d}/fisheye/*.jpg')); assert len(J) <= 3, f'{s}: {len(J)} photos, not 3'
        k = [os.path.splitext(os.path.basename(j))[0] for j in J]; kind = 'images/*.png' if straight else 'fisheye/*.jpg'; L = [x.row('wanderland', s) for x in [DataFault('file', s, f'{d}/{kind}', f'{len(J)} of 3 photos')]*(len(J) < 3)]; lost += L
        for j, k in zip(J, k):
            c = dict(w=800, h=800, fl_x=400, fl_y=400, cx=400, cy=400, k1=0, k2=0, k3=0, k4=0) if straight else cam.get(k, {}); no = [x for x, bad in (('transforms.json', not {'w', 'h', 'fl_x', 'fl_y', 'cx', 'cy', 'k1', 'k2', 'k3', 'k4'} <= c.keys()), ('sparse/0/images.bin', k not in pose)) if bad]
            if no:
                lost.append(DataFault('table', f'{s}__{k}', f'{d}/{no[0]}').row('wanderland', s)); continue
            R, t = pose[k]; yield dict(id=f'{s}__{k}', set='wanderland', scene=s, raw=os.path.relpath(j, root), cloud=f'{d}/raw_pcd.ply', R=R.tolist(), t=t.tolist(), lean=float(np.degrees(np.arccos(np.clip(-R[1, 1], -1, 1))))), \
                np.array([[c['fl_x'], 0, c['cx']], [0, c['fl_y'], c['cy']], [0, 0, 1.]]), [c['k1'], c['k2'], c['k3'], c['k4']], (c['w'], c['h'])


def list_trucks(root, names, meta, lost):
    want = dict((n.split()+[None])[:2] for n in names); sc = {r['token']: r['name'] for r in tables(meta, 'scene') if r['name'] in want}; assert len(sc) == len(want), 'scene names not found'
    sm = {r['token']: sc[r['scene_token']] for r in tables(meta, 'sample') if r['scene_token'] in sc}; ch = {r['token']: r['channel'] for r in tables(meta, 'sensor')}; cal = {r['token']: r for r in tables(meta, 'calibrated_sensor')}; by = {s: {} for s in want}; odd = [s for s, k in want.items() if k and sm.get(k) != s]; assert not odd, f'the second word of these lines is no sample token of the scene: {odd}'
    for r in tables(meta, 'sample_data'):
        if r['is_key_frame'] and r['sample_token'] in sm:
            by[sm[r['sample_token']]].setdefault(r['sample_token'], {})[ch.get(cal.get(r['calibrated_sensor_token'], {}).get('sensor_token'), r['filename'])] = r       # without a lens entry the file name stands here
    P = {r['timestamp']: r['translation']+r['rotation'] for r in tables(meta, 'ego_pose')}; T = np.array(sorted(P)); fit = lambda r: dict(file=r['filename'], q=cal[r['calibrated_sensor_token']]['rotation'], t=cal[r['calibrated_sensor_token']]['translation'])
    for s, tok in want.items():
        S = [k for k, v in by[s].items() if k == tok or tok is None and all(c in v and os.path.exists(f"{root}/{v[c]['filename']}") for c in SIDE)]
        if len(S) != 1:
            lost.append(DataFault('key frame', s, 'sample.json', f'{len(S)} key frames'+(' with both front photos on disk' if tok is None else '')).row('trucks', s)); continue
        v = by[s][S[0]]; body = np.array([cal[r['calibrated_sensor_token']]['translation'] for r in v.values() if r['calibrated_sensor_token'] in cal])
        for c in SIDE:
            no = [x for x in (c, SIDE[c], *ROOF) if x not in v]
            if no:
                lost.append(DataFault('table', f'{s}__{c}', 'calibrated_sensor.json', f'no entry for {no[0]}').row('trucks', s)); continue
            t0 = v[c]['timestamp']+MIDROW_US; a, b = np.searchsorted(T, (t0-250000, t0+250000)); K = np.array(cal[v[c]['calibrated_sensor_token']]['camera_intrinsic'], float)
            if b-a < 2 or K.shape != (3, 3):
                lost.append(DataFault('table', f'{s}__{c}', 'ego_pose.json' if b-a < 2 else 'calibrated_sensor.json').row('trucks', s)); continue
            yield dict(id=f'{s}__{c}', set='trucks', scene=s, channel=c, sample=S[0], raw=v[c]['filename'], t=int(t0), cam=fit(v[c]), side=[fit(v[SIDE[c]])], roof=[fit(v[l]) for l in ROOF], poses=[[int(x-t0)]+P[int(x)] for x in T[a:b]], body=[body.min(0).tolist(), body.max(0).tolist()]), \
                K, [0., 0, 0, 0], (v[c]['width'], v[c]['height'])


def put(path, text):
    """Whole or not at all."""
    with open(path+'.part', 'w') as f:
        f.write(text)
    os.replace(path+'.part', path)


def missing(path, L):
    """The data faults of a step, in the columns of groups/ruler_missing.csv and one more, the photo."""
    f = io.StringIO(); w = csv.DictWriter(f, ('set', 'scene', 'file', 'reason', 'message', 'photo'), lineterminator='\n'); w.writeheader(); w.writerows(L); put(path, f.getvalue()); [print('missing:', x['message']) for x in L]


def make_cuts(kind, root, names, work, *meta):
    """Prints counts and data faults only."""
    stop(kind in KINDS, f'unknown kind {kind}'); os.makedirs(work, exist_ok=True); N = [x.strip() for x in open(names) if x.strip()]; O, lost = [], []; wide = kind[:4] == 'wide'; assert len(set(x.split()[0] for x in N)) == len(N), 'a scene is named twice'
    for r, K, D, wh in list_trucks(root, N, *meta, lost) if KINDS[kind] == 'trucks' else list_wanderland(root, N, kind != 'wanderland', lost):
        try:
            img = read(r['id'], root, r['raw'], photo); s = img.shape[1]/wh[0]
            if abs(img.shape[0]/wh[1]-s) >= .01:
                raise DataFault('shape', r['id'], r['raw'], f'{img.shape[1]} x {img.shape[0]}, table {wh[0]} x {wh[1]}')
            K = np.diag([s, s, 1.])@K; K[:2, 2] += (s-1)/2       # centre s*(c+.5)-.5; nothing changes at s = 1
            c, C, grow = (img, K, 1.) if wide else cut(img, K, D, kind == 'wanderland', r['id'], r['raw'])
        except DataFault as x:
            lost.append(x.row(r['set'], r['scene'])); continue
        assert cv2.imwrite(f"{work}/{r['id']}.png", c), 'the cut was not written'; O.append(dict(r, kind=kind, K=C.tolist(), wh=[c.shape[1], c.shape[0]], raw_wh=[img.shape[1], img.shape[0]], stored=s, stretch=round(grow, 3)))
    put(f'{work}/photos.jsonl', ''.join(json.dumps(r)+'\n' for r in O)); size = [f"{a} x {b}" for a, b in (r['wh'] for r in O)]; print(kind, 'photos', len(O), 'scenes', len({r['scene'] for r in O}), 'of', len(N), '| sizes', {k: size.count(k) for k in sorted(set(size))}); missing(f'{work}/missing_cut.csv', lost)


# ---- truth ----
def ego(poses, t, who='', file='ego_pose.json'):
    """Truck pose at times t (microseconds from the photo's middle row), between its neighbours in time."""
    P = np.array(poses, float)
    if not (P[0, 0] <= np.min(t) and np.max(t) <= P[-1, 0] and np.diff(P[:, 0]).max() <= GAPLESS_US):
        raise DataFault('poses', who, file)
    return Slerp(P[:, 0], Rotation.from_quat(P[:, [5, 6, 7, 4]]))(t), np.stack([np.interp(t, P[:, 0], P[:, k]-P[len(P)//2, k]) for k in (1, 2, 3)], -1)


def points(r, root, which='side', move=True):
    """Laser points in the camera's frame at the time of the photo's middle row, and which of them lie on the truck."""
    if r['set'] == 'wanderland':
        P = read(r['id'], root, r['cloud'], ply)@np.array(r['R'], np.float32).T+np.array(r['t'], np.float32); P = P[P[:, 2] > 0]; return P, np.zeros(len(P), bool)
    O, B = [], []; R0, T0 = ego(r['poses'], 0., r['id'])
    for l in r[which]:
        p, t = read(r['id'], root, l['file'], pcd); k = np.isfinite(p).all(1) & (np.linalg.norm(p, axis=1) > DEAD); p = Rotation.from_quat(np.array(l['q'])[[1, 2, 3, 0]]).apply(p[k])+l['t']; t = t[k]-r['t']
        B.append(((p > np.array(r['body'][0])-MARGIN) & (p < np.array(r['body'][1])+MARGIN)).all(1)); assert len(t), l['file']; R, T = ego(r['poses'], t if move else np.zeros(len(t)), r['id'], l['file']); O.append(R0.inv().apply(R.apply(p)+T-T0))
    return Rotation.from_quat(np.array(r['cam']['q'])[[1, 2, 3, 0]]).inv().apply(np.concatenate(O)-r['cam']['t']), np.concatenate(B)


def view(P, r, m=(0, 0)):
    """Points inside the cut (or up to m pixels beside it, across and down): their numbers, pixels and grid cells."""
    K, (W, H) = np.array(r['K']), r['wh']; k = np.flatnonzero(P[:, 2] > .01); z = P[k, 2]; u = K[0, 0]*P[k, 0]/z+K[0, 2]; v = K[1, 1]*P[k, 1]/z+K[1, 2]
    s = (u >= -.5-m[0]) & (u < W-.5+m[0]) & (v >= -.5-m[1]) & (v < H-.5+m[1]); k, u, v = k[s], u[s], v[s]; return k, u, v, np.minimum(((v+.5)*GY/H).astype(int), GY-1)*GX+np.minimum(((u+.5)*GX/W).astype(int), GX-1)


def nearest(z, c):
    o = np.lexsort((z, c)); return o[np.r_[True, np.diff(c[o]) > 0]] if len(o) else o


def cells(P, bad, r, mask=None):
    """The nearest point of each cell is taken first; if it is out of range, on the truck or masked, the cell has no truth. The upper edge of the range belongs to no band. The range is asked of the distance as it is stored (float32), so that nothing is stored as 80.0."""
    k, u, v, c = view(P, r); z = P[k, 2]; i = nearest(z, c); z, u, v, c, b = z[i].astype(np.float32), u[i], v[i], c[i], bad[k[i]]; lo, hi = BANDS[r['set']][0], BANDS[r['set']][-1]
    m = np.zeros(len(z), bool) if mask is None else mask[np.round(v).astype(int), np.round(u).astype(int)] == 0; ok = (z >= lo) & (z < hi) & ~b & ~m
    G = np.full((3, GY*GX), np.nan, np.float32); G[:, c[ok]] = z[ok], u[ok], v[ok]; n = GX*GY
    return G.reshape(3, GY, GX), k[i[ok]], dict(cover=round(ok.sum()/n, 4), empty=round(1-len(z)/n, 4), near=round((z < lo).mean() if len(z) else 0, 4), truck=round(b.sum()/n, 4), masked=round(m.sum()/n, 4))


def unclear(d, s, edges):
    """Section 4, see-through. d = truth over the full range, s = the same grid after the strict filter. Returns the cells that lose their truth and the names of what is lost."""
    true = np.isfinite(d); ch = true & ~(s == d); half = lambda m: bool(m.any() and 2*(ch & m).sum() >= m.sum())
    if half(true):
        return true, ['photo']
    B = [(f'{a:g}-{b:g}', true & (d >= a) & (d < b)) for a, b in zip(edges, edges[1:])]; L = [(k, m) for k, m in B if half(m)]
    return np.any([m for _, m in L], 0) if L else np.zeros(d.shape, bool), [k for k, _ in L]


def spacing(P, at, r):
    """Distance between neighbouring points on the surface at the truth points: from the circle that holds the 12 nearest; right for even and for random clouds."""
    return cKDTree(P[view(P, r)[0]]).query(P[at], 13)[0][:, -1]*np.sqrt(np.pi/12)


@functools.lru_cache(4)
def mask_lines(d):
    stop(os.path.exists(f'{d}/masks.jsonl') and os.path.exists(f'{d}/detector.json'), 'no masks.jsonl and detector.json in the mask folder; without masks nothing is measured'); D = sha(f'{d}/detector.json'); L = {q['id']: q for q in rows_of(f'{d}/masks.jsonl')}
    stop({q['detector'] for q in L.values()} == {D}, 'the masks were made by another detector than detector.json names'); return L, D


def read_mask(r, d, work, fit=False):
    """0 = leave out. The truth mask (on foot people and vehicles, on trucks cabin and trailer), or with fit=True the mask for the fit of (b), which holds people and vehicles in both sets. Hashes are asked: mask and cut must be the ones that x6_masks.py wrote and read."""
    if d == 'none':                            # made-up scenes only
        return None
    L, _ = mask_lines(d); n = r['id']+('.fit' if fit else ''); q = L.get(r['id']); stop(q and os.path.exists(f'{d}/{n}.png'), f'{n}: no mask'); stop(sha(f'{d}/{n}.png') == q['fit_sha256' if fit else 'mask_sha256'] and sha(f"{work}/{r['id']}.png") == q['cut_sha256'], f'{n}: the mask or the cut is not the one of masks.jsonl')
    m = cv2.imread(f'{d}/{n}.png', 0); stop(m.shape == tuple(r['wh'][::-1]), f'{n}: the mask has another size than the cut'); return m


def clear(r, root, work, masks):
    """One photo's laser truth after the see-through rule; the same for scored, ruler, wide and straightened photos. The grid G (depth, pixel), the points of its cells, 1 where the strict filter picks another point or none, the grid of the strict filter, the points and which lie on the truck, the mask, notes."""
    P, bad = points(r, root); m = read_mask(r, masks, work); G, at, q = cells(P, bad, r, m); k = front(P, r, True)[3]; s = cells(P[k], bad[k], r, m)[0][0]; gone, lost = unclear(G[0], s, BANDS[r['set']])
    at = at[~gone[np.isfinite(G[0])]]; q['before'] = q['cover']; G[:, gone] = np.nan; n = int(np.isfinite(G[0]).sum()); q.update(cover=round(n/(GX*GY), 4), cells=n, see_through=lost, ok=bool(n >= .1*GX*GY)); return G, at, np.isfinite(G[0]) & ~(s == G[0]), s, P, bad, m, q


def one_scene(R, root, work, masks):
    """Truth of one scene's photos; the 50 mm rule is asked per scene, after the see-through rule."""
    O = []
    for r in R:
        q = dict(id=r['id'], set=r['set'], scene=r['scene'], kind=r['kind'], stored=r['stored'], raw_wide=r['raw_wh'][0], code=sha(__file__), mask=masks != 'none')
        if masks != 'none':
            L, D = mask_lines(masks); m = L.get(r['id'], {}); q.update(mask_sha256=m.get('mask_sha256'), fit_sha256=m.get('fit_sha256'), detector=D)
        try:
            G, at, seen, _, P, _, _, o = clear(r, root, work, masks)
        except DataFault as x:
            q.update(ok=False, cells=0, cover=0., see_through=[], lost='missing', fault=x.row(r['set'], r['scene'])); O.append(q); continue
        q.update(o); f = f"{work}/{r['id']}.npz"; np.savez_compressed(f, d=G[0], u=G[1], v=G[2], seen=seen.astype(np.uint8)); q['npz_sha256'] = sha(f); q['lost'] = '' if q['ok'] else 'see-through' if q['see_through'] and q['before'] >= .1 else '10%'
        if r['set'] == 'wanderland':
            q['mm'] = round(1000*float(np.median(spacing(P, at, r))), 1) if len(at) else None
        O.append(q)
    x = [q['mm'] for q in O if q.get('mm')]
    if x:
        x = float(np.median(x)); [q.update(scene_mm=x, **({} if x <= 50 or not q['ok'] else dict(ok=False, lost='50 mm'))) for q in O]
    return O


def places(path):
    """(set, scene) -> (use, place), from ruler_places.csv, the photo table of x6_table.py (jsonl), or the committed lists of scored scenes: wanderland_scored166.json (scene_id, group60) and truck_scored.json (scene, area)."""
    if path.endswith('.json'):
        return {('trucks', q['scene']) if 'scene' in q else ('wanderland', q['scene_id']): ('scored, motorway' if q.get('area') == 'highway' else 'scored', str(q.get('group60') or q['scene'])) for q in json.load(open(path))}
    if path.endswith('.jsonl'):
        return {(q['set'].lower().replace('truckscenes', 'trucks'), q['scene']): ('scored, motorway' if q['motorway'] else 'scored', str(q['unit'])) for q in rows_of(path)}
    return {(q['set'].lower().replace('truckscenes', 'trucks'), q['scene']): (q.get('use') or 'scored', q.get('place') or q['unit']) for q in csv.DictReader(open(path))}


def counts(O, W=None, gone=()):
    """Counts of photos, bands, scenes and places lost, by set, and the names of lost photos. No value. gone = (set, scene) without any photo after the cut. A photo is lost to the see-through rule if it had truth in 10% of its cells before that rule."""
    W = W or {}; use = lambda q: (q['set'], q['kind'], W.get((q['set'], q['scene']), ('',))[0]); n = lambda f, X: sum(map(bool, map(f, X)))
    for g in sorted({use(q) for q in O}):
        X = [q for q in O if use(q) == g]; by = lambda k: {s: [q for q in X if k(q) == s] for s in dict.fromkeys(map(k, X))}; N = [s for s in gone if use(dict(set=s[0], scene=s[1], kind=g[1])) == g]; whole = lambda D: f"{n(lambda L: not any(q['ok'] for q in L), D.values())} of {len(D)} ({n(lambda L: not any(q['ok'] for q in L) and any(q['lost'] == 'see-through' for q in L), D.values())} with a photo lost to the see-through rule)"
        print(' '.join(x for x in g if x), f"| photos {len(X)}, with truth {n(lambda q: q['ok'], X)}, lost:", ', '.join(f"{k} {n(lambda q: q['lost'] == k, X)}" for k in ('see-through', '10%', '50 mm', 'missing')))
        print('  see-through: whole photos', n(lambda q: 'photo' in q['see_through'], X), '| bands', {f'{a:g}-{b:g}': n(lambda q: f'{a:g}-{b:g}' in q['see_through'], X) for a, b in zip(BANDS[g[0]], BANDS[g[0]][1:])}); print('  scenes without a photo left', whole({**{s: [] for _, s in N}, **by(lambda q: q['scene'])}), '| places', whole({**{W[s][1]: [] for s in N}, **by(lambda q: W[q['set'], q['scene']][1])}) if W else 'not asked')
        if g[0] == 'wanderland':
            print('  photos by stored width (with truth):', {w: f"{len(L)} ({n(lambda q: q['ok'], L)})" for w, L in sorted(by(lambda q: q['raw_wide']).items())})
        [print('  lost:', q['id'], '|', q['lost'], *(q['see_through'] if q['lost'] == 'see-through' else ())) for q in X if q['lost']]


def make_truth(root, work, masks, where=None, jobs='jobs=1'):
    if where and where[:5] == 'jobs=':
        where, jobs = None, where
    R = rows_of(f'{work}/photos.jsonl'); S = [[r for r in R if r['scene'] == s] for s in dict.fromkeys(r['scene'] for r in R)]; n = int(jobs[5:]); W = places(where) if where else None; odd = sorted({r['scene'] for r in R if W and (r['set'], r['scene']) not in W}); stop(not odd, f'not in the list of places: {odd}'); [os.remove(f) for f in glob.glob(f'{work}/truth.jsonl')]      # a run that is cut off leaves no old answer
    if n > 1:
        with ProcessPoolExecutor(n) as ex:
            O = [q for L in ex.map(functools.partial(one_scene, root=root, work=work, masks=masks), S) for q in L]
    else:
        O = [q for L in S for q in one_scene(L, root, work, masks)]
    put(f'{work}/truth.jsonl', ''.join(json.dumps(q)+'\n' for q in O)); counts(O, W, {(q['set'], q['scene']) for q in csv.DictReader(open(f'{work}/missing_cut.csv')) if not W or (q['set'], q['scene']) in W}-{(q['set'], q['scene']) for q in O}); missing(f'{work}/missing_truth.csv', [q['fault'] for q in O if 'fault' in q])


# ---- ruler ----
def front(P, r, strict=False):
    """The nearest points on a grid 16 times finer, without those seen through a surface: a point goes if points 10% nearer lie in all eight boxes of 1.5 cells around it; strict, for part (a): on its left, right, upper and lower side, three boxes each. Beside a straight edge one side is empty. Returns pixels, depths, the fine step across and the points' numbers."""
    q, p = r['wh'][0]/GX/8, r['wh'][1]/GY/8; k, u, v, _ = view(P, r, (11.9*q, 11.9*p)); z = P[k, 2]; y, x = ((v+.5)//p).astype(int)+18, ((u+.5)//q).astype(int)+18; i = nearest(z, ((v+.5)//(p/2)).astype(int)*10000+((u+.5)//(q/2)).astype(int)); x, y, z = x[i], y[i], z[i]; D = np.full((GY*8+36, GX*8+36), np.inf); np.minimum.at(D, (y, x), z)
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
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), s*r['wh'][0]/800); G = [cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)]; m = np.hypot(*G); m = m+np.quantile(m, .9)+1e-9; L[s] = [x/m for x in G]       # 1e-9: a flat photo gives 0, not nan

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
    """For each part of section 5: ln change of depth at the same pixel per cell (nan = none) and the distance there. Cells and bands that the see-through rule takes away have neither. (b) is fitted with the fit mask, all cells are read with the truth mask."""
    G, _, _, s, P, bad, mask, q = clear(r, root, work, masks); soft = read_mask(r, masks, work, True); o = dict(a=(np.log(s.astype(float)/G[0].astype(float)), G[0])); img = cv2.imread(f"{work}/{r['id']}.png"); x, V, q['steps'] = fit(P, r, img, soft)
    q['fit'] = None if x is None else (np.r_[x, np.zeros(7-len(x))]*np.r_[[50]*3, [.2]*3, 10]).round(2).tolist()       # mm right, down, ahead; degrees; ms
    for n, C in (('b', None if x is None else (moved(P, x, V), bad)), ('c', points(r, root, 'roof') if 'roof' in r else None)):
        if C is not None:
            g = cells(*C, r, mask)[0]; e = change(P, r, g); o[n] = left(e, g[0]/np.exp(e), q['see_through'])
    if r['set'] == 'wanderland':
        q['beside'] = beside(P, bad, r, G, img, mask, soft, q['see_through'])
    return o, q


def left(e, d, lost):
    """Change and distance without the lost bands."""
    gone = np.full(d.shape, 'photo' in lost); [np.logical_or(gone, (d >= a) & (d < b), out=gone) for a, b in (map(float, x.split('-')) for x in lost if x != 'photo')]; return np.where(gone, np.nan, e), np.where(gone, np.nan, d)


def beside(P, bad, r, G, img, mask, soft, lost=()):
    """Wanderland, in no bound: change of ln truth if the lens centre were s*c, and (b) once more on the cut reduced to the size of a quarter-size photo. None = not needed or no value."""
    o = {}; s = r.get('stored', 1); H = lambda x: None if np.isnan(x) else float(x)
    if s < 1:
        K = np.array(r['K'], float); K[:2, 2] += (1-s)/2; o['centre'] = H(-mid(change(P, dict(r, K=K.tolist()), G)))
    if r['wh'][0] > 1.1*QUARTER[0]:
        a, b = QUARTER[0]/r['wh'][0], QUARTER[1]/r['wh'][1]; K = np.diag([a, b, 1.])@np.array(r['K']); K[:2, 2] += np.array([a-1, b-1])/2; q = dict(r, K=K.tolist(), wh=list(QUARTER)); m, n = (None if x is None else cv2.resize(x, QUARTER, interpolation=cv2.INTER_NEAREST_EXACT) for x in (mask, soft))
        x, V, _ = fit(P, q, cv2.resize(img, QUARTER, interpolation=cv2.INTER_AREA), n)
        if x is not None:
            g = cells(moved(P, x, V), bad, q, m)[0]; e = change(P, q, g); e = left(e, g[0]/np.exp(e), lost)[0]
        o['b_quarter'] = None if x is None else H(mid(e))
    return o


def mid(x):
    x = x[~np.isnan(x)]; return np.median(x) if len(x) >= BANDMIN else np.nan


def no_ruler(*_):
    """D66: calm motorway scenes could enter the bound of the old command without a warning."""
    raise SystemExit('STOP: the ruler error comes from x6_tau.py alone (D66). This script gives it cuts, truth and cells.')


# ---- dry run ----
def edge_score(P, r, img):
    """Before any fit: how well the laser's outlines lie on photo edges of the same direction, at the given place and at the best of ten moved ones (30 cm left, right, up, down; 4 degrees both ways about each axis). None = under 50 outline points."""
    E, N = edge_points(P, r); K = np.array(r['K']); g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2*r['wh'][0]/800); G = [cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)]; m = np.hypot(*G); m = m+np.quantile(m, .9)+1e-9
    if len(E) < 50:
        return None

    def at(R, d):
        Q = R.apply(E)+d; u, v = ((K[i, i]*Q[:, i]/Q[:, 2]+K[i, 2]).astype(np.float32) for i in (0, 1)); return float(abs(sum(cv2.remap(x/m, u, v, cv2.INTER_LINEAR).ravel()*N[:, k] for k, x in enumerate(G))).mean())
    I = Rotation.identity(); return at(I, 0), max([at(I, np.eye(3)[k]*z) for k in (0, 1) for z in (-.3, .3)]+[at(Rotation.from_euler(a, z, degrees=True), 0) for a in 'xyz' for z in (-4, 4)])


def draw(P, r, img):
    """Three pictures one above the other: the photo; the laser on it, red near, blue far, thinned so that the photo stays visible; the laser's outlines on it. No numbers."""
    X, z, _, _ = front(P, r); s = max(1, round(1200/r['wh'][0])); g = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC); o, e = g.copy(), g.copy(); lo, hi = BANDS[r['set']][0], BANDS[r['set']][-1]; k = np.flatnonzero((z >= lo) & (z < hi)); k = np.random.default_rng(0).permutation(k)[:20000]; X, z = X[k], z[k]; K = np.array(r['K'])
    dots = lambda p, U, c: [cv2.circle(p, (int(round((u+.5)*s-.5)), int(round((v+.5)*s-.5))), 1, q, -1) for (u, v), q in zip(U.tolist(), c)]; dots(o, X, cv2.applyColorMap((255*(1-np.log(z/lo)/np.log(hi/lo))).round().astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0].tolist() if len(z) else [])
    E, _ = edge_points(P, r); U = np.stack([K[i, i]*E[:, i]/E[:, 2]+K[i, 2] for i in (0, 1)], 1); dots(e, U, [(255, 0, 255)]*len(U)); return np.concatenate([g, o, e])


def dry_names(groups):
    """The four scenes of the dry run. A scene that stands in any list of scored or ruler scenes stops everything, before a file is opened."""
    first = lambda n: {x.split()[0] for x in open(f'{groups}/{n}') if x.strip()}; A = {'trucks': first('truck_dropped.txt'), 'wanderland': first('wanderland_seen.txt')}; L = [f'{groups}/{x}' for x in ('ruler_places.csv', 'wanderland_scored166.json', 'truck_scored.json')]; lost = [os.path.basename(f) for f in L if not os.path.exists(f)]; stop(not lost, f'a list is missing: {lost}')
    both = sorted((A['trucks'] | A['wanderland']) & ({s for f in L[:2] for _, s in places(f)} | {q['scene'] for q in json.load(open(L[2]))})); stop(not both, f'dry-run scenes that stand in a list: {both}'); stop((len(A['trucks']), len(A['wanderland'])) == (3, 1), 'the dry run has three truck scenes and one Wanderland scene'); return A


def dry(root, work, masks, out, groups=GROUPS):
    """Dry run of section 5. Says yes or no, and prints crashes, time, memory, sizes and file counts. No value is printed or kept."""
    R = rows_of(f'{work}/photos.jsonl'); A = dry_names(groups); odd = sorted({r['scene'] for r in R if r['scene'] not in A[r['set']]}); stop(not odd, f'not a dry-run scene, nothing was opened: {odd}'); stop(masks != 'none', 'without masks nothing is measured'); stop(all(r['kind'] == r['set'] for r in R), 'the dry run uses the 65-degree cuts that carry the marks'); os.makedirs(out, exist_ok=True)
    say = lambda x: 'cannot be asked' if x is None else 'yes' if x else 'no'; bad = 0; print('photos', len(R), 'of', sum(PHOTOS[k]*len({r['scene'] for r in R if r['set'] == k}) for k in PHOTOS), 'in', len({r['scene'] for r in R}), 'scenes')
    for r in R:
        F = [r['raw']]+([r['cloud']] if 'cloud' in r else [x['file'] for x in r['side']+r['roof']]); t = time.time()
        try:
            P, no = points(r, root); img = cv2.imread(f"{work}/{r['id']}.png"); assert cv2.imwrite(f"{out}/{r['id']}.png", draw(P, r, img)); e = edge_score(P[~no], r, img); t1 = time.time(); o, q = parts(r, root, work, masks); n = {k: k in o and int((np.isfinite(o[k][1 if k == 'a' else 0])).sum()) >= BANDMIN for k in ('abc' if r['set'] == 'trucks' else 'ab')}
            L = [('at least 10% of the cells have truth', q['cells'] >= .1*GX*GY), *((f'part ({k}) has 20 cells', v) for k, v in n.items()), ('outlines lie on photo edges at least 1.1 times better here than moved', None if e is None else e[0] >= 1.1*e[1])]
            L += [('median change in (c) under .10', abs(mid(o['c'][0])) < .1 if n['c'] else None)] if r['set'] == 'trucks' else [('upright within 20 degrees', r['lean'] <= 20)]
        except Exception as x:                 # said and counted; no value stands in the message of a crash
            bad += 1; print(r['id'], '| CRASH', type(x).__name__, str(x) if isinstance(x, DataFault) else '', ' < '.join(f'{f.name} line {f.lineno}' for f in reversed(traceback.extract_tb(x.__traceback__)))); continue
        print(r['id'], '|', ' | '.join(f'{k}: {say(v)}' for k, v in L)); print(f"  size {r['wh'][0]} x {r['wh'][1]}, stored {r['raw_wh'][0]} x {r['raw_wh'][1]}, files {len(F)}, {sum(os.path.getsize(f'{root}/{f}') for f in F)/1e6:.0f} MB | seconds: drawing and edges {t1-t:.0f}, truth and parts {time.time()-t1:.0f} | memory so far {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1e9 if sys.platform == 'darwin' else 1e6):.1f} GB")
    print('drawings', len(R)-bad, 'crashes', bad); return int(bad > 0)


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


def put_ply(path, P):
    open(path, 'wb').write(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nend_header\n'.encode()+np.rec.fromarrays([*P.T.astype('<f4'), np.zeros(len(P), 'u1')], dtype='<f4,<f4,<f4,u1').tobytes())


def put_masks(work, d, truth=None, soft=None, word='made up'):
    """Masks in the form of x6_masks.py; truth, soft = functions photo row -> mask, default nothing masked."""
    os.makedirs(d, exist_ok=True); put(f'{d}/detector.json', json.dumps(dict(detector=word))); L = []
    for r in rows_of(f'{work}/photos.jsonl'):
        a = np.full(r['wh'][::-1], 255, np.uint8) if truth is None else truth(r); b = a if soft is None else np.minimum(a, soft(r)); cv2.imwrite(f"{d}/{r['id']}.png", a); cv2.imwrite(f"{d}/{r['id']}.fit.png", b); L.append(dict(id=r['id'], mask_sha256=sha(f"{d}/{r['id']}.png"), fit_sha256=sha(f"{d}/{r['id']}.fit.png"), cut_sha256=sha(f"{work}/{r['id']}.png"), detector=sha(f'{d}/detector.json')))
    put(f'{d}/masks.jsonl', ''.join(json.dumps(q)+'\n' for q in L)); mask_lines.cache_clear(); return d


def files(d, G):
    """One made-up scene of each set in the public file formats, for a run through cut, truth and the ruler's parts."""
    s = f'{d}/w/data/v1/02_evaluation_ready/abc'; [os.makedirs(x) for x in (f'{s}/fisheye', f'{s}/images', f'{s}/sparse/0', f'{d}/t/meta', f'{d}/t/raw')]; S = room(G); F = np.diag([1., -1, -1]); w, h, f, k = 960, 540, 300., (.03, -.01, .002, 0.)
    put_ply(f'{s}/raw_pcd.ply', sprinkle(S, 12, G)@F+[10, 1, -4])
    v, u = np.mgrid[:h, :w]; x, y = (u-(w-1)/2)/f, (v-(h-1)/2)/f; q = np.hypot(x, y); a = np.linspace(0, 1.5, 3000); a = np.interp(q, a*(1+k[0]*a**2+k[1]*a**4+k[2]*a**6+k[3]*a**8), a); ray = np.stack([np.tan(a)*x/np.maximum(q, 1e-9), np.tan(a)*y/np.maximum(q, 1e-9), np.ones(q.shape)], -1)
    n = b''; J = []; v, u = np.mgrid[:800, :800]; [cv2.imwrite(f'{s}/images/left_{i}.png', cast(np.array([.1*i-.1, 0, 0]), np.stack([(u-400)/400, (v-400)/400, np.ones(u.shape)], -1), S)[1].clip(0, 255).astype(np.uint8)) for i in range(3)]
    for i in range(3):
        c = np.array([.1*i-.1, 0, 0]); cv2.imwrite(f'{s}/fisheye/left_{i}.jpg', cast(c, ray, S)[1].clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 98]); t = -F@(c@F+[10, 1, -4]); n += np.array([i], '<u4').tobytes()+np.array([0, 1., 0, 0, *t], '<f8').tobytes()+np.array([1], '<u4').tobytes()+f'left_{i}.jpg\0'.encode()+np.array([1], '<u8').tobytes()+bytes(24)
        J.append(dict(file_path=f'left/{i}.png', transform_matrix=np.eye(4).tolist(), w=2*w, h=2*h, fl_x=2*f, fl_y=2*f, cx=w-.5, cy=h-.5, k1=k[0], k2=k[1], k3=k[2], k4=k[3]))
    open(f'{s}/sparse/0/images.bin', 'wb').write(np.array([3], '<u8').tobytes()+n); json.dump(dict(frames=J), open(f'{s}/transforms.json', 'w')); open(f'{d}/w.txt', 'w').write('abc\n')
    S2 = street(G); r = put_street(f'{d}/t/raw', G, 'one', S2, rate=.05); shutil.copy(f"{d}/t/raw/{r['side'][0]['file']}", f'{d}/t/raw/right.pcd'); c = r['cam']; _, img = see(photo_row(640., ), S2, *r['true']); big = np.zeros((943, 1980, 3), np.uint8); H, W = img.shape[:2]; big[160:160+H, 580:580+W] = img; K = [[640, 0, 580+(W-1)/2], [0, 640, 160+(H-1)/2], [0, 0, 1]]
    T = {n: [] for n in ('sample_data', 'calibrated_sensor', 'sensor')}; T['ego_pose'] = [dict(timestamp=p[0]+r['t'], translation=p[1:4], rotation=p[4:]) for p in r['poses']]; T['scene'] = [dict(token='s', name='one', description='area.city;weather.clear'), dict(token='z', name='two', description='area.highway;weather.clear'), dict(token='y', name='three', description='area.rural')]; T['sample'] = [dict(token='k', scene_token='s')]
    for ch, f, q, t in [(c0, f'{c0}.jpg', c['q'], c['t']) for c0 in SIDE]+[(l, x['file'], x['q'], x['t']) for l, x in zip(('LIDAR_LEFT', *ROOF), r['side']+r['roof'])]+[('LIDAR_RIGHT', 'right.pcd', r['side'][0]['q'], r['side'][0]['t'])]:
        T['sensor'].append(dict(token=ch, channel=ch)); T['calibrated_sensor'].append(dict(token='c'+ch, sensor_token=ch, translation=t, rotation=q, camera_intrinsic=K if ch in SIDE else [])); T['sample_data'].append(dict(sample_token='k', calibrated_sensor_token='c'+ch, filename=f, timestamp=r['t'], is_key_frame=True, width=1980, height=943))
    [json.dump(v, open(f'{d}/t/meta/{n}.json', 'w')) for n, v in T.items()]; [cv2.imwrite(f'{d}/t/raw/{x}.jpg', big, [cv2.IMWRITE_JPEG_QUALITY, 98]) for x in SIDE]; open(f'{d}/t.txt', 'w').write('one\n'); return S, S2, r


def lens_files(d):
    """One smooth made-up fisheye pattern, stored at full, half and quarter size (blocks averaged), all with the full-size lens table, as in the real files."""
    s = f'{d}/data/lens'; [os.makedirs(x) for x in (f'{s}/fisheye', f'{s}/sparse/0')]; open(f'{s}/raw_pcd.ply', 'w').close(); w, h, f, k = 1920, 1440, 600., (.03, -.01, .002, 0.); cx, cy = 981.25, 702.5
    v, u = np.mgrid[:h, :w]; x, y = (u-cx)/f, (v-cy)/f; q = np.hypot(x, y); a = np.linspace(0, 1.5, 3000); t = np.tan(np.interp(q, a*(1+k[0]*a**2+k[1]*a**4+k[2]*a**6+k[3]*a**8), a))/np.maximum(q, 1e-9); g = pattern(t*x, t*y); n = b''; J = []
    for i, m in enumerate((1, 2, 4)):
        cv2.imwrite(f'{s}/fisheye/left_{i}.jpg', cv2.cvtColor(g.reshape(h//m, m, w//m, m).mean((1, 3)).round().astype(np.uint8), cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, 98]); J.append(dict(file_path=f'left/{i}.png', transform_matrix=np.eye(4).tolist(), w=w, h=h, fl_x=f, fl_y=f, cx=cx, cy=cy, k1=k[0], k2=k[1], k3=k[2], k4=k[3]))
        n += np.array([i], '<u4').tobytes()+np.array([1., 0, 0, 0, 0, 0, 0], '<f8').tobytes()+np.array([1], '<u4').tobytes()+f'left_{i}.jpg\0'.encode()+bytes(8)
    open(f'{s}/sparse/0/images.bin', 'wb').write(np.array([3], '<u8').tobytes()+n); json.dump(dict(frames=J), open(f'{s}/transforms.json', 'w')); open(f'{d}/n.txt', 'w').write('lens\n')


def pattern(x, y):
    return 128+50*np.sin(9*np.clip(x, -2, 2))+50*np.sin(11*np.clip(y, -2, 2))


med = lambda x: float(np.nanmedian(x)) if np.isfinite(x).any() else np.nan


def quiet(f, *a):
    """What f prints, and the text of its stop or '' ."""
    o = io.StringIO()
    with contextlib.redirect_stdout(o):
        try:
            f(*a); x = ''
        except (SystemExit, Exception) as e:
            x = str(e)
    return o.getvalue(), x


def t_files(say, d):
    """cut, truth and parts through the public file formats: marks, straightened, wide."""
    say('lzf', lzf(b'\x00a\xe0\x00\x00') == b'a'*10 and lzf(b'\x02abc\x20\x02') == b'abcabc'); G = np.random.default_rng(7); I = np.eye(3); S, S2, r = files(d, G); W, T = f'{d}/w', f'{d}/t/raw'; M = f'{d}/t/meta'
    for kind, root, sc in (('wanderland', W, S), ('straight', W, S), ('wide_wanderland', W, S), ('trucks', T, S2), ('wide_trucks', T, S2)):
        k = f'{d}/{kind}'; make_cuts(kind, root, f"{d}/{'w' if root == W else 't'}.txt", k, *([M] if root == T else [])); put_masks(k, k+'_m'); make_truth(root, k, k+'_m'); R = rows_of(f'{k}/photos.jsonl'); Q = rows_of(f'{k}/truth.jsonl'); say(f'{kind}: photos, all with truth, sizes', len(R) == len(Q) == PHOTOS[KINDS[kind]] and all(q['ok'] and q['cells'] == round(q['cover']*1728) and q['see_through'] == [] for q in Q), [r['wh'] for r in R], [q['cover'] for q in Q])
        for i, q in enumerate(R[:2]):
            A, c = (I, np.array([.1*i-.1, 0, 0])) if root == W else r['true']; img = cv2.imread(f"{k}/{q['id']}.png"); z = np.load(f"{k}/{q['id']}.npz"); g = np.stack([z['d'], z['u'], z['v']]); e = np.log(g[0]/true_at(q, sc, A, c, g)); x = abs(img.astype(float)-see(q, sc, A, c)[1]).mean() if kind != 'wide_trucks' else 0.       # the wide made-up truck photo is black outside the cut
            say(f"files {kind} {q['id']}: picture against a direct one (mean grey difference), truth against real depth (median, share over 5% off)", x < 2 and abs(med(e)) < .002 and np.nanmean(abs(e) > .05) < .03 and Q[i]['npz_sha256'] == sha(f"{k}/{q['id']}.npz") and Q[i]['cells'] == np.isfinite(z['d']).sum() and not (z['seen'] > np.isfinite(z['d'])).any(), round(x, 2), round(med(e), 4), round(np.nanmean(abs(e) > .05), 3))
    # one photo as a scored and as a ruler photo: another work folder, the same truth; part (a) is the stored field `seen`
    for kind, root in (('trucks', T), ('wanderland', W)):
        k, j = f'{d}/{kind}', f'{d}/again_{kind}'; shutil.copytree(k, j); [os.remove(x) for x in glob.glob(f'{j}/*.npz')+[f'{j}/truth.jsonl']]; quiet(make_truth, root, j, k+'_m'); q = rows_of(f'{k}/photos.jsonl')[0]; o, n = parts(q, root, j, k+'_m'); z = np.load(f"{j}/{q['id']}.npz"); x = o['a'][0]
        say(f'{kind}: scored and ruler copy give the same file; (a) of the ruler = stored `seen`, distances = stored truth', open(f'{j}/truth.jsonl').read() == open(f'{k}/truth.jsonl').read() and np.array_equal(z['seen'] > 0, np.isfinite(z['d']) & ~(x == 0)) and np.array_equal(o['a'][1], z['d'], equal_nan=True), 'cells', n['cells'], 'changed', int(z['seen'].sum()), 'parts', sorted(o))
    # the truth mask takes cells away, the fit mask does not; a wrong or missing mask stops
    k = f'{d}/trucks'; half = lambda r: np.where(np.arange(r['wh'][0]) < r['wh'][0]//2, 0, 255).astype(np.uint8)[None].repeat(r['wh'][1], 0); a = rows_of(f'{k}/truth.jsonl')[0]['cells']; j = f'{d}/m1'; shutil.copytree(k, j); quiet(make_truth, T, j, put_masks(j, f'{d}/m1_m', None, half)); b = rows_of(f'{j}/truth.jsonl')[0]['cells']; quiet(make_truth, T, j, put_masks(j, f'{d}/m2_m', half)); z = np.load(glob.glob(f'{j}/*LEFT*.npz')[0])['d']
    say('people and vehicles in the fit mask cost no truth cell; the truth mask does', a == b and np.isnan(z[:, :24]).all() and np.isfinite(z[:, 24:]).any(), a, b, int(np.isfinite(z).sum())); m = f'{d}/m1_m'; q = rows_of(f'{j}/photos.jsonl')[0]; cv2.imwrite(f"{m}/{q['id']}.png", half(q)); mask_lines.cache_clear(); x = quiet(make_truth, T, j, m)[1]; y = quiet(make_truth, T, j, f'{d}/none_here')[1]; q = rows_of(f'{j}/photos.jsonl')[1]; os.remove(f"{m}/{q['id']}.fit.png"); w = quiet(parts, q, T, j, m)[1]
    say('truth that stops half way leaves no old truth.jsonl', 'is not the one' in x and not os.path.exists(f'{j}/truth.jsonl')); say('each front photo gets the laser of its own side', [(q['channel'], q['side'][0]['file']) for q in rows_of(f'{d}/trucks/photos.jsonl')] == [('CAMERA_LEFT_FRONT', r['side'][0]['file']), ('CAMERA_RIGHT_FRONT', 'right.pcd')])
    say('stops: a mask that is not the one of masks.jsonl; no masks; no fit mask; truth without masks from the command line; the old command ruler', 'is not the one' in x and 'without masks' in y and '.fit: no mask' in w and 'without masks' in quiet(main, 5, '', 'truth', T, j, 'none')[1] and 'x6_tau.py alone' in quiet(main, 2, '', 'ruler')[1], x)


def t_sizes(say, d):
    # stored at full, half and quarter size: the cut must lie where the lens says. With s*c it would be off by .25 and .375 pixels
    I = np.eye(3); lens_files(f'{d}/l'); make_cuts('wanderland', f'{d}/l', f'{d}/l/n.txt', f'{d}/lw'); D = []; Q = rows_of(f'{d}/lw/photos.jsonl')
    for q in Q:                                # least squares shift of the picture against the pattern at the cut's own pixels
        K = np.array(q['K']); v, u = np.mgrid[:q['wh'][1], :q['wh'][0]]; B = pattern((u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1]); A = cv2.imread(f"{d}/lw/{q['id']}.png", 0).astype(float); D.append(np.linalg.lstsq(np.stack([x.ravel() for x in np.gradient(B)[::-1]], 1), (B-A).ravel(), rcond=None)[0])
    say('stored at full, half and quarter size, one lens table: shift of the cut in pixels, right and down', [q['stored'] for q in Q] == [1, .5, .25] and np.abs(D).max() < .03, *np.round(D, 3))
    # bare ground 1.5 m below a level camera, quarter size: a centre .375 pixels too far right and down reads ln((v-cy)/(v-cy-.375)) too far
    r = photo_row(297.6); r['stored'] = .25; G2 = np.random.default_rng(3); z = np.exp(G2.uniform(np.log(.5), np.log(40), 80000)); P = np.stack([G2.uniform(-.7, .7, len(z))*z, np.full(len(z), 1.5), z], 1); b = np.zeros(len(P), bool); g = cells(P, b, r)[0]; v = g[2][np.isfinite(g[2])]-r['K'][1][2]; hand = float(np.median(np.log(v/(v-.375)))); x = beside(P, b, r, g, None, None, None)
    say('bare ground, quarter size: change of truth with the centre at s*c, by hand, by the code', set(x) == {'centre'} and hand > 0 and abs(x['centre']/hand-1) < .15, round(hand, 5), round(x['centre'], 5))
    # (b) on a cut reduced to quarter size: only for larger cuts, near 0 without any error
    r = photo_row(1190.5); S = room(G2); P = sprinkle(S, 12, G2); P = P[P[:, 2] > .2]; b = np.zeros(len(P), bool); g = cells(P, b, r)[0]; img = see(r, S, I, np.zeros(3))[1]; x = beside(P, b, r, g, img, None, None); m = np.full(r['wh'][::-1], 255, np.uint8); y = beside(P, b, r, g, img, m, m, ['2-4', '4-8']); say('(b) after reducing a full-size cut to 380 x 285, no error; and with masks and two lost bands', r['wh'] == [1516, 1137] and set(x) == {'b_quarter'} and max(abs(x['b_quarter']), abs(y['b_quarter'])) < .01 and x != y, x, y)


def t_clouds(say, d):
    G = np.random.default_rng(7); I = np.eye(3); a2 = lambda x: -.1*norm.ppf(.5/max((x == 0).mean(), .5))       # (a) as x6_tau.py counts it
    # a wall with a doorway, seen through sparse points
    for mm in (10, 30, 50, 80):
        S = [((-3, -1.3, -1), (3, 1.25, 8), 90), ((-3, -1.3, 2), (-.45, 1.25, 2.5), 150), ((.45, -1.3, 2), (3, 1.25, 2.5), 150), ((-.45, -1.3, 2), (.45, -.8, 2.5), 150)]; r = photo_row(); P = sprinkle(S, mm, G); b = np.zeros(len(P), bool); g, at, q = cells(P, b, r); x = np.log(true_at(r, S, I, np.zeros(3), g)/g[0]); k = front(P, r, True)[3]; s = cells(P[k], b[k], r)[0]; y = np.log(true_at(r, S, I, np.zeros(3), s)/s[0]); noise = .1*G.standard_normal((400, *x.shape))
        say(f'doorway, points {mm} mm apart: no cell is nearer after the strict filter', not (s[0] < g[0]).any(), 'cells changed', round(float((~(s[0] == g[0]) & np.isfinite(g[0])).sum()/np.isfinite(g[0]).sum()), 3))
        if mm < 80:                            # 80 mm is over the plan's 50 mm; only the line above is asked there
            e, a, w = med([med(x+n) for n in noise]), med(np.log(s[0]/g[0])), a2(np.log(s[0]/g[0])[np.isfinite(g[0])]); say(f'doorway, points {mm} mm apart', abs(1000*np.median(spacing(P, at, r))/mm-1) < .25 and a == 0 and abs(e-w) < .01 and np.nanmean(y < -.05) <= np.nanmean(x < -.05), f'measured {1000*np.median(spacing(P, at, r)):.0f} mm; cells that show the room behind the wall {np.nanmean(x < -.05):.3f}, after the strict filter {np.nanmean(y < -.05):.3f}; real size error {e:+.4f}; (a) as written {a:+.4f}; a2 {w:+.4f}')
    # a moving truck, laser 12 ms before the photo, a hall 12 m ahead
    S = [((-60, -30, 0), (200, 30, 25), 90), ((17, -30, 0), (20, 30, 12), 160)]
    for rate in (0., .2):
        r = put_street(d, G, 'hall', S, rate=rate); o = []
        for mv in (True, False):
            g = cells(*points(r, d, 'side', mv), r)[0]; e = np.log(g[0]/true_at(r, S, *r['true'], g)); h = g[2]*1. < (r['wh'][1]/2); o += [med(e[h]), med(e[~h & np.isfinite(e)])]
        say(f'truck at 25 m/s, turning {rate} rad/s: hall, road, corrected | not corrected', max(abs(o[0]), abs(o[1])) < .001 and abs(o[2]) > .01, *np.round(o, 4))
    # one laser 2% too long: (c) must say 2%
    S = street(G); r = put_street(d, G, 'long', S); f = f"{d}/{r['side'][0]['file']}"; p, t = pcd(f); put_pcd(f, p*1.02, t); x = change(points(r, d)[0], r, cells(*points(r, d, 'roof'), r)[0]); say('street: side laser 2% too long, (c) says', abs(med(x)+np.log(1.02)) < .002, round(med(x), 4))


def t_shift(say, d, kind='street'):
    # a cloud shifted by a known amount
    G = np.random.default_rng(3 if kind == 'street' else 4); E = []; I = np.eye(3)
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


def t_cars(say, d):
    # two large cars drive on by .4 m between laser and photo; the mask covers them in both places
    E = []; G = np.random.default_rng(5); car = [((9, -2, 0), (13, 0, 1.8), 210), ((9, 2, 0), (13, 7, 2.5), 30)]; go = [((9, -1.6, 0), (13, .4, 1.8), 210), ((9, 2.4, 0), (13, 7.4, 2.5), 30)]
    for n in range(2):
        S = street(G); r = put_street(d, G, 'car', S+car); P, b = points(r, d); img = see(r, S+go, *r['true'])[1]; hide = cars_seen(r, S, car, go)
        for m in (None, hide):
            x, V, k = fit(P, r, img, m); E.append((k, np.nan if x is None else med(change(P, r, cells(moved(P, x, V), b, r, m)[0]))))
    E = np.array(E); say('street, two large cars moved .4 m, no other error: (b) says without a mask | with it', np.sqrt(np.mean(E[1::2, 1]**2)) < np.sqrt(np.mean(E[::2, 1]**2))/2, np.round(E[::2, 1], 4), np.round(E[1::2, 1], 4), 'outline points', E[::2, 0], E[1::2, 0])


def cars_seen(r, S, *C):
    z = see(r, S, *r['true'])[0]; return np.where(np.any([abs(see(r, S+x, *r['true'])[0]-z) > .01 for x in C], 0), 0, 255).astype(np.uint8)


def t_fitmask(say, d):
    """The same through parts() and the mask files: cars stand in the fit mask only, their truth cells stay (RULER_READINGS_FINAL.md, table E: -.144 with the cars in the fit)."""
    E = []; os.makedirs(f'{d}/w')
    for seed in (12, 14):
        G = np.random.default_rng(seed); S = street(G); x1, x2 = G.uniform(9, 20, 2); w = G.uniform(.25, .5); car = [((x1, -2, 0), (x1+4, 0, 1.8), 210), ((x2, 2.2, 0), (x2+4, 4.4, 2.5), 30)]; go = [((a[0]-w, *a[1:]), (b[0]-w, *b[1:]), c) for a, b, c in car]; r = put_street(d, G, 'x', S+car); hide = cars_seen(r, S, car, go); r.pop('true'); cv2.imwrite(f'{d}/w/x.png', see(r, S+go, *(lambda c: (Rotation.from_quat(np.array(c['q'])[[1, 2, 3, 0]]).as_matrix(), np.array(c['t'])))(r['cam']))[1]); put(f'{d}/w/photos.jsonl', json.dumps(r)+'\n')
        for m in (None, lambda _: hide):
            o, q = parts(r, d, f'{d}/w', put_masks(f'{d}/w', f'{d}/m', None, m)); E.append((med(o['b'][0]), q['cells'], med(o['c'][0])))
    E = np.array(E); say('street, two cars moved: (b) with the cars in the fit | with the fit mask; truth cells the same', abs(E[1::2, 0]).max() < .01 and abs(E[::2, 0]).max() > .05 and np.array_equal(E[::2, 1:], E[1::2, 1:]), np.round(E[::2, 0], 4), np.round(E[1::2, 0], 4), 'cells', E[1::2, 1])


def t_rules(say, d):
    """See-through rule, answers by hand: (metres, cells, changed, emptied instead of moved)."""
    def case(*rows, kind='trucks'):
        a = np.concatenate([np.full(n, float(m)) for m, n, *_ in rows]); s = np.concatenate([np.r_[np.full(k, np.nan if e else m*1.0001), np.full(n-k, float(m))] for m, n, k, e in rows]); g, L = unclear(a, s, BANDS[kind]); return int(g.sum()), L
    x = [case((15, 100, k, e)) for k in (49, 50, 51) for e in (0, 1)]; say('49, 50, 51 of 100 cells, moved and emptied', x == [(0, [])]*2+[(100, ['photo'])]*4, x)
    x = [case((7, 40, 20, 1), (15, 100, 3, 0)), case((7, 100, 90, 1), (15, 40, 3, 0)), case((3, 3, 2, 1), (15, 100, 3, 0)), case((7, 40, 19, 1), (15, 100, 3, 0)), case((10, 40, 20, 1), (9.99, 100, 3, 0))]; say('20 of 40 in one band: band lost; 90 of 100 and 3 of 40: photo lost; 2 of 3 cells: band lost; 19 of 40: nothing; 10 m belongs to 10-20', x == [(40, ['5-10']), (140, ['photo']), (3, ['2-5']), (0, []), (40, ['10-20'])], x)
    e = np.zeros(5); a = np.array([3., 5, 9.99, 10, 60]); x = [left(e, a, L)[1] for L in ([], ['5-10'], ['2-5', '40-80'], ['photo'])]; say('(b) and (c): distances in a lost band go', [np.isnan(v).tolist() for v in x] == [[False]*5, [False, True, True, False, False], [True, False, False, False, True], [True]*5])
    r = photo_row(); one = lambda z: cells(np.array([[0., 0, z]]), np.zeros(1, bool), r)[2]['cover'] > 0; say('range on foot: .5 is in, 30 is in no band', [one(z) for z in (.4999, .5, 29.999, 30., 31.)] == [False, True, True, False, False])
    # float32 has steps of .0000076 m under 80 and of .0000002 m at 2: 79.999998 would be stored as 80, 1.99999999 as 2
    c = photo_row(); c['set'] = 'trucks'; x = [float(np.nanmax(g[0][0])) if np.isfinite(g[0]).any() else None for z in (79.99999, 79.999998, 80., 1.99999999, 1.9999) for g in [cells(np.array([[0., 0, z]]), np.zeros(1, bool), c)]]; say('a point just under 80 m is never stored as 80; one that is stored as 2 m is in', x[1:] == [None, None, 2., None] and 79.9999 < x[0] < 80, x)
    # the truck itself: a point within .5 m of the sensors' box is on the truck; it takes the cell, the wall behind it does not come through
    r, _ = truck(); p = np.array([[.5, .1, -.1], [.8, .1, -.1], [.1, .1, .1], [30, 5, 0]]); put_pcd(f'{d}/own.pcd', p, np.full(4, r['t'])); r.update(side=[dict(file='own.pcd', q=[1, 0, 0, 0], t=[5., 1.3, 2.2])]); b = points(r, d)[1]; c = photo_row(); g = cells(np.array([[0, 0, 3.], [0, 0, 10], [1, 0, 10]]), np.array([True, False, False]), c); say('a point on the truck, one .1 m outside the border, one at the laser (no return), a far one; a cell with the truck in front of the wall has no truth', b.tolist() == [True, False, False] and round(g[2]['cover']*1728) == 1 and round(g[2]['truck']*1728) == 1, b.tolist(), g[2])
    # 10% rule: 172 and 173 of 1,728 cells. 50 mm rule: median over the scene's photos; on an even grid the measure says 1.023 times the step
    c = photo_row(); K = np.array(c['K']); q = c['wh'][0]/48; at = lambda n: np.array([[((i % 24+.5)*q-.5-K[0, 2])/K[0, 0], ((i//24+.5)*q-.5-K[1, 2])/K[1, 1], 1.] for i in range(n)]); wall = lambda mm: np.array([[x, y, 2.] for x in np.arange(-1.4, 1.4, mm/1000) for y in np.arange(-1.1, 1.1, mm/1000)])
    def scene(name, *P):
        R = [dict(c, id=f'{name}{i}', scene=name, kind='wanderland', stored=1., raw_wh=c['wh'], cloud=f'{name}{i}.ply') for i in range(len(P))]; [put_ply(f"{d}/{r['cloud']}", p) for r, p in zip(R, P)]; return [(o['ok'], o['lost']) for o in one_scene(R, d, d, 'none')]
    cross = lambda corners: np.array([[((24.55+i)*q-.5-K[0, 2])/K[0, 0]*z, ((18.55+j)*q-.5-K[1, 2])/K[1, 1]*z, z] for i in (-1, 0, 1) for j in (-1, 0, 1) if corners or not (i and j) for z in [10. if i == j == 0 else 5.]]); R = dict(c, id='cross', scene='cross', kind='wanderland', stored=1., raw_wh=c['wh'], cloud='cross.ply'); x = []
    for corners in (False, True):
        put_ply(f'{d}/cross.ply', cross(corners)); x += [one_scene([R], d, d, 'none')[0]['see_through'], len(front(cross(corners), R)[3]), len(front(cross(corners), R, True)[3])]
    say('a far point with near ones left, right, above and below only: the strict filter takes it, the loose one does not; with the corners both do. The see-through rule goes by the strict one', x == [['8-16'], 5, 4, ['8-16'], 8, 8], x)
    x = [scene('n', at(172)), scene('m', at(173)), scene('a', wall(48), wall(48), wall(60)), scene('b', wall(48), wall(50), wall(50))]; say('172 cells: no truth, 173: truth. Points 48, 48, 60 mm apart: the scene stays; 48, 50, 50: it goes', x == [[(False, '10%')], [(True, '')], [(True, '')]*3, [(False, '50 mm')]*3], x)
    # a fence at .45 m, nearer than the range, ahead of walls at 10 and 6 m: through files, truth and parts. A cell with a fence point has no truth; in the others the strict filter takes the wall away
    G = np.random.default_rng(1); r = photo_row(); r.update(raw_wh=r['wh'], stored=1., kind='wanderland', cloud='p.ply'); K = np.array(r['K']); os.makedirs(f'{d}/w'); n = 400000; u, v = G.uniform(-20, r['wh'][0]+20, n), G.uniform(-20, r['wh'][1]+20, n); ray = lambda u, v, z: np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones(len(u))], 1)*z; q = r['wh'][0]/48; img = np.full((*r['wh'][::-1], 3), 90, np.uint8)
    def fence(side):                           # one point per 1.4 cells in both directions, right of `side`
        a, b = (x.ravel()*q*1.4 for x in np.meshgrid(np.arange(-1, 36), np.arange(-1, 27))); k = a > side*r['wh'][0]; return ray(a[k], b[k], .45)
    O = {}
    for i, (name, F) in enumerate((('none', ray(u[:0], v[:0], .45)), ('whole', fence(-1)), ('part', fence(.55)))):
        t = dict(r, id=name, scene=name, cloud=name+'.ply'); wall = ray(u, v, np.where(u > .55*r['wh'][0], 6., 10.)[:, None]); put_ply(f'{d}/{name}.ply', np.r_[wall, F]); cv2.imwrite(f'{d}/w/{name}.png', img); O[name] = t
    put(f'{d}/w/photos.jsonl', ''.join(json.dumps(x)+'\n' for x in O.values())); missing(f'{d}/w/missing_cut.csv', []); m = put_masks(f'{d}/w', f'{d}/m'); open(f'{d}/pl.csv', 'w').write('set,scene,place,area,use\n'+''.join(f"wanderland,{k},{'p1' if k != 'part' else 'p2'},,bound\n" for k in O)); s, stopped = quiet(make_truth, d, f'{d}/w', m, f'{d}/pl.csv', 'jobs=2'); Q = {q['id']: q for q in rows_of(f'{d}/w/truth.jsonl')}; print(s, stopped, end='')
    say('a fence in front of the whole photo: no truth. In front of the part with the wall at 6 m: that band goes, the rest stays', (Q['none']['ok'], Q['none']['see_through']) == (True, []) and (Q['whole']['ok'], Q['whole']['see_through'], Q['whole']['lost'], Q['whole']['cells']) == (False, ['photo'], 'see-through', 0) and Q['part']['ok'] and Q['part']['see_through'] == ['4-8'], {k: (q['cells'], q['see_through'], q['lost']) for k, q in Q.items()})
    z = np.load(f'{d}/w/part.npz'); o, _ = parts(O['part'], d, f'{d}/w', m); bb = o.get('b'); say('its stored truth and its (a) hold no cell at 4 to 8 m', not ((z['d'] >= 4) & (z['d'] < 8)).any() and np.array_equal(o['a'][1], z['d'], equal_nan=True) and np.array_equal(np.isfinite(o['a'][1]) & ~(o['a'][0] == 0), z['seen'] > 0) and (bb is None or not ((bb[1] >= 4) & (bb[1] < 8)).any()))
    say('the counts: photos, bands, scenes, places; no value', 'wanderland wanderland bound | photos 3, with truth 2, lost: see-through 1, 10% 0, 50 mm 0, missing 0' in s and "'4-8': 1" in s and 'scenes without a photo left 1 of 3 (1 with' in s and 'places 0 of 2' in s and 'lost: whole | see-through photo' in s and '.' not in s.replace(str(d), '').replace("'0.5-1'", ''))


def t_edges(say, d):
    """The dry run's edge check on made-up streets and rooms: yes at the right place, no for a mirrored cloud."""
    A = []
    for seed in range(1, 5):
        for kind in ('street', 'room'):
            G = np.random.default_rng(seed); S = street(G) if kind == 'street' else room(G)
            if kind == 'street':
                r = put_street(d, G, 'x', S); P, b = points(r, d); P = P[~b]; img = see(r, S, *r['true'])[1]
            else:
                r = photo_row(); P = sprinkle(S, 10, G); P = P[P[:, 2] > .2]; img = see(r, S, np.eye(3), np.zeros(3))[1]
            A.append([None if x is None else x[0] >= 1.1*x[1] for x in (edge_score(P.astype(np.float32), r, img), edge_score((P*[-1, 1, 1]).astype(np.float32), r, img), edge_score((P+[.4, 0, 0]).astype(np.float32), r, img))])
    A = np.array(A, float); say('4 streets and 4 rooms: yes for the right cloud, a mirrored one, one 40 cm aside (the final judge had 11 of 12 right clouds and 4 of 66 wrong ones with yes)', A[:, 0].sum() >= 7 and A[:, 1:].sum() <= 1, *A.sum(0).astype(int), 'street and room in turn', A.astype(int).tolist()); say('under 50 outline points: cannot be asked', edge_score(np.array([[0., 0, 5]]), photo_row(), np.zeros((432, 576, 3), np.uint8)) is None)


def t_dry(say, d):
    G = np.random.default_rng(7); files(d, G); g = f'{d}/g'; os.makedirs(g); T = f'{d}/t/raw'; put(f'{g}/truck_dropped.txt', 'one city\nx2 rural\nx3 parking\n'); put(f'{g}/wanderland_seen.txt', 'abc\n'); put(f'{g}/ruler_places.csv', 'set,scene,place,area,use\ntrucks,r1,p1,rural,bound\n'); put(f'{g}/wanderland_scored166.json', '[{"scene_id": "s1", "group60": "g0"}]'); put(f'{g}/truck_scored.json', '[{"scene": "t1", "area": "city"}]')
    make_cuts('trucks', T, f'{d}/t.txt', f'{d}/tt', f'{d}/t/meta'); make_cuts('wanderland', f'{d}/w', f'{d}/w.txt', f'{d}/ww'); R = rows_of(f'{d}/ww/photos.jsonl'); put(f'{d}/ww/photos.jsonl', json.dumps(R[0])+'\n'); before = sorted(os.listdir(f'{d}/tt'))
    a, x = quiet(dry, T, f'{d}/tt', put_masks(f'{d}/tt', f'{d}/tm'), f'{d}/draw', g); b, y = quiet(dry, f'{d}/w', f'{d}/ww', put_masks(f'{d}/ww', f'{d}/wm'), f'{d}/draw', g); print(a+b, end=''); L = [q for q in (a+b).splitlines() if q.startswith(('one__', 'abc__'))]
    say('dry run: nothing stops; every check of the plan once per photo; only yes, no or cannot be asked; right clouds pass', not x+y and len(L) == 3 and all(all(v.rsplit(': ', 1)[1] == 'yes' for v in q.split(' | ')[1:]) for q in L) and [len(q.split(' | '))-1 for q in L] == [6, 6, 5]); say('three drawings, nothing else is kept', sorted(os.listdir(f'{d}/draw')) == sorted(f'{q}.png' for q in ('one__CAMERA_LEFT_FRONT', 'one__CAMERA_RIGHT_FRONT', 'abc__left_0')) and sorted(os.listdir(f'{d}/tt')) == before)
    W = [f'{d}/w', f'{d}/ww', f'{d}/wm', f'{d}/draw', g]; o = []
    put(f'{g}/wanderland_seen.txt', 'other\n'); o.append(quiet(dry, *W)[1]); put(f'{g}/wanderland_seen.txt', 'abc\n'); put(f'{g}/wanderland_scored166.json', '[{"scene_id": "abc", "group60": "g0"}]'); o.append(quiet(dry, *W)[1]); put(f'{g}/ruler_places.csv', 'set,scene,place,area,use\nwanderland,abc,g1,,bound\n'); put(f'{g}/wanderland_scored166.json', '[]'); o.append(quiet(dry, *W)[1]); os.remove(f'{g}/ruler_places.csv'); o.append(quiet(dry, *W)[1]); put(f'{g}/ruler_places.csv', 'set,scene,place\n'); o.append(quiet(dry, *W[:2], 'none', *W[3:])[1]); put(f'{g}/truck_scored.json', '[{"scene": "x2", "area": "rural"}]'); o.append(quiet(dry, *W)[1])
    say('dry refuses: a scene that is not one of the four; one of the four in the scored list; in the ruler list; a missing list; no masks; a dry-run truck scene in the scored truck list', len(o) == 6 and all(w in q for w, q in zip(('not a dry-run scene', 'stand in a list', 'stand in a list', 'a list is missing', 'without masks', "stand in a list: ['x2']"), o)), *o)
    put(f'{d}/table.jsonl', ''.join(json.dumps(dict(photo=a, set=b, scene=c, unit=u, motorway=m))+'\n' for a, b, c, u, m in (('1', 'TruckScenes', 'one', 'u1', False), ('2', 'TruckScenes', 'two', 'b3', True), ('3', 'Wanderland', 'abc', 'g7', False)))); x = places(f'{d}/table.jsonl'); say('places from the photo table', x == {('trucks', 'one'): ('scored', 'u1'), ('trucks', 'two'): ('scored, motorway', 'b3'), ('wanderland', 'abc'): ('scored', 'g7')}, x)
    put(f'{d}/list.json', json.dumps([dict(scene='one', sample='s', area='city', xyz=[0, 0, 0]), dict(scene='two', sample='s', area='highway', xyz=[0, 0, 0])])); put(f'{d}/foot.json', json.dumps([dict(scene_id='abc', group60='g7')])); x = {**places(f'{d}/list.json'), **places(f'{d}/foot.json')}; say('places from the two lists of scored scenes', x == {('trucks', 'one'): ('scored', 'one'), ('trucks', 'two'): ('scored, motorway', 'two'), ('wanderland', 'abc'): ('scored', 'g7')}, x)


def t_faults(say, d):
    """Every data fault of section 5 gives its own words, names file and photo, and the other photos go on. Anything else is a crash."""
    G = np.random.default_rng(7); files(d, G); src, tr = f'{d}/w/data/v1/02_evaluation_ready/abc', f'{d}/t'; M = f'{tr}/meta'; cutoff = lambda f, n=.5: open(f, 'r+b').truncate(int(os.path.getsize(f)*n))
    def foot(name, change, straight=False):
        w = f'{d}/x_{name}'; shutil.copytree(f'{d}/w', w); s = f'{w}/data/v1/02_evaluation_ready/abc'; change(s); ply.cache_clear(); o, x = quiet(make_cuts, 'straight' if straight else 'wanderland', w, f'{d}/w.txt', f'{w}_c')
        if not x and rows_of(f'{w}_c/photos.jsonl'):
            p, x = quiet(make_truth, w, f'{w}_c', put_masks(f'{w}_c', f'{w}_m')); o += p
        L = [q for n in ('cut', 'truth') if os.path.exists(f'{w}_c/missing_{n}.csv') for q in csv.DictReader(open(f'{w}_c/missing_{n}.csv'))]; return x, L, len(rows_of(f'{w}_c/photos.jsonl')) if not x else 0, o
    def road(name, change, line='one'):
        w = f'{d}/y_{name}'; shutil.copytree(tr, w); change(w); put(f'{w}/t.txt', line+'\n'); o, x = quiet(make_cuts, 'trucks', f'{w}/raw', f'{w}/t.txt', f'{w}_c', f'{w}/meta')
        if not x and rows_of(f'{w}_c/photos.jsonl'):
            p, x = quiet(make_truth, f'{w}/raw', f'{w}_c', put_masks(f'{w}_c', f'{w}_m')); o += p
        L = [q for n in ('cut', 'truth') if os.path.exists(f'{w}_c/missing_{n}.csv') for q in csv.DictReader(open(f'{w}_c/missing_{n}.csv'))]; return x, L, len(rows_of(f'{w}_c/photos.jsonl')) if not x else 0, o
    def table(n, f):
        def go(w):
            T = json.load(open(f'{w}/meta/{n}.json')); json.dump(f(T), open(f'{w}/meta/{n}.json', 'w'))
        return go
    def lens(f):
        def go(s):
            T = json.load(open(f'{s}/transforms.json')); f(T); json.dump(T, open(f'{s}/transforms.json', 'w'))
        return go
    def small(s):
        g = cv2.imread(f'{s}/fisheye/left_1.jpg'); cv2.imwrite(f'{s}/fisheye/left_1.jpg', g[:300])
    R = REASONS; one = 'one__CAMERA_LEFT_FRONT'; L1 = [os.path.basename(x) for x in sorted(glob.glob(f'{tr}/raw/one_side0.pcd'))][0]
    for name, (x, L, n, o), why, photo, faults, cuts in (
            ('photo cut off', foot('a', lambda s: cutoff(f'{s}/fisheye/left_1.jpg')), 'file', 'abc__left_1', 1, 2), ('photo missing', foot('b', lambda s: os.remove(f'{s}/fisheye/left_1.jpg')), 'file', 'abc', 1, 2), ('straightened photo cut off', foot('c', lambda s: cutoff(f'{s}/images/left_2.png'), True), 'file', 'abc__left_2', 1, 2),
            ('cloud cut off', foot('e', lambda s: cutoff(f'{s}/raw_pcd.ply')), 'file', 'abc__left_0', 3, 3), ('cloud empty', foot('e0', lambda s: cutoff(f'{s}/raw_pcd.ply', 0)), 'file', 'abc__left_0', 3, 3), ('cloud missing', foot('f', lambda s: os.remove(f'{s}/raw_pcd.ply')), 'file', 'abc', 1, 0), ('poses cut off', foot('g', lambda s: cutoff(f'{s}/sparse/0/images.bin', .8)), 'file', 'abc', 1, 0), ('lens table broken', foot('h', lambda s: cutoff(f'{s}/transforms.json')), 'file', 'abc', 1, 0),
            ('no lens entry', foot('i', lens(lambda T: T['frames'].pop(1))), 'table', 'abc__left_1', 1, 2), ('no pose', foot('j', lambda s: os.rename(f'{s}/fisheye/left_1.jpg', f'{s}/fisheye/left_9.jpg')), 'table', 'abc__left_9', 1, 2), ('shape', foot('k', small), 'shape', 'abc__left_1', 1, 2), ('cut leaves the photo', foot('l', lens(lambda T: T['frames'][2].update(fl_x=1500, fl_y=1500))), 'cut', 'abc__left_2', 1, 2),
            ('laser of the left side cut off', road('a', lambda w: cutoff(f'{w}/raw/{L1}')), 'file', one, 1, 2), ('no truck photo', road('b', lambda w: os.remove(f'{w}/raw/CAMERA_LEFT_FRONT.jpg')), 'key frame', 'one', 1, 0), ('two key frames', road('c', lambda w: (table('sample', lambda T: T+[dict(token='k2', scene_token='s')])(w), table('sample_data', lambda T: T+[dict(q, sample_token='k2') for q in T])(w))), 'key frame', 'one', 1, 0),
            ('hole in the poses', road('d', table('ego_pose', lambda T: T[:12]+T[18:])), 'poses', one, 2, 2), ('poses end too early', road('e', table('ego_pose', lambda T: T[4:14])), 'poses', one, 2, 2), ('no pose row', road('f', table('ego_pose', lambda T: T[:1])), 'table', one, 2, 0), ('no lens row', road('g', table('calibrated_sensor', lambda T: [q for q in T if q['token'] != 'cCAMERA_LEFT_FRONT']), 'one k'), 'table', one, 1, 1), ('truck photo cut wrong', road('h', table('sample_data', lambda T: [dict(q, height=1200) for q in T])), 'shape', one, 2, 0)):
        say(f'{name}: photos cut, faults, words', not x and n == cuts and len(L) == faults and all(q['reason'] == R[why] for q in L) and L[0]['photo'] == photo and all(q['message'] in o and d not in q['message'] and q['file'] for q in L), n, L[0]['message'] if L else 'none', x)
    say('six reasons, and nothing else is a data fault: a table without scenes, a wrong word in the name list and an unknown ply are crashes', len(R) == 6 and 'scene names not found' in road('z', table('scene', lambda T: T[1:]))[0] and foot('z', lambda s: open(f'{s}/raw_pcd.ply', 'r+b').write(b'ply\nformat ascii 1.0           '))[0] != '' and 'no sample token' in road('z2', lambda w: None, 'one city')[0])


TESTS = dict(files=t_files, sizes=t_sizes, clouds=t_clouds, street=t_shift, room=functools.partial(t_shift, kind='room'), cars=t_cars, fitmask=t_fitmask, rules=t_rules, edges=t_edges, dry=t_dry, faults=t_faults)


def selftest(*names):
    if not names:                              # every part in a process of its own
        with ThreadPoolExecutor(int(os.environ.get('X6_JOBS', 6))) as ex:
            t = time.time(); L = list(ex.map(lambda n: (time.time(), subprocess.run([sys.executable, os.path.abspath(__file__), 'selftest', n], capture_output=True, text=True), time.time()), TESTS)); [print(f'== {n}, {b-a:.0f} s\n{o.stdout}{o.stderr}', end='') for n, (a, o, b) in zip(TESTS, L)]; T = [x for _, o, _ in L for x in o.stdout.splitlines()]; bad = [n for n, (_, o, _) in zip(TESTS, L) if o.returncode]; print(f"parts {len(TESTS)}, checks ok {sum(x[:5] == 'ok   ' for x in T)}, failed {sum(x[:5] == 'FAIL ' for x in T)}, parts with a failure: {bad or 'none'}, {time.time()-t:.0f} s"); return len(bad)
    bad = []

    def say(name, ok, *a):
        print('ok  ' if ok else 'FAIL', name, *a, flush=True); bad.append(name) if not ok else None
    for n in names:
        with tempfile.TemporaryDirectory() as d:
            TESTS[n](say, d)
    return len(bad)


def main(argc, *argv):
    cv2.setNumThreads(1); m = argv[1] if argc > 1 else ''; run = dict(cut=make_cuts, truth=make_truth, dry=dry, ruler=no_ruler, selftest=selftest).get(m)
    if not run:
        print(__doc__); return 2
    stop(m != 'truth' or argv[4:5] != ('none',), 'without masks nothing is measured'); return run(*argv[2:]) or 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
