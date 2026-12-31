"""Data of the JEPA bench: ARKitScenes photos (280 x 210) with metric depth and pose pairs, plus NYUv2 and iBims-1 for a zero-shot read.

  python -m research_reset.jepa_r2.data download      resumable; the byte cap persists across runs.  Ends by freezing the manifest; a frozen set is never changed
  python -m research_reset.jepa_r2.data refreeze      the same after a deliberate change of the plan: drops the old manifest first
  python -m research_reset.jepa_r2.data check         counts, leakage, every file against its frozen hash, pair count, loading speed
  python -m research_reset.jepa_r2.data g1            gate G1: photo 2 warped into photo 1 with our depth, K, R, t
  python -m research_reset.jepa_r2.data laser         gate: laser depth of the test photos sits on the photo's pixels, against shifted controls

Source files (github.com/apple/ARKitScenes, DATA.md and raw/README.md), per video under raw/<fold>/<video>/:
  lowres_wide.zip             RGB 256 x 192, 60 Hz
  lowres_depth.zip            iPad LiDAR depth, 256 x 192, uint16 mm, same timestamps
  lowres_wide_intrinsics.zip  one .pincam per photo: width height fx fy cx cy
  lowres_wide.traj            about 10 Hz: time, axis-angle, translation.  These are WORLD -> CAMERA (Apple's TrajStringToMatrix names them w_to_p and
                              inverts them to get the camera pose), camera x right, y down, z forward
  highres_depth.zip           laser-scan depth 1920 x 1440, uint16 mm, only for videos of the upsampling split
  wide_intrinsics.zip         camera of the laser depth; must equal 7.5 x the 256 x 192 camera (fetch_video refuses a photo that is 0.05 px off)

Visit rule (allowed_visit): bucket_of('ARKitScenes', visit) in 80-89 and, per video, cohort.firewall() is None.  Visits without an id are refused.

Upright frames: the image is rotated by k * 90 degrees (prep.arkit.rotate_upright) and the camera axes with it, X' = Q X, so world -> camera becomes
Q [R | t].  Then a centred 4:3 crop and a resize to 280 x 210.  A portrait video keeps its middle 192 x 144 pixels.
K maps to continuous pixel coordinates (centre of pixel j is j + 0.5); .pincam values are read as such (+-0.5 source pixel is not documented)."""
from __future__ import annotations

import collections
import concurrent.futures as cf
import csv
import hashlib
import io
import json
import re
import shutil
import struct
import threading
import time
import zipfile
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch

from research_reset.jepa_r2 import config

H, W = config.H, config.W
ARKIT = 'https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1'
HF = 'https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation/resolve/main'
CAP = 3_900_000_000                          # bytes, below the 4 GB of the brief
N_TEST, N_DEV, N_TRAIN, N_SCARCE = 40, 30, 47, 12     # visits; the allowed pool is 117, 55 of them with laser depth
FIRST_TEST, FIRST_DEV = 30, 20               # the first freeze: these visits keep their split, the others came out of train
TRAIN_FRAMES = 7200
DEV_FRAMES, TEST_FRAMES = 10, 10             # per visit
BURST, VIDEOS_PER_VISIT = 10, 3
PAIR_T, PAIR_DEG = (0.1, 1.0), 25.0
MIN_PAIRS_PER_VISIT, MIN_PAIRS = 50, 20000
PREP_VERSION = 2                             # raise it when fetch_video writes different files or records
FRAMES, MANIFEST = config.DATA / 'frames.jsonl', config.DATA / 'manifest.json'
NYU_SCENES = config.CAMPAIGN / 'manifests/nyu_scenes.json'      # field `scenes` of nyu_depth_v2_labeled.mat; photo id = 0-based position
MEAN, STD = np.float32(config.MEAN), np.float32(config.STD)


class DataError(RuntimeError):
    """The set on disk is not the one that was planned or frozen."""


class Unusable(DataError):
    """This video can never fill its quota (file absent at the source, too few stamps).  Network faults are not this."""


# Camera axes after np.rot90(image, k), k = prep.arkit.ROT_K[sky]
ROLL = {'Up': np.eye(3), 'Down': np.diag([-1.0, -1.0, 1.0]),
        'Left': np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]),            # clockwise: (u', v') = (H - v, u)
        'Right': np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])}           # counter-clockwise: (u', v') = (v, W - u)


# ------------------------------------------------------------------------------------------------ one frame
def nearest_resize(a, h, w):
    r = ((np.arange(h) + 0.5) * a.shape[0] / h).astype(int)
    c = ((np.arange(w) + 0.5) * a.shape[1] / w).astype(int)
    return a[r][:, c]


def fit(img, K, interpolation=None):
    """Centred 4:3 crop and resize to (H, W).  Without `interpolation`: nearest pixel centre (depth).  -> image, K."""
    h, w = img.shape[:2]
    ch, cw = (h, h * W // H) if w * H > h * W else (w * H // W, w)
    y, x = (h - ch) // 2, (w - cw) // 2
    img = img[y:y + ch, x:x + cw]
    K = np.array([[W / cw, 0, -x * W / cw], [0, H / ch, -y * H / ch], [0, 0, 1]]) @ K
    out = nearest_resize(img, H, W) if interpolation is None else cv2.resize(img, (W, H), interpolation=interpolation)
    return out, K


def upright(rgb, depth, K, E, sky):
    """Rotate photo, depth, K (continuous pixels) and world -> camera E (3 x 4) together."""
    from research_reset.prep.arkit import rotate_upright
    half = np.array([[0, 0, 0.5], [0, 0, 0.5], [0, 0, 0]])
    rgb, depth, _, K = rotate_upright(rgb, depth, depth > 0, np.asarray(K, float) - half, sky)
    return rgb, depth, np.asarray(K, float) + half, None if E is None else ROLL[sky] @ E


def relative_pose(E1, E2):
    """World -> camera E1, E2 (..., 3, 4) -> R, t with X2 = R X1 + t."""
    R = E2[..., :3] @ np.swapaxes(E1[..., :3], -1, -2)
    return R, E2[..., 3] - (R @ E1[..., 3:])[..., 0]


def read_traj(text):
    a = np.array([[float(x) for x in line.split()] for line in text.splitlines() if line.strip()])
    return a[:, 0], np.stack([np.hstack([cv2.Rodrigues(r[1:4])[0], r[4:7, None]]) for r in a])


# ------------------------------------------------------------------------------------------------ download
def allowed_visit(visit, video):
    """The mandatory exclusions: E038 train and holdout live in buckets 0-79, dev-estimate in 90-99, V6 confirm/final behind firewall()."""
    from research_reset.vodepth import cohort
    return visit.isdigit() and 80 <= cohort.bucket_of('ARKitScenes', visit) <= 89 and cohort.firewall('ARKitScenes', visit, {'video': video}) is None


def make_store():
    from research_reset.prep import net

    class Store(net.Store):                  # one byte budget for all threads
        def __init__(self, *a):
            self.lock, self.local = threading.RLock(), threading.local()
            super().__init__(*a)

        def charge(self, n):
            with self.lock:
                super().charge(n)

        def record(self, **kw):
            with self.lock:
                super().record(**kw)

        def _get(self, *a, **kw):
            if not hasattr(self.local, 'session'):
                import requests
                self.local.session = requests.Session()
                self.local.session.headers.update(net.UA)
            return super()._get(*a, **kw)

        session = property(lambda self: self.local.session, lambda self, v: setattr(self.local, 'session', v))

    return Store(config.DATA, CAP)


def ledger(store, **kw):
    with store.lock, open(config.SCRATCH / 'downloads.jsonl', 'a') as f:
        f.write(json.dumps({'t': time.strftime('%Y-%m-%d %H:%M:%S'), **kw}) + '\n')


class Members:
    """Members of a remote zip by timestamp; one range request per member."""

    def __init__(self, store, url):
        from research_reset.prep import net
        self.store, self.url, self.bytes, self.n = store, url, 0, 0
        z = net.RemoteZip(store, url)
        self.directory = z.f.size - z.z.start_dir
        self.size = z.f.size
        self.info = {round(float(i.filename.rsplit('_', 1)[1].rsplit('.', 1)[0]), 3): i for i in z.z.infolist() if not i.is_dir()}
        self.stamps = np.array(sorted(self.info))

    def near(self, t):
        """The stamp within 1.5 ms of t (Apple's loader allows 1 ms of rounding), or None."""
        s = self.stamps[np.abs(self.stamps - t).argmin()]
        return float(s) if abs(s - t) < 0.0015 else None

    def read(self, stamp):
        i = self.info[round(stamp, 3)]
        end = min(i.header_offset + 30 + len(i.filename.encode()) + 128 + i.compress_size, self.size)
        b = self.store.get_range(self.url, i.header_offset, end)
        name, extra = struct.unpack('<HH', b[26:30])
        body = b[30 + name + extra:][:i.compress_size]
        data = zlib.decompress(body, -15) if i.compress_type == 8 else body
        if b[:4] != b'PK\3\4' or zlib.crc32(data) != i.CRC:
            raise IOError(f'{self.url} {i.filename}: bad member')
        self.bytes += len(b)
        self.n += 1
        self.store.record(url=self.url, member=i.filename, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        return data

    def done(self):
        ledger(self.store, asset=self.url, members=self.n, bytes=self.bytes + self.directory, licence='ARKitScenes (accepted by the owner 2026-12-20)',
               dest=str(config.DATA / 'frames'))


def pick_bursts(E, n):
    """n trajectory indices in bursts of BURST spread over the video, by pose only: the next photo of a burst is the first pose that moved 0.08 m or
    turned 8 degrees, or 1 s later."""
    out, starts = set(), max(1, -(-n // BURST))
    centre = -np.einsum('nji,nj->ni', E[:, :, :3], E[:, :, 3])
    for s in np.linspace(0, len(E), starts, endpoint=False).astype(int):
        i, got = int(s), 0
        while i < len(E) and got < BURST and len(out) < n:
            if i not in out:
                out.add(i)
                got += 1
            j = i + 1
            while j < min(len(E), i + 10):
                turn = np.degrees(np.arccos(np.clip((np.trace(E[j, :, :3] @ E[i, :, :3].T) - 1) / 2, -1, 1)))
                if turn >= 8 or np.linalg.norm(centre[j] - centre[i]) >= 0.08:
                    break
                j += 1
            i = j
    rest = [i for i in range(len(E)) if i not in out]                     # a still camera ends its bursts early: fill up evenly
    out |= {rest[k * len(rest) // (n - len(out))] for k in range(n - len(out))} if len(out) < n else set()
    if len(out) != n:
        raise Unusable(f'{len(out)} poses chosen, {n} wanted')
    return sorted(out)


def write_png(path, img):
    if not cv2.imwrite(str(path), img):
        raise OSError(f'could not write {path}')


def cached(path, key):
    """Rows of a finished video, only if it was made for exactly this job; a mismatch means it is made again."""
    if path.exists():
        old = json.loads(path.read_text())
        if isinstance(old, dict) and old['key'] == key and all((config.DATA / 'frames' / f).exists() for r in old['rows'] for f in files_of(r)):
            return old['rows']
    return None


def files_of(row):
    return [f"{row['id']}_{s}.png" for s in (('rgb', 'd', 'l') if row['gt'] == 'laser' else ('rgb', 'd'))]


def fetch_video(store, job):
    """Download the chosen photos of one video, write them upright at 280 x 210, return their records (cached in done/<video>.json)."""
    done = config.DATA / 'done' / f"{job['video']}.json"
    key = {**job, 'gt': 'laser' if job['split'] == 'test' else 'lidar', 'prep': PREP_VERSION}
    rows = cached(done, key)
    if rows is not None:
        return rows
    done.unlink(missing_ok=True)
    shutil.rmtree(config.DATA / 'frames' / job['video'], ignore_errors=True)
    base = f"{ARKIT}/raw/{job['fold']}/{job['video']}"
    try:
        raw = store.get_bytes(base + '/lowres_wide.traj', note='poses')
        ledger(store, asset=base + '/lowres_wide.traj', bytes=len(raw), licence='ARKitScenes', dest='frames.jsonl')
        names = ['lowres_wide', 'lowres_depth', 'lowres_wide_intrinsics'] + (['highres_depth', 'wide_intrinsics'] if job['split'] == 'test' else [])
        members = [Members(store, f'{base}/{a}.zip') for a in names]
    except OSError as e:
        if re.search(r'HTTP 40[34]', str(e)):
            raise Unusable(f"{job['video']}: a file is absent at the source") from e
        raise
    ts, E = read_traj(raw.decode())
    rgb, lidar, pin, laser, wide = members + [None] * (5 - len(members))
    cand = [(float(t), None) for t in laser.stamps] if laser else list(zip(ts, E))
    cand = [(t, e, [m.near(t) for m in members]) for t, e in cand]
    cand = [c for c in cand if None not in c[2]]
    if len(cand) < job['n']:
        raise Unusable(f"{job['video']}: {len(cand)} usable stamps, {job['n']} wanted")
    if job['split'] == 'train':
        idx = pick_bursts(np.stack([c[1] for c in cand]), job['n'])
    else:
        idx = ((np.arange(job['n']) + 0.5) * len(cand) / job['n']).astype(int)

    out, rows = config.DATA / 'frames' / job['video'], []
    out.mkdir(parents=True, exist_ok=True)
    for i in idx:
        t, e, s = cand[i]
        im = cv2.imdecode(np.frombuffer(rgb.read(s[0]), np.uint8), cv2.IMREAD_COLOR)
        d = cv2.imdecode(np.frombuffer(lidar.read(s[1]), np.uint8), cv2.IMREAD_UNCHANGED)
        w, h, fx, fy, cx, cy = map(float, pin.read(s[2]).split())
        if im.shape[:2] != (h, w) or d.shape != (h, w) or d.dtype != np.uint16:
            raise ValueError(f"{job['video']} {t}: photo {im.shape}, depth {d.shape} {d.dtype}, pincam {w}x{h}")
        K0 = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        im, d, K1, e = upright(im, d, K0, e, job['sky'])
        im, K = fit(im, K1, cv2.INTER_CUBIC)
        d, _ = fit(d, K1)
        name = f"{job['video']}/{s[0]:.3f}"
        if laser:
            big = cv2.imdecode(np.frombuffer(laser.read(s[3]), np.uint8), cv2.IMREAD_UNCHANGED)
            cam = np.array([float(x) for x in wide.read(s[4]).split()])
            gap = float(np.abs(cam[2:] * w / cam[0] - [fx, fy, cx, cy]).max())
            if big.dtype != np.uint16 or big.shape != (cam[1], cam[0]) or cam[0] * h != cam[1] * w or gap > 0.05:
                raise DataError(f"{job['video']} {t}: laser depth {big.shape} {big.dtype}, camera {cam}, {gap:.3f} px from the photo's camera")
            big = np.rot90(big, {'Up': 0, 'Left': -1, 'Down': 2, 'Right': 1}[job['sky']])
            write_png(config.DATA / 'frames' / f'{name}_l.png', d)               # iPad LiDAR, for reference
            d, _ = fit(big, np.eye(3))
        write_png(config.DATA / 'frames' / f'{name}_rgb.png', im)
        write_png(config.DATA / 'frames' / f'{name}_d.png', d)
        rows.append({'id': name, 'split': job['split'], 'group': job['visit'], 'video': job['video'], 'sky': job['sky'], 'scarce': job['scarce'],
                     'gt': 'laser' if laser else 'lidar', 'K': np.round(K, 5).tolist(), 'E': None if e is None else np.round(e, 8).tolist(),
                     'valid': round(float((d > 0).mean()), 4), **({'camera_gap_px': round(gap, 5)} if laser else {})})
    for m in members:
        m.done()
    if len({r['id'] for r in rows}) != job['n']:
        raise DataError(f"{job['video']}: {len(rows)} photos written, {job['n']} wanted")
    done.parent.mkdir(exist_ok=True)
    done.write_text(json.dumps({'key': key, 'rows': rows}))
    return rows


def plan(rows):
    """Splits by visit from raw/metadata.csv rows, in hash order.  -> one list per visit of candidate videos, each with the quota n of the visit."""
    from research_reset.prep.net import deterministic_pick as pick
    visits = collections.defaultdict(list)
    for r in rows:
        if r['sky_direction'] in ROLL and allowed_visit(r['visit_id'], r['video_id']):
            visits[r['visit_id']].append(r)
    laser = {v: [r for r in rs if r['is_in_upsampling'] == 'True'] for v, rs in visits.items()}
    by_test = pick([v for v in visits if laser[v]], str, len(visits), 'jepa-test')
    test = by_test[:FIRST_TEST]
    rest = pick([v for v in visits if v not in test], str, len(visits), 'jepa-dev')
    dev, rest = rest[:FIRST_DEV], rest[FIRST_DEV:]
    test += [v for v in by_test if v in rest][:N_TEST - FIRST_TEST]
    rest = [v for v in rest if v not in test]
    dev, train = dev + rest[:N_DEV - FIRST_DEV], rest[N_DEV - FIRST_DEV:][:N_TRAIN]
    if (len(test), len(dev), len(train)) != (N_TEST, N_DEV, N_TRAIN):
        raise DataError(f'the allowed pool gives test {len(test)}, dev {len(dev)}, train {len(train)}')
    scarce, jobs = pick(train, str, N_SCARCE, 'jepa-scarce'), []
    for split, vs in (('test', test), ('dev', dev), ('train', train)):
        for k, v in enumerate(vs):
            n = {'dev': DEV_FRAMES, 'test': TEST_FRAMES, 'train': TRAIN_FRAMES * (k + 1) // len(vs) - TRAIN_FRAMES * k // len(vs)}[split]
            jobs.append([{'split': split, 'visit': v, 'video': r['video_id'], 'fold': r['fold'], 'sky': r['sky_direction'], 'scarce': v in scarce, 'n': n}
                         for r in pick(laser[v] if split == 'test' else visits[v], lambda r: r['video_id'], 99, 'jepa-video')])
    return jobs


def fetch_visit(store, jobs):
    """Fill the quota of one visit from its first usable videos (train up to VIDEOS_PER_VISIT, else one).  Only an Unusable video is replaced, which is
    a property of the source; a network fault fails the run, so a retry cannot give another set."""
    rejected = {}
    while True:
        use = [j for j in jobs if j['video'] not in rejected][:VIDEOS_PER_VISIT if jobs[0]['split'] == 'train' else 1]
        if not use:
            raise DataError(f"visit {jobs[0]['visit']}: no usable video {rejected}")
        rows = []
        for k, job in enumerate(use):
            share = job['n'] * (k + 1) // len(use) - job['n'] * k // len(use)
            try:
                rows += fetch_video(store, {**job, 'n': share})
            except Unusable as e:
                rejected[job['video']] = str(e)
                break
        else:
            return rows, list(rejected.values())


GROUPING = {'train': 'visit', 'dev': 'visit', 'test': 'visit', 'nyu': 'scene (field `scenes` of the official labelled file)',
            'ibims': 'photo: the archive names no scene, so photos of one place may count as separate groups'}


def fetch_benchmark(store, split, name):
    """NYUv2 / iBims-1 in MoGe's evaluation format -> the same records."""
    scenes = json.loads(NYU_SCENES.read_text())['scenes'] if split == 'nyu' else None
    done = config.DATA / 'done' / f'{split}.json'
    key = {'split': split, 'archive': name, 'prep': PREP_VERSION, 'grouping': GROUPING[split]}
    rows = cached(done, key)
    if rows is not None:
        return rows
    url, zp = f'{HF}/{name}.zip', config.DATA / f'{name}.zip'
    store.get_file(url, zp, note='MoGe evaluation set')
    ledger(store, asset=url, bytes=zp.stat().st_size, licence='see the dataset card', dest=str(config.DATA / 'frames' / split))
    rows = []
    with zipfile.ZipFile(zp) as z:
        names = set(z.namelist())
        for m in sorted(n for n in names if n.endswith('/meta.json')):
            d = m[:-len('meta.json')]
            image = next(d + f for f in ('image.jpg', 'image.png') if d + f in names)
            im = cv2.imdecode(np.frombuffer(z.read(image), np.uint8), cv2.IMREAD_COLOR)
            depth = decode_log_depth(z.read(d + 'depth.png'))
            h, w = im.shape[:2]
            assert depth.shape == (h, w), (m, depth.shape, im.shape)
            K = np.diag([w, h, 1.0]) @ np.array(json.loads(z.read(m))['intrinsics'], float)
            im, K1 = fit(im, K, cv2.INTER_AREA)
            depth, _ = fit(depth, K)
            mm = np.where(np.isfinite(depth) & (depth < 65), depth * 1000, 0).round().astype(np.uint16)
            fid = f"{split}/{d.rstrip('/').split('/', 1)[1].replace('/', '__')}"
            p = config.DATA / 'frames' / fid
            p.parent.mkdir(parents=True, exist_ok=True)
            write_png(f'{p}_rgb.png', im)
            write_png(f'{p}_d.png', mm)
            rows.append({'id': fid, 'split': split, 'group': scenes[int(fid.split('/')[1])] if scenes else fid.split('/')[1], 'video': None, 'sky': 'Up', 'scarce': False, 'gt': name, 'K': np.round(K1, 5).tolist(),
                         'E': None, 'valid': round(float((mm > 0).mean()), 4)})
    done.parent.mkdir(exist_ok=True)
    done.write_text(json.dumps({'key': key, 'rows': rows}))
    zp.unlink()
    return rows


def decode_log_depth(data):
    """moge/utils/io.py read_depth: 0 unknown, 65535 infinite, else log scale between the PNG text fields near and far."""
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    near, far = float(im.info['near']), float(im.info['far'])
    q = np.array(im)
    x = (q.astype(np.float64) - 1) / 65533
    d = near ** (1 - x) * far ** x * float(im.info.get('unit', 1))
    d[q == 0], d[q == 65535] = np.nan, np.inf
    return d


def validate(rows):
    """Raises DataError unless the rows are a sound set: called before a freeze and at every load."""
    def need(ok, what):
        if not ok:
            raise DataError(what)
    need(len({r['id'] for r in rows}) == len(rows), 'a photo id occurs twice')
    need(all(r['split'] in GROUPING for r in rows), 'unknown split')
    need(all(r['split'] == 'train' for r in rows if r['scarce']), 'a scarce photo is outside train')
    need(all(r['gt'] == ('laser' if r['split'] == 'test' else 'lidar') for r in rows if r['split'] in ('train', 'dev', 'test')), 'wrong depth source')
    for k in ('group', 'video'):
        of = collections.defaultdict(set)
        for r in rows:
            if r['split'] in ('train', 'dev', 'test'):
                of[r[k]].add((r['split'], r['scarce']))
        need(all(len(v) == 1 for v in of.values()), f'a {k} is in two splits (or partly scarce)')


def check_quotas(rows, jobs):
    """The rows are the planned visits, with the planned number of photos each, all allowed, and enough pose pairs."""
    want = {(j[0]['split'], j[0]['visit'], j[0]['scarce']): j[0]['n'] for j in jobs}
    have = collections.Counter((r['split'], r['group'], r['scarce']) for r in rows if r['video'])
    if dict(have) != want:
        raise DataError(f'photos per visit differ from the plan: {[k for k in set(want) | set(have) if want.get(k) != have.get(k)][:5]}')
    if not all(allowed_visit(r['group'], r['video']) for r in rows if r['video']):
        raise DataError('an excluded visit is in the set')
    train = [r for r in rows if r['split'] == 'train']
    pairs = pose_pairs(train)
    per = collections.Counter(train[i]['group'] for i in pairs[:, 0])
    low = {r['group']: per[r['group']] for r in train if per[r['group']] < MIN_PAIRS_PER_VISIT}
    if low or len(pairs) < MIN_PAIRS:
        raise DataError(f'{len(pairs)} pairs; visits with too few: {low}')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inventory(rows):
    """One hash over the name and content of every image file of the set."""
    names = sorted(f for r in rows for f in files_of(r))
    h = hashlib.sha256()
    for n, d in zip(names, _POOL.map(lambda n: sha256(config.DATA / 'frames' / n), names)):
        h.update(f'{n} {d}\n'.encode())
    return h.hexdigest()


def freeze(rows, **extra):
    """Write frames.jsonl, manifest.json and its .sha256.  The manifest holds only what defines the set."""
    validate(rows)
    rows = sorted(rows, key=lambda r: (r['split'], r['group'], r['id']))
    splits = {}
    for r in rows:
        if r['video']:
            splits.setdefault(r['split'], {}).setdefault(r['group'], {}).setdefault(r['video'], []).append(r['id'].split('/')[1])
    FRAMES.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    MANIFEST.write_text(json.dumps({
        'rule': allowed_visit.__doc__, 'source': ARKIT, 'frames_sha256': sha256(FRAMES), 'files_sha256': inventory(rows), 'grouping': GROUPING, 'counts': counts(rows),
        'scarce_visits': sorted({r['group'] for r in rows if r['scarce']}), 'splits': splits, **extra}))
    Path(f'{MANIFEST}.sha256').write_text(sha256(MANIFEST) + '\n')


def manifest_digest():
    """Short hex identity of the frozen set.  Raises when the manifest or frames.jsonl is not the frozen one (images: see `check`)."""
    try:
        full = sha256(MANIFEST)
        ok = Path(f'{MANIFEST}.sha256').read_text().strip() == full and json.loads(MANIFEST.read_text())['frames_sha256'] == sha256(FRAMES)
    except FileNotFoundError as e:
        raise DataError('no frozen data set: run `python -m research_reset.jepa_r2.data download`') from e
    if not ok:
        raise DataError('manifest.json or frames.jsonl changed after the freeze')
    return full[:16]


def download(refreeze=False):
    config.DATA.mkdir(parents=True, exist_ok=True)
    store = make_store()
    meta = config.DATA / 'metadata.csv'
    if not meta.exists():
        store.get_file(ARKIT + '/raw/metadata.csv', meta, note='raw listing')
        ledger(store, asset=ARKIT + '/raw/metadata.csv', bytes=meta.stat().st_size, licence='ARKitScenes', dest=str(meta))
    with open(meta) as f:
        jobs = plan(list(csv.DictReader(f)))
    identity = hashlib.sha256(json.dumps([PREP_VERSION, GROUPING, VIDEOS_PER_VISIT, BURST, jobs]).encode()).hexdigest()
    if MANIFEST.exists() and not refreeze:
        if json.loads(MANIFEST.read_text()).get('plan_sha256') != identity:
            raise DataError('the plan differs from the frozen set; use `refreeze` if that is intended')
        print('already frozen:', manifest_digest())
        return
    MANIFEST.unlink(missing_ok=True)
    rows, rejected = [], []
    with cf.ThreadPoolExecutor(12) as pool:
        futures = [pool.submit(fetch_visit, store, j) for j in jobs]
        for n, f in enumerate(cf.as_completed(futures), 1):
            r, p = f.result()
            rows += r
            rejected += p
            if n % 10 == 0:
                print(f"{n}/{len(jobs)} visits, {len(rows)} photos, {store.state['bytes'] / 1e9:.2f} GB", flush=True)
    for split, name in (('nyu', 'NYUv2'), ('ibims', 'iBims-1')):
        rows += fetch_benchmark(store, split, name)
    check_quotas(rows, jobs)
    freeze(rows, metadata_sha256=sha256(meta), plan_sha256=identity, rejected_videos=sorted(rejected))
    keep = {r['id'].split('/')[0] for r in rows}
    for d in (config.DATA / 'frames').iterdir():                          # videos an earlier plan had
        if d.name not in keep:
            shutil.rmtree(d)
            (config.DATA / 'done' / f'{d.name}.json').unlink(missing_ok=True)
    (config.CAMPAIGN / 'manifests').mkdir(parents=True, exist_ok=True)
    for suffix in ('', '.sha256'):
        shutil.copyfile(f'{MANIFEST}{suffix}', config.CAMPAIGN / f'manifests/jepa_data_manifest.json{suffix}')
    print(json.dumps(counts(rows)), f"{store.state['bytes'] / 1e9:.3f} GB", rejected, manifest_digest())


def counts(rows):
    out = {}
    for s in ('train', 'train_scarce', 'dev', 'test', 'nyu', 'ibims'):
        r = [x for x in rows if x['split'] == s or (s == 'train_scarce' and x['scarce'])]
        out[s] = {'visits': len({x['group'] for x in r}), 'videos': len({x['video'] for x in r if x['video']}), 'photos': len(r),
                  'gt': sorted({x['gt'] for x in r}), 'sky': dict(collections.Counter(x['sky'] for x in r))}
    return out


# ------------------------------------------------------------------------------------------------ loading
_ROWS = {}
_POOL = cf.ThreadPoolExecutor(6)


def rows_of(split):
    """Rows of the frozen set; read again (and validated) whenever a file on disk changed."""
    try:
        stamp = [(p.stat().st_mtime_ns, p.stat().st_size) for p in (FRAMES, MANIFEST)]
    except FileNotFoundError:
        stamp = None
    if stamp is None or _ROWS.get('stamp') != stamp:
        _ROWS.clear()
        manifest_digest()
        rows = [json.loads(line) for line in FRAMES.read_text().splitlines()]
        validate(rows)
        _ROWS.update(stamp=stamp, rows=rows)
    if split == 'train_scarce':
        return [r for r in _ROWS['rows'] if r['split'] == 'train' and r['scarce']]
    return [r for r in _ROWS['rows'] if r['split'] == split]


def read_rgb(row):
    return cv2.imread(str(config.DATA / 'frames' / f"{row['id']}_rgb.png"), cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float32) / 255


def read_depth(row, suffix='d'):
    """Metres, 0 where unknown or outside [MIN_DEPTH, MAX_DEPTH]."""
    d = cv2.imread(str(config.DATA / 'frames' / f"{row['id']}_{suffix}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
    return np.where((d >= config.MIN_DEPTH) & (d <= config.MAX_DEPTH), d, 0).astype(np.float32)


def normalise(im):
    return torch.from_numpy(((im - MEAN) / STD).transpose(2, 0, 1).astype(np.float32))


def jitter(im, rng):
    """Brightness, contrast and saturation, each times 0.8-1.2."""
    b, c, s = rng.uniform(0.8, 1.2, 3).astype(np.float32)
    im = im * b
    grey = im @ np.float32([0.299, 0.587, 0.114])
    im = (im - grey.mean()) * c + grey.mean()
    grey = (im @ np.float32([0.299, 0.587, 0.114]))[..., None]
    return np.clip((im - grey) * s + grey, 0, 1)


def zoom_flip(im, depth, K, z, ax, ay, flip):
    """Scale by z about the photo and place it in the (H, W) window; ax, ay in [0, 1] choose the offset.  z > 1 crops; z < 1 leaves a border filled with the
    ImageNet mean and without depth.  Then an optional mirror.  Depth values do not change: K carries the zoom."""
    x, y = (W - z * W) * ax, (H - z * H) * ay
    # continuous u' = z u + x; OpenCV works on indices (centre - 0.5)
    M = np.float64([[z, 0, x + (z - 1) / 2], [0, z, y + (z - 1) / 2]])
    im = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=[float(m) for m in MEAN])
    depth = cv2.warpAffine(depth, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    K = np.array([[z, 0, x], [0, z, y], [0, 0, 1]]) @ K
    if flip:
        im, depth = im[:, ::-1], depth[:, ::-1]
        K = K.copy()
        K[0, 2] = W - K[0, 2]
    return im, depth, K


def collate(samples):
    im, depth, K = zip(*samples)
    depth = torch.from_numpy(np.stack(depth).astype(np.float32))
    return {'image': torch.stack([normalise(x) for x in im]), 'depth': depth, 'valid': depth > 0, 'K': torch.from_numpy(np.stack(K).astype(np.float32))}


class LabelledSampler:
    """Photos drawn uniformly, without repeats inside a batch; everything random depends on (seed, step) only."""

    def __init__(self, split='train', batch=config.BATCH, seed=config.SEED):
        assert split in ('train', 'train_scarce'), split
        self.rows, self.n, self.seed = rows_of(split), batch, seed

    def batch(self, step):
        rng = np.random.default_rng([self.seed, 1, step])
        pick = rng.choice(len(self.rows), self.n, replace=False)
        return collate(list(_POOL.map(self._one, pick, rng.integers(2 ** 62, size=self.n))))

    def _one(self, i, seed):
        r, rng = self.rows[i], np.random.default_rng(seed)
        z = float(np.exp(rng.uniform(np.log(0.8), np.log(1.25))))
        im, d, K = zoom_flip(read_rgb(r), read_depth(r), np.array(r['K']), z, *rng.uniform(size=2), rng.random() < 0.5)
        return jitter(im, rng), d, K


def pose_pairs(rows):
    """Ordered pairs (i, j) of rows of one video, camera centres 0.1-1.0 m apart, rotation <= 25 degrees.  Depth is never read."""
    by, out = collections.defaultdict(list), []
    for i, r in enumerate(rows):
        by[r['video']].append(i)
    for idx in by.values():
        idx = np.array(idx)
        E = np.array([rows[i]['E'] for i in idx])
        R, t = relative_pose(E[:, None], E[None])
        dist = np.linalg.norm(t, axis=-1)                                 # |t| is the distance between the camera centres
        deg = np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
        a, b = np.nonzero((dist >= PAIR_T[0]) & (dist <= PAIR_T[1]) & (deg <= PAIR_DEG))
        out.append(np.stack([idx[a], idx[b]], 1))
    return np.concatenate(out)


class PairSampler:
    """A visit uniformly, then one of its pairs uniformly.  Colour jitter only, separate for the two photos; clean1 and clean2 are the
    same photos without it, for losses that compare colours between the photos."""

    def __init__(self, batch=config.PAIR_BATCH, seed=config.SEED, split='train'):
        self.rows, self.n, self.seed = rows_of(split), batch, seed            # 'train_scarce': pairs from the labelled visits only
        self.pairs = pose_pairs(self.rows)
        group = np.array([self.rows[i]['group'] for i in self.pairs[:, 0]])
        self.by_visit = [np.nonzero(group == g)[0] for g in sorted(set(group))]

    def choose(self, step, n=None):
        rng = np.random.default_rng([self.seed, 2, step])
        return [self.pairs[rng.choice(self.by_visit[rng.integers(len(self.by_visit))])] for _ in range(n or self.n)], rng

    def batch(self, step):
        pairs, rng = self.choose(step)
        flat = [i for p in pairs for i in p]
        seeds = rng.integers(2 ** 62, size=len(flat))

        def one(i, s):
            im = read_rgb(self.rows[i])
            return normalise(jitter(im, np.random.default_rng(s))), normalise(im)
        im, clean = zip(*_POOL.map(one, flat, seeds))
        return {'image1': torch.stack(im[::2]), 'image2': torch.stack(im[1::2]), 'clean1': torch.stack(clean[::2]), 'clean2': torch.stack(clean[1::2]),
                **self.geometry(pairs)}

    def geometry(self, pairs):
        a, b = ([self.rows[p[k]] for p in pairs] for k in (0, 1))
        R, t = relative_pose(np.array([r['E'] for r in a]), np.array([r['E'] for r in b]))
        out = {'K1': [r['K'] for r in a], 'K2': [r['K'] for r in b], 'R': R, 't': t}
        return {k: torch.from_numpy(np.asarray(v, np.float32)) for k, v in out.items()}


def eval_batches(split, batch=config.BATCH):
    """Fixed order, no augmentation.  dev, nyu, ibims, test; test depth is the laser scan."""
    assert split in ('dev', 'test', 'nyu', 'ibims'), split
    rows = rows_of(split)
    for s in range(0, len(rows), batch):
        part = rows[s:s + batch]
        yield {**collate(list(_POOL.map(lambda r: (read_rgb(r), read_depth(r), np.array(r['K'])), part))), 'id': [r['id'] for r in part], 'group': [r['group'] for r in part]}


# ------------------------------------------------------------------------------------------------ checks
def check():
    digest = manifest_digest()
    rows = [r for s in GROUPING for r in rows_of(s)]
    if inventory(rows) != json.loads(MANIFEST.read_text())['files_sha256']:
        raise DataError('an image file differs from the frozen set')
    with open(config.DATA / 'metadata.csv') as f:
        listing = list(csv.DictReader(f))
    check_quotas(rows, plan(listing))
    visit = {r['video_id']: r['visit_id'] for r in listing}
    if any(visit[r['video']] != r['group'] for r in rows if r['video']):
        raise DataError('a video is filed under another visit')

    def look(r):
        im, d = read_rgb(r), read_depth(r)
        if im.shape != (H, W, 3) or d.shape != (H, W):
            raise DataError(r['id'])
        return float((d > 0).mean()), float(np.median(d[d > 0])) if (d > 0).any() else np.nan
    stats = list(_POOL.map(look, rows))
    report = {'manifest_digest': digest, 'counts': counts(rows)}
    for s in ('train', 'dev', 'test', 'nyu', 'ibims'):
        a = np.array([x for x, r in zip(stats, rows) if r['split'] == s])
        report[s] = {'mean_valid': round(float(a[:, 0].mean()), 3), 'photos_without_depth': int((a[:, 0] == 0).sum()), 'median_depth_m': round(float(np.nanmedian(a[:, 1])), 2)}
    ps, ls = PairSampler(), LabelledSampler()
    report['ordered_pairs'], report['visits_with_pairs'] = len(ps.pairs), len(ps.by_visit)
    for name, s in (('labelled', ls), ('pairs', ps)):
        s.batch(0)
        t = time.time()
        for i in range(1, 21):
            s.batch(i)
        report[f'{name}_seconds_per_batch'] = round((time.time() - t) / 20, 4)
    a, b = LabelledSampler().batch(7), ls.batch(7)
    if not all(torch.equal(a[k], b[k]) for k in a):
        raise DataError('the sampler is not a function of (seed, step)')
    report['bytes_on_disk'] = sum(p.stat().st_size for p in config.DATA.rglob('*') if p.is_file())
    print(json.dumps(report, indent=1))
    return report


CONTROLS, MIN_SUPPORT = ('t_doubled', 'inverted', 'identity'), 50


def g1(per_sky=200):
    """Mean |photo 1 - warped photo 2| (RGB in 0-1).  Ours and the three controls are compared on the pixels all four can see (`shared`); ours and the
    pose left in sensor axes on the pixels both can see (`roll`).  Up photos have no roll to test."""
    from research_reset.jepa_r2.geometry import warp
    ps = PairSampler(seed=1)
    pairs = collections.defaultdict(list)
    for step in range(400):
        for p in ps.choose(step, 16)[0]:
            sky = ps.rows[p[0]]['sky']
            if len(pairs[sky]) < per_sky and not any((p == q).all() for q in pairs[sky]):
                pairs[sky].append(p)
    I, shared, roll = torch.eye(3)[None], collections.defaultdict(list), collections.defaultdict(list)
    for sky, chosen in pairs.items():
        for p in chosen:
            a, b = (ps.rows[i] for i in p)
            im1, im2 = (torch.from_numpy(read_rgb(r).transpose(2, 0, 1).copy())[None] for r in (a, b))
            z, g = torch.from_numpy(read_depth(a))[None], ps.geometry([p])
            R, t = g['R'], g['t']
            Q = torch.from_numpy(ROLL[sky].astype(np.float32))[None]                  # undone below: what rotating only the photo would give
            err, ok = {}, {}
            for k, (r_, t_) in {'ours': (R, t), 't_doubled': (R, 2 * t), 'inverted': (R.transpose(1, 2), -(R.transpose(1, 2) @ t[..., None])[..., 0]), 'identity': (I, 0 * t),
                                'not_rolled': (Q.transpose(1, 2) @ R @ Q, (Q.transpose(1, 2) @ t[..., None])[..., 0])}.items():
                out, valid = warp(im2, z, g['K1'], g['K2'], r_, t_)
                err[k], ok[k] = (out - im1).abs().mean(1)[0], valid[0]
            for names, store in ((('ours', *CONTROLS), shared), (('ours', 'not_rolled'), roll)):
                m = torch.stack([ok[k] for k in names]).all(0)
                if int(m.sum()) >= 1000 and not (store is roll and sky == 'Up'):
                    store[sky].append({**{k: float(err[k][m].mean()) for k in names}, 'pixels': int(m.sum())})
    result = {sky: {'pairs_drawn': len(pairs[sky]), 'shared': compare(shared[sky]), 'roll': 'identical by construction' if sky == 'Up' else compare(roll[sky])} for sky in sorted(pairs)}
    result['all'] = {'shared': compare(sum(shared.values(), [])), 'roll': compare(sum(roll.values(), []))}
    tests = [part for r in result.values() for part in r.values() if isinstance(part, dict)]
    passed = all(x['passed'] for x in tests) and result['all']['shared']['pairs'] >= 200
    return write_gate('JEPA-G1_geometry/result.json', {
        'gate': 'JEPA-G1', 'passed': bool(passed), 'rule': f'for each sky direction and overall, >= {MIN_SUPPORT} pairs (200 overall) with >= 1000 common pixels; every control has >= 15 % higher mean '
        'error than ours and is worse on > 75 % of the pairs; the same for the roll control where the roll is not zero', 'metric': 'mean |I1 - warp(I2)|, RGB 0-1, train pairs, iPad LiDAR depth of photo 1',
        'pairs_available': len(ps.pairs), 'result': result})


def compare(per):
    """Ours against the other columns of per-pair errors; too few pairs is a failure, not a crash."""
    if len(per) < MIN_SUPPORT:
        return {'pairs': len(per), 'passed': False, 'reason': f'fewer than {MIN_SUPPORT} pairs with enough common pixels'}
    a = {k: np.array([p[k] for p in per]) for k in per[0]}
    other = [k for k in a if k not in ('ours', 'pixels')]
    worse = {k: float((a[k] > a['ours']).mean()) for k in other}
    return {'pairs': len(per), 'passed': all(a[k].mean() > 1.15 * a['ours'].mean() and worse[k] > 0.75 for k in other), 'mean_common_pixels': int(a['pixels'].mean()),
            'mean': {k: round(float(a[k].mean()), 4) for k in ('ours', *other)}, 'ours_better_fraction': {k: round(v, 3) for k, v in worse.items()}}


def laser_gate():
    """Does the laser depth sit on the photo's pixels?  The iPad LiDAR image shares the photo's camera, so near depth edges the laser map must agree with it
    best when it is not shifted.  Controls: the laser map moved by 1-3 px along each axis (a 15 px error at 1920 x 1440 is 2.2 px here)."""
    shifts = [(0, 0)] + [(s * d, s * (1 - d)) for d in (1, 0) for s in (-3, -2, -1, 1, 2, 3)]
    per, flat, rows = collections.defaultdict(list), [], rows_of('test')
    for r in rows:
        a, b = read_depth(r), read_depth(r, 'l')
        hi, lo = cv2.dilate(a, np.ones((3, 3))), cv2.erode(np.where(a > 0, a, 99).astype(np.float32), np.ones((3, 3)))
        edge = cv2.dilate(((hi > 1.1 * lo) & (a > 0)).astype(np.uint8), np.ones((5, 5))) > 0
        moved = [np.roll(a, (dy, dx), (0, 1)) for dx, dy in shifts]
        m = edge & (b > 0) & np.all([x > 0 for x in moved], 0)
        m[:3], m[-3:], m[:, :3], m[:, -3:] = False, False, False, False
        both = (a > 0) & (b > 0)
        flat.append(float(np.median(np.abs(a[both] / b[both] - 1))))
        if m.sum() >= 200:
            per[r['sky']].append([float(np.minimum(np.abs(np.log(x[m] / b[m])), 0.5).mean()) for x in moved])
    result = {}
    for sky, e in [*sorted(per.items()), ('all', sum(per.values(), []))]:
        e = np.array(e)
        mean = e.mean(0)
        far = [i for i, (x, y) in enumerate(shifts) if abs(x + y) >= 2]
        offset = []
        for axis in (range(1, 7), range(7, 13)):                          # vertex of a parabola through the errors at -1, 0, 1 px
            left, right = mean[axis[2]], mean[axis[3]]
            offset.append(float(0.5 * (left - right) / (left - 2 * mean[0] + right)))
        result[sky] = {'photos': len(e), 'edge_error': {str(k): round(float(v), 4) for k, v in zip(shifts, mean)}, 'best_offset_px_xy': [round(x, 2) for x in offset],
                       'unshifted_better_fraction_2px': round(float(min((e[:, 0] < e[:, i]).mean() for i in far)), 3),
                       'passed': bool(len(e) >= MIN_SUPPORT and all(mean[0] < 0.95 * mean[i] for i in far) and max(map(abs, offset)) < 0.75)}
    gaps = [r['camera_gap_px'] for r in rows]
    return write_gate('JEPA-G1_geometry/laser_registration.json', {
        'gate': 'JEPA-LASER', 'passed': all(x['passed'] for x in result.values()) and max(gaps) <= 0.05,
        'rule': f'per sky direction and overall, >= {MIN_SUPPORT} photos: every shift of 2 or 3 px raises the error at depth edges by > 5 % and the best sub-pixel offset is < 0.75 px on each axis; '
        'per photo the laser camera equals the photo camera within 0.05 px of the 256 x 192 image', 'metric': 'mean min(|ln laser - ln lidar|, 0.5) near laser depth edges, key = (dx, dy) in 280 x 210 px',
        'camera_gap_px_max': max(gaps), 'photos': len(rows), 'median_abs_rel_laser_vs_lidar': {'median': round(float(np.median(flat)), 4), 'p95': round(float(np.percentile(flat, 95)), 4)},
        'result': result})


def write_gate(name, out):
    out = {**out, 'manifest_digest': manifest_digest()}
    p = config.CAMPAIGN / 'experiments' / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def main(argc: int, *argv: str) -> int:
    commands = {'download': download, 'refreeze': lambda: download(refreeze=True), 'check': check, 'g1': g1, 'laser': laser_gate}
    if argc != 2 or argv[1] not in commands:
        print(__doc__)
        return 2
    out = commands[argv[1]]()
    return 1 if argv[1] in ('g1', 'laser') and not out['passed'] else 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
