"""Full-resolution (640 x 480) ARKit frames for the level field: the same videos, visits and splits as the JEPA bench.

    python -m research_reset.match.frames [--workers 8] [--videos N]

The split is the frozen one of campaign jepa_mac_20261227 (same exclusion rules, same visits).  Frames are chosen afresh:
a pose stamp counts only if the 640 x 480 photo and the LiDAR depth both exist within 1.5 ms of it.  Train and dev depth is
iPad LiDAR (256 x 192, nearest-upsampled: edges are soft); test depth is the laser scan.  One range request per file; finished
videos are cached, so an interrupted run resumes.  Writes <scratch>/frames/... and <scratch>/frames.jsonl.
"""
from __future__ import annotations

import argparse
import collections
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from research_reset.jepa import data as small          # zip-member reader, pose reader, upright rotation: not modified
from research_reset.match.bench import SCRATCH
from research_reset.prep import net

DATA = SCRATCH / 'arkit_vga'
H, W = 480, 640
CAP = 5_000_000_000                                    # bytes this script may download in total
JEPA_FRAMES = small.FRAMES


def make_store():
    class Store(net.Store):                            # one byte budget for all threads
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

    DATA.mkdir(parents=True, exist_ok=True)
    return Store(DATA, CAP)


def fit(img, K, nearest):
    """Centred 4:3 crop and resize to (H, W).  -> image, K."""
    h, w = img.shape[:2]
    ch, cw = (h, h * W // H) if w * H > h * W else (w * H // W, w)
    y, x = (h - ch) // 2, (w - cw) // 2
    img = img[y:y + ch, x:x + cw]
    K = np.array([[W / cw, 0, -x * W / cw], [0, H / ch, -y * H / ch], [0, 0, 1]]) @ K
    if (ch, cw) != (H, W):
        img = small.nearest_resize(img, H, W) if nearest else cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)
    return img, K


def fetch_video(store, job):
    done = DATA / 'done' / f"{job['video']}.json"
    if done.exists():
        rows = json.loads(done.read_text())
        if len(rows) >= 1 and all((DATA / r['image']).exists() and (DATA / r['depth']).exists() for r in rows):
            return rows
    fold = job['fold']
    base = f"{small.ARKIT}/raw/{fold}/{job['video']}"
    ts, E = small.read_traj(store.get_bytes(base + '/lowres_wide.traj', note='poses').decode())
    test = job['split'] == 'test'
    names = ['vga_wide', 'vga_wide_intrinsics'] + (['highres_depth', 'wide_intrinsics'] if test else ['lowres_depth'])
    members = [small.Members(store, f'{base}/{a}.zip') for a in names]
    rgb, pin, depth = members[0], members[1], members[2]
    cand = [(float(t), None) for t in depth.stamps] if test else list(zip(ts, E))
    cand = [(t, e, [m.near(t) for m in members]) for t, e in cand]
    cand = [c for c in cand if None not in c[2]]
    if not cand:
        raise small.Unusable(f"{job['video']}: no stamp has both the photo and the depth")
    n = min(job['n'], len(cand))
    idx = ((np.arange(n) + 0.5) * len(cand) / n).astype(int)

    out = DATA / 'frames' / job['video']
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in idx:
        t, e, s = cand[i]
        im = cv2.imdecode(np.frombuffer(rgb.read(s[0]), np.uint8), cv2.IMREAD_COLOR)
        d = cv2.imdecode(np.frombuffer(depth.read(s[2]), np.uint8), cv2.IMREAD_UNCHANGED)
        w, h, fx, fy, cx, cy = map(float, pin.read(s[1]).split())
        if im.shape[:2] != (h, w) or d.dtype != np.uint16:
            raise ValueError(f"{job['video']} {t}: photo {im.shape}, depth {d.shape} {d.dtype}, pincam {w}x{h}")
        K0 = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        if test:                                       # the laser depth is larger than the photo and has its own camera
            cam = np.array([float(x) for x in members[3].read(s[3]).split()])
            if d.shape != (cam[1], cam[0]) or np.abs(cam[2:] * w / cam[0] - [fx, fy, cx, cy]).max() > 1.0:
                raise ValueError(f"{job['video']} {t}: laser camera {cam} does not match the photo's {[fx, fy, cx, cy]}")
            d = small.nearest_resize(d, int(h), int(w))
        else:
            d = small.nearest_resize(d, int(h), int(w))
        im, d, K1, e = small.upright(im, d, K0, e, job['sky'])
        im, K = fit(im, K1, nearest=False)
        d, _ = fit(d, K1, nearest=True)
        name = f"frames/{job['video']}/{s[0]:.3f}"
        cv2.imwrite(str(DATA / f'{name}_rgb.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        small.write_png(DATA / f'{name}_d.png', d)
        rows.append({'id': f"{job['video']}/{s[0]:.3f}", 'split': job['split'], 'group': job['visit'], 'video': job['video'],
                     'sky': job['sky'], 'gt': 'laser' if test else 'lidar', 'image': f'{name}_rgb.jpg', 'depth': f'{name}_d.png',
                     'K': np.round(K, 5).tolist(), 'E': None if e is None else np.round(e, 8).tolist(),
                     'valid': round(float((d > 0).mean()), 4)})
    for m in members:
        small.ledger(store, asset=m.url, members=m.n, bytes=m.bytes + m.directory, licence='ARKitScenes (accepted by the owner 2026-12-20)',
                     dest=str(DATA / 'frames'))
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(rows))
    return rows


def jobs_from_frozen_split():
    """One job per video of the frozen small-image set, asking for as many frames as it had there."""
    rows = [json.loads(line) for line in JEPA_FRAMES.read_text().splitlines()]
    by_video = collections.defaultdict(list)
    for r in rows:
        if r['split'] in ('train', 'dev', 'test'):
            by_video[r['video']].append(r)
    folds = {}
    for line in (JEPA_FRAMES.parent / 'provenance.jsonl').read_text().splitlines():
        parts = json.loads(line).get('url', '').split('/raw/')
        if len(parts) == 2 and parts[1].count('/') >= 2:            # raw/<Training|Validation>/<video>/<asset>
            fold, video = parts[1].split('/')[:2]
            folds[video] = fold
    return [{'video': v, 'fold': folds[v], 'split': r[0]['split'], 'visit': r[0]['group'], 'sky': r[0]['sky'], 'n': len(r)}
            for v, r in sorted(by_video.items())]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--videos', type=int, default=None, help='only the first N videos (a trial)')
    a = ap.parse_args(argv)
    cv2.setNumThreads(1)
    store = make_store()
    jobs = jobs_from_frozen_split()[:a.videos]
    failed, rows = [], []

    def one(job):
        try:
            return fetch_video(store, job)
        except Exception as error:                     # keep going; every failure is listed at the end
            failed.append((job['video'], job['split'], repr(error)[:200]))
            return []

    with ThreadPoolExecutor(a.workers) as pool:
        for k, got in enumerate(pool.map(one, jobs), 1):
            rows += got
            if k % 10 == 0 or k == len(jobs):
                print(f'{k}/{len(jobs)} videos, {len(rows)} frames, {store.state["bytes"] / 1e9:.2f} GB, {len(failed)} failed', flush=True)
    (DATA / 'frames.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    count = collections.Counter(r['split'] for r in rows)
    print(json.dumps({'frames': count, 'videos': len(jobs) - len(failed), 'failed': failed, 'bytes': store.state['bytes']}, indent=1))
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
