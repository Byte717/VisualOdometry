"""X20: measure the photos of some scenes (rules: SPEC.md). Runs on the cluster.

python run.py CLIPS TRUTH OUT PART PARTS     writes OUT/rows_*.jsonl; started again, it measures only missing photos
CLIPS/<scene>/clip.json (made by choose.py): {"cameras": {name: {"K": 3x3, "frames": [{"file", "stamp", "place": 3, "turn": 3x3}]}},
                                            "photos": [{"id": "val/000123/CAMERA_01", "camera", "frame"}]}
TRUTH/<id>/image.jpg, depth.png, meta.json: the photo and laser depth as filed in Table 4.
"""
import glob
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image

import motion as M
from count import lines

UP, EDGE = 5.5, .2


def number(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)


def filed(path):
    im = Image.open(f'{path}/depth.png')
    near, far = float(im.info['near']), float(im.info['far'])
    a = np.asarray(im).astype(np.float64)
    x = (a - 1) / 65533
    d = near ** (1 - x) * far ** x * float(im.info.get('unit', 1))
    d[(a == 0) | (a == 65535)] = 0
    rgb = np.asarray(Image.open(f'{path}/image.jpg').convert('RGB'))
    K = np.array(json.load(open(f'{path}/meta.json'))['intrinsics'], float)
    K[0] *= rgb.shape[1]
    K[1] *= rgb.shape[0]
    return rgb, d, K


def laser_at(d, uv, up, own=True):
    """Laser depth at (u, v + up): between the nearest measured point at or above and the nearest below, in a
    strip of 13 columns, 20 rows to each side, straight in 1 / depth. A row counts with the median of its points.
    own=False leaves out the pixel's own row (for the laser's roughness). nan if one side is missing, or if the two
    differ by more than EDGE in ln(depth): then an edge lies between them."""
    h, w = d.shape
    out = np.full(len(uv), np.nan)
    for i, (u, v) in enumerate(uv):
        y, x0 = v + up, max(int(u) - 6, 0)
        lo, hi = int(np.floor(y)) - (not own), int(np.floor(y)) + 1
        A = d[max(lo - 19, 0):max(lo + 1, 0), x0:int(u) + 7]
        B = d[max(hi, 0):max(hi + 20, 0), x0:int(u) + 7]
        ra, rb = np.nonzero(A.any(1))[0], np.nonzero(B.any(1))[0]
        if len(ra) and len(rb):
            za, zb = A[ra[-1]], B[rb[0]]
            ya, yb = max(lo - 19, 0) + ra[-1], max(hi, 0) + rb[0]
            ia, ib = (1 / np.median(z[z > 0]) for z in (za, zb))
            if abs(np.log(ia / ib)) <= EDGE:
                out[i] = 1 / (ia + (ib - ia) * (y - ya) / (yb - ya))
    return out


def degrees(c):
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def photo(clip, root, scene, p, truth):
    cam = clip['cameras'][p['camera']]
    fr = cam['frames']
    K = np.array(cam['K'], float)
    i0 = p['frame']
    place = np.array([f['place'] for f in fr])
    dist = np.linalg.norm(place - place[i0], axis=1)
    use = M.pick(dist, np.sign(np.arange(len(fr)) - i0))
    rgb, d, Kf = filed(f"{truth}/{p['id']}")
    grey = lambda f: cv2.cvtColor(cv2.imread(f'{root}/{scene}/{f}', cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
    ref, small = grey(fr[i0]['file']), cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
    guess, h = int(round(K[1, 2] - Kf[1, 2])), rgb.shape[0]     # rows cut off at the top of the filed photo
    fits = {t: float(np.abs(ref[t:t + h].astype(float) - small).mean()) for t in (guess - 1, guess, guess + 1) if t >= 0 and ref[t:t + h].shape == small.shape}
    top = min(fits, key=fits.get) if fits else guess
    r = dict(id=p['id'], scene=scene, camera=p['camera'], top=top, top_by_lens=guess, near=[[round(float(dist[k]), 3), int(s)] for k, s in use])
    r['picture_miss'] = fits.get(top, 999.)
    r['lens_miss'] = float(max(np.abs(K[:2, :2] - Kf[:2, :2]).max(), abs(K[0, 2] - Kf[0, 2])))
    up = r['up'] = UP * (1 if number('X20 up ' + scene) % 2 else -1)
    uv, b = M.draw(d > 0, number('X20 points ' + p['id']) % 2 ** 32)
    lnl = np.log(d[uv[:, 1].astype(int), uv[:, 0].astype(int)])
    lnup = np.log(laser_at(d, uv, up))
    rough = np.abs(lnl - np.log(laser_at(d, uv, 0, own=False)))
    r['rough'] = float(np.nanmedian(rough)) if np.isfinite(rough).any() else None
    if not use:
        return r
    q = uv + [0, top]
    near = [(grey(fr[i]['file']), float(dist[i]), s) for i, s in use]
    side, metres = np.array([s for _, s in use]), np.array([dist[i] for i, _ in use])
    (as_is, moved), poses = M.measure(ref, K, near, [q, q + [0, up]])
    r['photo_pose'] = []
    for j, ((i, s), a) in enumerate(zip(use, poses)):       # turn and direction: photos against pose file
        if a:
            R0, R1 = np.array(fr[i0]['turn']), np.array(fr[i]['turn'])     # camera to world
            c, c2 = R0.T @ (place[i] - place[i0]), -np.array(a['R']).T @ np.array(a['t'])
            e = [degrees(c @ c2 / np.linalg.norm(c)), degrees((np.trace(np.array(a['R']) @ (R1.T @ R0).T) - 1) / 2)]
            drop = e[0] > 5 or e[1] > .5
            if drop:
                as_is[j], moved[j] = np.nan, np.nan
            r['photo_pose'].append(e + [a['inliers'], round(a['miss'], 3), drop])
    change = np.where(np.abs(lnl - lnup) <= EDGE, lnl - lnup, np.nan)
    for k, s in (('before', -1), ('after', 1)):
        i = side == s
        r.setdefault('as_is', {})[k] = M.half(as_is[i], lnl, b, metres[i])
        r.setdefault('moved', {})[k] = M.half(moved[i], lnl, b, metres[i])
        r.setdefault('shift', {})[k] = M.shift(as_is[i], moved[i], change, b, metres[i])
    r['by_neighbour'] = [M.half(as_is[i:i + 1], lnl, b, metres[i:i + 1])[0] for i in range(len(use))]
    r['accepted_by_fifth'] = [int(np.isfinite(as_is).any(0)[b == j].sum()) for j in range(5)]
    r['drawn'] = len(uv)
    line = lambda x: [None if not np.isfinite(a) else round(float(a), 5) for a in x]
    r['pixels'] = dict(u=uv[:, 0].tolist(), v=uv[:, 1].tolist(), fifth=b.tolist(), laser=line(lnl), laser_up=line(lnup))
    for k, s in (('before', -1), ('after', 1)):
        if (side == s).any():
            r['pixels'].update({f'motion_{k}': line(M.farthest(as_is[side == s], metres[side == s])), f'motion_up_{k}': line(M.farthest(moved[side == s], metres[side == s]))})
    return r


def main(argc: int, *argv: str) -> int:
    root, truth, out, part, parts = argv[1], argv[2], argv[3], int(argv[4]), int(argv[5])
    jobs = []
    for scene in sorted(os.listdir(root)):
        clip = json.load(open(f'{root}/{scene}/clip.json'))
        jobs += [(clip, scene, p) for p in clip['photos']]
    done = {r['id'] for r in lines(sorted(glob.glob(f'{out}/rows*.jsonl')))}      # a second start measures only what is missing
    jobs = [j for j in jobs if j[2]['id'] not in done]
    with open(f'{out}/rows_{int(time.time())}_{part}.jsonl', 'x') as f:
        for clip, scene, p in jobs[part::parts]:
            try:
                r = photo(clip, root, scene, p, truth)
            except Exception as e:                 # a photo that cannot be read is a failed photo, not a missing one
                r = dict(id=p['id'], scene=scene, camera=p['camera'], near=[], picture_miss=999., lens_miss=999., error=repr(e))
            f.write(json.dumps(r) + '\n')
            f.flush()
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
