"""X20, last pilot: measure the photos (rules: SPEC2.md). Uses motion.py and run.py of the first pilot unchanged.

python run2.py CLIPS TRUTH OUT PART PARTS [ids.txt]     writes OUT/rows_*.jsonl; started again, it measures only what is missing
"""
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

import motion as M
import run as R
from count import lines

FIFTHS, TRY, KEEP = (2, 3, 4), 800, 200       # the three lower fifths; candidates and pixels in each


def steady(d, uv):
    """Does the laser show a steady slope here? Returns ln laser, its change over 5.5 rows up and down, yes or no."""
    l = np.log(d[uv[:, 1].astype(int), uv[:, 0].astype(int)])
    up, down = np.log(R.laser_at(d, uv, -R.UP)) - l, l - np.log(R.laser_at(d, uv, R.UP))
    low, big = np.minimum(abs(up), abs(down)), np.maximum(abs(up), abs(down))
    with np.errstate(invalid='ignore'):
        return l, up, down, (up * down > 0) & (low >= .7 * big) & (low >= .005) & (big <= R.EDGE)


def draw(d, seed):
    v, u = np.nonzero(d > 0)                    # sorted by row
    g, out, share = np.random.default_rng(seed), [], []
    parts = np.array_split(np.arange(len(v)), 5)
    for k in FIFTHS:
        p = g.permutation(parts[k])[:TRY]
        uv = np.c_[u[p], v[p]].astype(float)
        l, up, down, ok = steady(d, uv)
        share.append(float(ok.mean()) if len(ok) else 0.)
        i = np.nonzero(ok)[0][:KEEP]
        out.append(np.c_[uv[i], np.full(len(i), k), l[i], up[i], down[i]])
    return np.concatenate(out), share


def value(l, m, mu, change, b):
    """One half: value and slope from the same pixels, those whose motion depth is accepted here and 5.5 rows further."""
    ok = np.isfinite(m) & np.isfinite(mu)
    f = [ok & (b == k) for k in FIFTHS]
    f = [i for i in f if i.sum() >= 10]
    n = int(sum(i.sum() for i in f))
    if len(f) < 2 or n < 50:
        return dict(value=None, slope=None, pixels=int(ok.sum()))
    i = np.concatenate([np.nonzero(i)[0] for i in f])
    w = np.concatenate([np.full(i.sum(), 1. / i.sum()) for i in f])
    return dict(value=M.weighted_median((l - m)[i], w), slope=M.weighted_median((m - mu)[i] / change[i], w * abs(change[i])), pixels=int(ok.sum()))


def photo(clip, root, scene, p, truth):
    cam = clip['cameras'][p['camera']]
    fr, K, i0 = cam['frames'], np.array(cam['K'], float), p['frame']
    place = np.array([f['place'] for f in fr])
    dist = np.linalg.norm(place - place[i0], axis=1)
    use = M.pick(dist, np.sign(np.arange(len(fr)) - i0))
    rgb, d, Kf = R.filed(f"{truth}/{p['id']}")
    grey = lambda f: cv2.cvtColor(cv2.imread(f'{root}/{scene}/{f}', cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
    ref, small, h = grey(fr[i0]['file']), cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float), rgb.shape[0]
    guess = int(round(K[1, 2] - Kf[1, 2]))      # rows cut off at the top of the filed photo
    fits = {t: float(np.abs(ref[t:t + h].astype(float) - small).mean()) for t in (guess - 1, guess, guess + 1) if t >= 0 and ref[t:t + h].shape == small.shape}
    top = min(fits, key=fits.get) if fits else guess
    sign = 1 if R.number('X20 up ' + scene) % 2 else -1
    x, share = draw(d, R.number('X20 points 2 ' + p['id']) % 2 ** 32)
    uv, b, l, change = x[:, :2], x[:, 2].astype(int), x[:, 3], x[:, 5] if sign > 0 else -x[:, 4]
    r = dict(id=p['id'], scene=scene, camera=p['camera'], picture_miss=fits.get(top, 999.), lens_miss=float(max(np.abs(K[:2, :2] - Kf[:2, :2]).max(), abs(K[0, 2] - Kf[0, 2]))), near=[[round(float(dist[k]), 3), int(s)] for k, s in use],
             steady_share=share, drawn=len(x), photo_pose=[], halves={}, pixels=dict(u=uv[:, 0].tolist(), v=uv[:, 1].tolist(), fifth=b.tolist(), laser=l.round(5).tolist(), change=change.round(5).tolist()))
    if not use or not len(x):
        return r
    q = uv + [0, top]
    side, metres = np.array([s for _, s in use]), np.array([dist[i] for i, _ in use])
    (here, there), poses = M.measure(ref, K, [(grey(fr[i]['file']), float(dist[i]), s) for i, s in use], [q, q + [0, sign * R.UP]])
    for j, ((i, s), a) in enumerate(zip(use, poses)):      # turn and direction: photos against pose file
        if a:
            R0, R1 = np.array(fr[i0]['turn']), np.array(fr[i]['turn'])     # camera to world
            c, c2 = R0.T @ (place[i] - place[i0]), -np.array(a['R']).T @ np.array(a['t'])
            e = [R.degrees(c @ c2 / np.linalg.norm(c)), R.degrees((np.trace(np.array(a['R']) @ (R1.T @ R0).T) - 1) / 2)]
            drop = e[0] > 5 or e[1] > .5
            if drop:
                here[j], there[j] = np.nan, np.nan
            r['photo_pose'].append(e + [drop])
    for name, s in (('before', -1), ('after', 1)):
        if (side == s).any():
            m, mu = (M.farthest(z[side == s], metres[side == s]) for z in (here, there))
            r['halves'][name] = value(l, m, mu, change, b)
            r['pixels'].update({f'{k}_{name}': [None if not np.isfinite(a) else round(float(a), 5) for a in z] for k, z in (('here', m), ('there', mu))})
    return r


def main(argc: int, *argv: str) -> int:
    cv2.setNumThreads(1)
    root, truth, out, part, parts = argv[1], argv[2], argv[3], int(argv[4]), int(argv[5])
    only = set(open(argv[6]).read().split()) if argc > 6 else None
    jobs = []
    for scene in sorted(os.listdir(root)):
        clip = json.load(open(f'{root}/{scene}/clip.json'))
        jobs += [(clip, scene, p) for p in clip['photos'] if only is None or p['id'] in only]
    done = {r['id'] for r in lines(sorted(glob.glob(f'{out}/rows*.jsonl')))}
    with open(f'{out}/rows_{int(time.time())}_{part}.jsonl', 'x') as f:
        for clip, scene, p in jobs[part::parts]:
            if p['id'] in done:
                continue
            t = time.process_time()
            try:
                r = photo(clip, root, scene, p, truth)
            except Exception as e:             # a photo that cannot be read is a failed photo, not a missing one
                r = dict(id=p['id'], scene=scene, camera=p['camera'], near=[], picture_miss=999., lens_miss=999., steady_share=[0, 0, 0], photo_pose=[], halves={}, error=repr(e))
            r['cpu_s'] = round(time.process_time() - t, 1)
            f.write(json.dumps(r) + '\n')
            f.flush()
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
