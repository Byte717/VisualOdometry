"""Made-up round pictures, cut in a known way: synth.py CASE NAMES OUT_ROOT. Own trigonometry, does not use geo.py."""
import threads  # noqa
import collections
import multiprocessing as mp
import os
import sys
import cv2
import numpy as np
import pairs as pm

# kind, fx, fy, turn sign, tilt sign, level code, factor on true turns, factor on true tilts
CASES = {
    'i_L887': ('lens', 886.81, 927.06, +1, -1, 20, 1, 1),
    'ii_L1321': ('lens', 1321.38, 1321.74, -1, +1, 30, 1, 1),
    'iii_EVEN': ('even', 17.067, 17.067, +1, +1, 20, 1, 1),
    'iv_1100': ('lens', 1100., 1100., -1, -1, 20, 1, 1),
    'v_L887_285_both': ('lens', 886.81, 927.06, +1, +1, 20, 1.425, 1.425),
    'v_L887_285_turnonly': ('lens', 886.81, 927.06, -1, +1, 20, 1.425, 1),
    'vi_887_square': ('lens', 886.81, 886.81, -1, -1, 30, 1, 1),
    'vii_1345': ('lens', 1345., 1345., +1, +1, 10, 1, 1),
}
PPD = 24          # pixels per degree of the round picture
OUT = CASE = None


def round_picture(seed, period):
    """texture over azimuth 0..period and elevation -90..90"""
    rng = np.random.default_rng(seed)
    W, H = int(round(period * PPD)), 180 * PPD
    im = np.zeros((H, W), np.float32)
    for cell, amp in ((400, 30), (100, 25), (30, 18), (10, 12), (4, 8)):
        g = rng.standard_normal((H // cell + 2, W // cell + 2)).astype(np.float32)
        im += amp * cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)
    im = np.clip(im + 128, 0, 255).astype(np.uint8)
    for _ in range(9000):
        c = (int(rng.integers(W)), int(rng.integers(H))); col = int(rng.integers(256)); a = int(np.exp(rng.uniform(np.log(5), np.log(120))))
        if rng.random() < .5:
            cv2.ellipse(im, c, (a, max(3, int(a * rng.uniform(.3, 1)))), float(rng.uniform(0, 180)), 0, 360, col, -1, cv2.LINE_AA)
        else:
            q = np.array(c) + rng.integers(-a, a + 1, (4, 2)); cv2.fillConvexPoly(im, cv2.convexHull(q.astype(np.int32)), col, cv2.LINE_AA)
    return im


def scan_job(a):
    seed, names = a
    kind, fx, fy, st, sv, lv, kt, ke = CASES[CASE]
    period = 360. * kt                       # so that pairs across 360 are also turned by 20*kt
    pan = round_picture(seed, period); rng = np.random.default_rng(seed + 5000)
    x, y = np.meshgrid(np.arange(1024.), np.arange(768.))
    for n in names:
        p = pm.parts(n)
        az0 = st * kt * p['turn']; el0 = sv * ke * (p['tilt'] - lv)
        if kind == 'even':
            az = az0 + (x - 512) / fx; el = el0 - (y - 384) / fy
        else:
            right = (x - 512) / fx; up = -(y - 384) / fy
            c, s = np.cos(np.radians(el0)), np.sin(np.radians(el0))
            ahead = c - s * up; high = s + c * up
            az = az0 + np.degrees(np.arctan2(right, ahead)); el = np.degrees(np.arctan2(high, np.hypot(right, ahead)))
        u = np.mod(az, period) * PPD; v = (90 - el) * PPD
        im = cv2.remap(pan, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(np.float32)
        im = im * rng.uniform(.85, 1.1) + rng.standard_normal(im.shape) * 2.5
        path = os.path.join(OUT, pm.rel_path(n)); os.makedirs(os.path.dirname(path), exist_ok=True)
        cv2.imwrite(path, np.clip(im, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return len(names)


def main(argc, *argv):
    global OUT, CASE
    CASE, npath, OUT = argv[1:4]
    os.nice(max(0, 19 - os.nice(0)))
    g = collections.defaultdict(list)
    for n in pm.read_names(npath):
        p = pm.parts(n); g[p['scene'], p['scan']].append(n)
    base = 1000 * (1 + list(CASES).index(CASE))
    with mp.get_context('fork').Pool(16) as pool:
        print(CASE, sum(pool.imap_unordered(scan_job, [(base + i, g[k]) for i, k in enumerate(sorted(g))])), 'photos', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
