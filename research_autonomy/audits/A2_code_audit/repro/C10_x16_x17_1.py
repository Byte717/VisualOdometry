"""C10 candidate 1: code/x16/cutouts.py 'kept' = w*h/(H*V) puts the cut's field, measured on the plane at depth 1 of the TURNED camera,
over the stored photo's field, measured on the plane at depth 1 of the ORIGINAL camera. Its docstring says 'kept: share of the photo's
area that is left'; Table S5 says 'share of the field of the stored photo, after turn and cut'; section 3.2 says 'The cut leaves 59% of a
photo of KITTI, 81% on DDAD and 87% or more elsewhere'.
(a) Original logic: cutouts.view() imported unchanged, on the most common camera of each set as stored in cutouts.out.txt (rounded to
    .1 px there). For iBims-1 that camera is the middle photo under ANY per-photo measure, because it holds more than 50 of the 100
    photos; this is checked on the stored X22 records (focal length from fov_true of the whole photo).
(b) The same target rectangle (the loader's, as built by view()) measured consistently:
    pixel share   = area, in the stored photo (width and height 1), of the 4 target corners mapped back through K @ inv(R);
    pixel count   = mean of the mask of code/x22/run.py:55-59 inside() (copied verbatim below: 'Pixels of the whole photo that lie in
                    the part kept by the loader'), i.e. the authors' own later definition;
    turned plane  = w*h over the area of the turned photo's outline, both on the turned camera's plane;
    solid angle   = solid angle of the target over solid angle of the photo.
Also prints the authors' own stored real-loader check, experiments/X16_benchmark_cutouts/CHECKS.md:182 (share of raw pixels kept, medians).
Reads only stored files; writes nothing. usage: py.sh C10_x16_x17_1.py"""
import ast
import gzip
import json
import math
import re
import sys

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x16')
import cutouts  # noqa: E402

OUT = f'{RA}/experiments/X16_benchmark_cutouts/cutouts.out.txt'; CHECKS = f'{RA}/experiments/X16_benchmark_cutouts/CHECKS.md'
PRINTED = {'NYUv2': 95, 'KITTI': 59, 'ETH3D': 99, 'iBims-1': 90, 'DDAD': 81, 'DIODE': 100, 'HAMMER': 87, 'zedd': 99, 'rellis': 97, 'fiord': 100}   # Table S5 'What is left, %'


def inside(K, hw, aspect):
    """verbatim from code/x22/run.py:55-59. Pixels of the whole photo that lie in the part kept by the loader. K in pixels."""
    H, W = hw; k = K.copy(); k[0] /= W; k[1] /= H; _, w, h, _ = cutouts.view(k, aspect); Ki = np.linalg.inv(k); d = Ki @ [.5, .5, 1]; d /= np.linalg.norm(d); v = np.cross(d, [0, 0, 1])
    S = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); R = np.eye(3)+S+S @ S/(1+d[2]); y, x = np.mgrid[:H, :W]; q = np.stack([(x+.5)/W, (y+.5)/H, np.ones((H, W))], -1) @ (R @ Ki).T
    return (np.abs(q[..., 0]/q[..., 2]) <= w/2) & (np.abs(q[..., 1]/q[..., 2]) <= h/2)


def rot(K):
    """the turn of cutouts.view() (and of the loader): takes the ray through the photo's middle to the axis."""
    Ki = np.linalg.inv(K); d = Ki @ [.5, .5, 1]; d /= np.linalg.norm(d); v = np.cross(d, [0, 0, 1]); c = d[2]
    S = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3)+S+S @ S/(1+c)


def area(c): return .5*abs(np.dot(c[:, 0], np.roll(c[:, 1], 1))-np.dot(c[:, 1], np.roll(c[:, 0], 1)))


def shares(K, aspect, W, H):
    deg, w, h, kept = cutouts.view(K, aspect); R = rot(K); Ki = np.linalg.inv(K)
    t = np.array([[-w/2, -h/2, 1], [w/2, -h/2, 1], [w/2, h/2, 1], [-w/2, h/2, 1]])
    b = t @ np.linalg.inv(R).T @ K.T; b = b[:, :2]/b[:, 2:]; pix = area(b)                      # target corners back in the stored photo
    q = np.c_[[[0, 0], [0, 1], [1, 1], [1, 0]], np.ones(4)] @ Ki.T @ R.T; q = q[:, :2]/q[:, 2:]; turned = w*h/area(q)
    Kp = K.copy(); Kp[0] *= W; Kp[1] *= H; count = inside(Kp, (H, W), aspect).mean()
    n = 800; g = (np.arange(n)+.5)/n; X, Y = np.meshgrid((g-.5)*w, (g-.5)*h); om_t = (w*h/n/n/(1+X**2+Y**2)**1.5).sum()
    U, V = np.meshgrid(g, g); P = np.stack([U, V, np.ones_like(U)], -1) @ Ki.T; om_p = (abs(Ki[0, 0]*Ki[1, 1])/n/n/(P[..., 0]**2+P[..., 1]**2+1)**1.5).sum()
    return deg, kept, pix, count, turned, om_t/om_p


def main(argc: int, *argv: str) -> int:
    cams = {}
    for ln in open(OUT):
        s = ln.split(':')[0]; cams[s] = ast.literal_eval(ln.split('px): ')[1].strip()); m = re.search(r'share of the photo kept, middle ([\d.]+)', ln); cams[s] = (cams[s], float(m.group(1)), ln)
    # iBims-1: is its most common camera more than half of the photos? (X22 records: whole photo, MoGe-2, true camera)
    fx = []
    with gzip.open(f'{RA}/results/x22/records.jsonl.gz', 'rt') as f:
        for r in map(json.loads, f):
            if r['set'] == 'iBims-1' and r['model'] == 'moge2' and r['frame'] == 'W' and r['cam'] == 'K': fx.append((tuple(r['fed']), round(r['fed'][1]/(2*math.tan(math.radians(r['fov_true'])/2)), 1)))
    from collections import Counter
    c = Counter(fx); print(f'iBims-1 in the X22 records: {len(fx)} photos; (size, fx px) counts {c.most_common()}')
    print('   -> the camera with fx 559.6 holds more than 50 of 100 photos, so the middle photo of iBims-1 is that camera under any per-photo measure\n')
    print('set      | turn  | (a) code kept -> 2 dec | printed | (b) pixel share (polygon) | pixel count (x22 inside) | turned plane | solid angle | changes at 2 dec?')
    for s, ((W, H, fxp, fyp, ox, oy), mid, ln) in cams.items():
        K = np.array([[fxp/W, 0, (W/2+ox)/W], [0, fyp/H, (H/2+oy)/H], [0, 0, 1]]); asp = (cutouts.SIZE[s][0]/cutouts.SIZE[s][1]) if s in cutouts.SIZE else W/H
        deg, kept, pix, count, turned, om = shares(K, asp, W, H); multi = not re.search(r': \d+ photos, 1 cameras', ln)
        tag = ('most common camera only; set has several cameras' if multi and s != 'iBims-1' else 'middle photo')
        print(f'{s:8s} | {deg:5.2f} | {kept:.4f} -> {kept:.2f} (stored middle {mid:.2f}) | {PRINTED[s]:3d} | {pix:.4f} -> {pix:.2f} | {count:.4f} | {turned:.4f} | {om:.4f} | '
              f'{"YES" if round(100*pix) != round(100*kept) else "no"} ({tag})')
    print('\nThe authors\' own stored check with the real loader (CHECKS.md:182):')
    for ln in open(CHECKS):
        if 'Share of raw pixels kept' in ln: print('   ', ln[ln.index('Share of raw pixels kept'):].strip())
    for ln in open(CHECKS):
        if ln.startswith(('iBims-1 |', 'DDAD |', 'KITTI |')): print('    CHECKS.md (b), field left at depth 1 (= code):', ln.strip())
    print('\nSummary: (a) the code gives .9027 on iBims-1 -> 90 (printed 90); every consistent measure gives .907 to .924 -> 91 or 92.'
          '\n         DDAD: the code\'s median .8072 -> 81 (printed 81 in Table S5 and section 3.2); the stored real-loader median share of raw pixels kept is .8397 -> 84'
          '\n         (per-photo DDAD cameras are not on this Mac, so that median is taken from CHECKS.md:182, not recomputed). KITTI stays 59 (.5882), others unchanged.')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
