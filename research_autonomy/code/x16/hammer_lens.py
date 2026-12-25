"""Focal length of HAMMER from pairs of photos and the measured depth; ETH3D as control. Rules: experiments/X16_benchmark_cutouts/SPEC_hammer.md. Runs on the cluster, CPU, no depth model.
usage: python hammer_lens.py <vo folder> <set: ETH3D or HAMMER> <out.jsonl> [processes=8]"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

LOCKED = ('delivery_area', 'pipes', 'terrace'); LN = np.round(np.arange(-.60, .601, .02), 2); B = ''


def load(i):
    import cv2
    from moge.utils.io import read_depth
    d = read_depth(f'{B}/{i}/depth.png'); d = d[0] if isinstance(d, tuple) else d
    f = next(p for p in ('image.jpg', 'image.png') if os.path.exists(f'{B}/{i}/{p}')); g = cv2.imread(f'{B}/{i}/{f}', 0); h, w = g.shape
    K = np.array(json.load(open(f'{B}/{i}/meta.json'))['intrinsics'], float); K[0] *= w; K[1] *= h
    if d.shape != g.shape: raise ValueError(f'{i}: photo {g.shape}, depth {d.shape}')
    return g, np.where(np.isfinite(d) & (d > 0), d, 0).astype(np.float64), K


def pair(t):
    import cv2
    cv2.setNumThreads(1); a, b = t; out = dict(a=a, b=b, usable=False); (ga, da, Ka), (gb, _, Kb) = load(a), load(b); S = cv2.SIFT_create(6000); (ka, xa), (kb, xb) = S.detectAndCompute(ga, None), S.detectAndCompute(gb, None)
    if xa is None or xb is None or min(len(xa), len(xb)) < 60: return out | dict(why='few points')
    M = cv2.BFMatcher(); one = {m.queryIdx: m.trainIdx for m, n in M.knnMatch(xa, xb, 2) if m.distance < .75*n.distance}; two = {m.queryIdx: m.trainIdx for m, n in M.knnMatch(xb, xa, 2) if m.distance < .75*n.distance}
    q = [(i, j) for i, j in one.items() if two.get(j) == i]
    if len(q) < 60: return out | dict(why='few points', n=len(q))
    pa, pb = np.array([ka[i].pt for i, _ in q]), np.array([kb[j].pt for _, j in q])
    try: _, m = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, 2., .999, 5000)
    except cv2.error: m = None                                    # OpenCV finds no model at all: the class 'no epipolar fit'
    if m is None: return out | dict(why='no epipolar fit')
    m = m.ravel() > 0; pa, pb = pa[m], pb[m]; u, v = np.round(pa).astype(int).T; h, w = da.shape; k = (u > 1) & (v > 1) & (u < w-2) & (v < h-2); u, v, pa, pb = u[k], v[k], pa[k], pb[k]
    N = np.stack([da[v+y, u+x] for y in (-1, 0, 1) for x in (-1, 0, 1)]); k = (N.min(0) > 0) & (N.max(0) < 1.02*np.maximum(N.min(0), 1e-9)); pa, pb, z = pa[k], pb[k], da[v[k], u[k]]; out['n'] = len(z)
    if len(z) < 60: return out | dict(why='few points with depth')
    miss = []; turn = []
    for l in LN:
        A, C = Ka.copy(), Kb.copy(); A[[0, 1], [0, 1]] *= np.exp(l); C[[0, 1], [0, 1]] *= np.exp(l); P = np.c_[(pa-A[:2, 2])/A[[0, 1], [0, 1]]*z[:, None], z]; cv2.setRNGSeed(7)
        ok, r, s, inl = cv2.solvePnPRansac(P, pb, C, None, iterationsCount=300, reprojectionError=4., confidence=.999, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < 12: miss.append(np.inf); turn.append(np.nan); continue
        r, s = cv2.solvePnPRefineLM(P[inl[:, 0]], pb[inl[:, 0]], C, None, r, s); miss.append(float(np.median(np.linalg.norm(cv2.projectPoints(P, r, s, C, None)[0][:, 0]-pb, axis=1)))); turn.append(float(np.degrees(np.linalg.norm(r))))
    miss = np.array(miss); i = int(np.argmin(miss)); out |= dict(ln=float(LN[i]), miss=float(miss[i]), at_file=float(miss[len(LN)//2]), turn=turn[i])
    if not np.isfinite(miss[i]) or miss[i] > 2: return out | dict(why='miss above 2 px')
    if i < 8 or i > len(LN)-9: return out | dict(why='edge of the range')           # .15 on both sides must lie inside the range too
    side = min(np.interp(LN[i]+.15, LN, miss), np.interp(LN[i]-.15, LN, miss))
    return out | (dict(usable=True, side=float(side)) if side >= 1.3*miss[i] else dict(why='flat', side=float(side)))


def init(b, code):
    global B
    B = b; sys.path[:0] = [f'{code}/third_party/moge_pinned', f'{code}/third_party/utils3d_moge_pinned']


def main(argc: int, *argv: str) -> int:
    vo, s, out = argv[1:4]; b = f'{vo}/data/moge_eval/{s}'; ids = [i for i in open(f'{b}/.index.txt').read().split() if s != 'ETH3D' or not any(x in i for x in LOCKED)]; rec = {}
    for i in ids: rec.setdefault(i.rsplit('/', 1)[0], []).append(i)
    T = [(v[i], v[i+j]) for v in map(sorted, rec.values()) for j in (1, 2) for i in range(len(v)-j)]; R = []
    if s == 'ETH3D': T = T[::2]
    with ProcessPoolExecutor(int(argv[4]) if argc > 4 else 8, initializer=init, initargs=(b, f'{vo}/code')) as ex, open(out, 'w') as f:
        for r in ex.map(pair, T, chunksize=2): R.append(r); f.write(json.dumps(r)+'\n'); f.flush()
    place = lambda r: r['a'].split('_')[0] if s == 'HAMMER' else r['a'].split('/')[0]; U = [r for r in R if r['usable']]; P = sorted({place(r) for r in U}); x = np.array([r['ln'] for r in U]); why = {}
    for r in R: why[r.get('why', 'usable')] = why.get(r.get('why', 'usable'), 0)+1
    print(f'{s}: {len(R)} pairs, {len(U)} usable in {len(P)} places; {why}')
    if len(U): print(f'   within 5% of the file: {100*np.mean(np.abs(x) <= .05+1e-9):.0f}%; ln(best focal length / file), middle {np.median(x):+.2f}, middle half {np.percentile(x, 25):+.2f} to {np.percentile(x, 75):+.2f}; middle miss {np.median([r["miss"] for r in U]):.2f} px at the best, {np.median([r["at_file"] for r in U]):.2f} px at the file; middle turn {np.median([r["turn"] for r in U]):.1f} degrees'); print('   places:', '; '.join(f'{p} {np.median([r["ln"] for r in U if place(r) == p]):+.2f} ({sum(place(r) == p for r in U)})' for p in P))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
