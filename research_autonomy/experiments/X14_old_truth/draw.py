"""One drawing: the photo, the measured depth on it, and six enlarged cut-outs at depth steps (three near, three far), each with a colour scale of its own. Same look for all sets, planted or not.
usage: python draw.py <data dir> <key.json> <out dir>      once, after SPEC.md is frozen: <out>/r1 and <out>/r2, one folder per reader, numbered pictures only
A planted fault is put into the depth map first (geo.planted); what follows knows nothing of it.
draw(rgb, depth, sparse, fault, unit) -> picture (uint8)."""
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

import geo

WIDE, EDGE = 1600, .06          # width of a drawing; border strip of the photo that is never shown, so that a planted fault leaves no empty strip


def colour(z, lo, hi):
    """Red = near, blue = far, in the logarithm of depth."""
    return cv2.applyColorMap((255*(1-(np.log(z/lo)/np.log(max(hi/lo, 1.01))).clip(0, 1))).round().astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0, ::-1].tolist()


def windows(q, n, s, box, size, taken=(), count=3):
    """Centres of non-overlapping windows with the best edges: up-down misfits must show, left-right ones too where possible."""
    x0, y0, x1, y1 = box; w, h = size; C = [(x, y) for x in np.arange(x0+w/2, x1-w/2+1, w/6) for y in np.arange(y0+h/2, y1-h/2+1, h/6)]; S = []; e = np.stack([s*(abs(n[:, i]) > .8) for i in (0, 1)], 1)
    for x, y in C:
        k = (abs(q[:, 0]-x) < .38*w) & (abs(q[:, 1]-y) < .38*h); a, b = np.sqrt(e[k].sum(0)); S.append(b+.5*min(a, b)+.1*a)
    S = np.array(S); out = []; clash = lambda c: [abs(x-c[0]) < w and abs(y-c[1]) < h for x, y in C]
    for c in taken:
        S = np.where(clash(c), 0, S)
    while len(out) < count and len(S) and S.max() > 0:
        i = int(S.argmax()); out.append(C[i]); S = np.where(clash(C[i]), 0, S)
    return out


def dots(d, sparse):
    """-> places and depths of all points, those drawn in the large picture, those drawn in the cut-outs."""
    w = d.shape[1]; X, z = geo.points(d)

    def thin(g):                                                  # dense maps: dots on a grid of g pixels; laser points: at most one per cell of g pixels
        if not sparse:
            return (X[:, 0] % g == g//2) & (X[:, 1] % g == g//2)
        c = (X//g).astype(int); k = np.zeros(len(X), bool); k[np.unique(c[:, 0]*100003+c[:, 1], return_index=True)[1]] = True; return k
    return X, z, thin(max(2, w//(250 if sparse else 80))), thin(max(2, w//(340 if sparse else 160)))


def draw(rgb, d, sparse, fault=None, unit=0.):
    d = geo.planted(d, sparse, fault, unit); h, w = d.shape; X, z, coarse, fine = dots(d, sparse); lo, hi = np.quantile(z, [.02, .98]); q, n, a, b = geo.outline(d, sparse); e = EDGE*w; box = e, e, w-1-e, h-1-e; inside = lambda p: (p[:, 0] >= box[0]) & (p[:, 0] <= box[2]) & (p[:, 1] >= box[1]) & (p[:, 1] <= box[3]); k = inside(X); X, z, coarse, fine = X[k], z[k], coarse[k], fine[k]; k = inside(q); q, n, a, b = q[k], n[k], a[k], b[k]; sup = geo.support(q, n, a, b, w)
    cw = w/9; size = cw, .75*cw; mid = np.median(a) if len(a) else 0; W = [('N', c) for c in windows(q[a <= mid], n[a <= mid], sup[a <= mid], box, size)]; W += [('F', c) for c in windows(q[a > mid], n[a > mid], sup[a > mid], box, size, [c for _, c in W])]
    half = (WIDE-10)//2; s = half/(box[2]-box[0]); full = (half, int(round((box[3]-box[1])*s)))

    def cut(x0, y0, s, wh, marks, r):
        A = np.array([[s, 0, -s*x0], [0, s, -s*y0]]); p = cv2.warpAffine(rgb, A, wh, flags=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA, borderValue=(255, 255, 255)); T = lambda p: np.rint((p-[x0, y0])*s).astype(int).tolist(); on = lambda x, y: -9 < x < wh[0]+9 and -9 < y < wh[1]+9
        if marks:
            m = coarse if r == 1 else fine & (abs(X[:, 0]-x0-size[0]/2) < size[0]/2) & (abs(X[:, 1]-y0-size[1]/2) < size[1]/2); l, u = (lo, hi) if r == 1 or m.sum() < 5 else np.quantile(z[m], [.03, .97]); u = max(u, 1.3*l); [cv2.circle(p, (x, y), r, c, -1, cv2.LINE_AA) for (x, y), c in zip(T(X[m]), colour(z[m], l, u) if m.any() else []) if on(x, y)]; [cv2.circle(p, (x, y), r+1, (255, 0, 255), -1, cv2.LINE_AA) for x, y in T(q) if on(x, y)]
        return p
    top = [cut(box[0], box[1], s, full, m, 1) for m in (False, True)]; N = {'N': 0, 'F': 0}; pairs = {'N': [], 'F': []}; pw = (WIDE-30)//4; ph = int(pw*.75)
    for kind, (x, y) in W:
        N[kind] += 1; name = f'{kind}{N[kind]}'; x0, y0 = x-size[0]/2, y-size[1]/2; P, Q = ((int((x0-box[0])*s), int((y0-box[1])*s)), (int((x0+size[0]-box[0])*s), int((y0+size[1]-box[1])*s)))
        cv2.rectangle(top[0], P, Q, (255, 255, 0), 2); cv2.putText(top[0], name, (P[0]+3, P[1]+20), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 4, cv2.LINE_AA); cv2.putText(top[0], name, (P[0]+3, P[1]+20), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 0), 2, cv2.LINE_AA)
        c = [cut(x0, y0, pw/size[0], (pw, ph), m, 2) for m in (False, True)]; [(cv2.putText(p, name, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 5, cv2.LINE_AA), cv2.putText(p, name, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 0), 2, cv2.LINE_AA)) for p in c]; pairs[kind].append(c)
    white = lambda a, b: np.full((b, a, 3), 255, np.uint8); bar = lambda b: white(10, b); rows = [np.concatenate([top[0], bar(full[1]), top[1]], 1)]
    for i in range(3):
        r = [pairs[k][i] if len(pairs[k]) > i else [white(pw, ph)]*2 for k in 'NF']; r = np.concatenate([r[0][0], bar(ph), r[0][1], bar(ph), r[1][0], bar(ph), r[1][1]], 1); rows += [white(WIDE, 8), np.concatenate([r, white(WIDE-r.shape[1], ph)], 1) if r.shape[1] < WIDE else r[:, :WIDE]]
    rows[0] = np.concatenate([rows[0], white(WIDE-rows[0].shape[1], full[1])], 1) if rows[0].shape[1] < WIDE else rows[0][:, :WIDE]
    return np.concatenate(rows)


def job(a):
    data, k, U = a
    if k['set'] == 'made-up':
        kind, i = k['id'].split('_'); (rgb, d, _), sparse, unit = geo.picture(kind, 100+int(i)), kind == 'street', 9.6
    else:
        z = np.load(f"{data}/{k['npz']}"); rgb, d, sparse, unit = z['rgb'], z['depth'], k['set'] in geo.SPARSE, U[k['set']][k['fault']['kind']] if k['fault'] else 0.
    return cv2.imencode('.jpg', draw(rgb, d, sparse, k['fault'], unit)[..., ::-1], [1, 90])[1].tobytes()


def main(argc, *argv):
    data, key, out = argv[1:4]; K = json.load(open(key)); U = {r['set']: r['unit'] for r in json.load(open('units.json'))}; [os.makedirs(f'{out}/{r}') for r in ('r1', 'r2')]
    with Pool(8) as P:
        J = P.map(job, [(data, k, U) for k in K], 1)
    for r in ('r1', 'r2'):                                        # written in the order of the reader's own numbers, all with one time stamp: neither tells what a drawing is
        for n, p in sorted((k[r], p) for k, p in zip(K, J)):
            open(f'{out}/{r}/{n}.jpg', 'wb').write(p); os.utime(f'{out}/{r}/{n}.jpg', (1798070400,)*2)
    print({r: len(os.listdir(f'{out}/{r}')) for r in ('r1', 'r2')}); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
