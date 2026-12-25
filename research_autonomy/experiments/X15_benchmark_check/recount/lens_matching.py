"""A3: SIFT, nearest neighbour both ways, ratio 0.75, free plane map by RANSAC."""
import threads  # noqa
import os
import cv2
import numpy as np

SEED = 20261224


def features(path):
    if not os.path.isfile(path):
        return None
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    if g.shape != (768, 1024):
        raise SystemExit(f'unexpected size {g.shape}')
    k, d = cv2.SIFT_create(nfeatures=8000).detectAndCompute(g, None)
    if d is None:
        return np.zeros((0, 2)), np.zeros((0, 128), np.uint8)
    r = np.array([q.response for q in k]); o = np.argsort(-r, kind='stable')[:8000]
    xy = np.array([q.pt for q in k], np.float64)[o]
    return xy, np.clip(np.rint(d[o]), 0, 255).astype(np.uint8)


def two_way(da, db, ratio_both=False):
    if len(da) < 2 or len(db) < 2:
        return np.zeros(0, int), np.zeros(0, int)
    a, b = da.astype(np.float32), db.astype(np.float32)
    D = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * (a @ b.T)
    n = np.arange(len(a))
    back = D.argmin(0)
    j = D.argmin(1); d1 = D[n, j].copy()
    if ratio_both:
        m = np.arange(len(b)); e1 = D[back, m].copy(); D2 = D.copy(); D2[back, m] = np.inf
        okb = e1 < 0.75 ** 2 * D2.min(0)
    D[n, j] = np.inf
    d2 = D.min(1)
    ok = (back[j] == n) & (d1 < 0.75 ** 2 * d2)
    if ratio_both:
        ok &= okb[j]
    i = np.flatnonzero(ok)
    return i, j[i]


def match(fa, fb, ratio_both=False):
    """returns dict(reason, n_match, n_in, cells, p1, p2, H); reason '' = usable"""
    if fa is None or fb is None:
        return dict(reason='photo missing', n_match=0, n_in=0, cells=0)
    i, j = two_way(fa[1], fb[1], ratio_both)
    out = dict(n_match=len(i), n_in=0, cells=0)
    if len(i) < 4:
        return dict(out, reason='fewer than 50 points')
    p1, p2 = fa[0][i], fb[0][j]
    cv2.setRNGSeed(SEED)
    H, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0, maxIters=10000, confidence=0.99999)
    if H is None:
        return dict(out, reason='fewer than 50 points')
    m = mask.ravel().astype(bool)
    p1, p2 = p1[m], p2[m]
    cx = np.clip((p1[:, 0] // 128).astype(int), 0, 7); cy = np.clip((p1[:, 1] // 128).astype(int), 0, 5)
    cells = len(set(zip(cx.tolist(), cy.tolist())))
    out.update(n_in=int(m.sum()), cells=cells, p1=p1, p2=p2, H=H)
    if m.sum() < 50:
        r = 'fewer than 50 points'
    elif m.sum() < 0.4 * len(i):
        r = 'under 40% of the matches'
    elif cells < 6:
        r = 'fewer than 6 cells'
    else:
        r = ''
    return dict(out, reason=r)
