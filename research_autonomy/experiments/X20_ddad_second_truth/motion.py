"""X20: depth at given pixels of one photo from neighbour photos of the same camera (rules: SPEC.md).

From outside come only the lens K and the distance driven between two photos. Turn and direction are
found in the photos. The laser is never used here: callers pass pixel positions, nothing else.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares

cv2.setNumThreads(1)
cv2.setRNGSeed(20)
SEARCH = (1., 35.)        # parallax angles searched, degrees
ACCEPT = (2., 20.)        # parallax angles that may score
Z_OK = (2.5, 150.)        # metres
NCC_MIN, MARGIN = .85, .05
MIN_INLIERS = 100
HALF = {4: 4, 2: 5, 1: 7}  # half window in pixels at 1/4, 1/2 and full size


def pyramid(g):
    g = g.astype(np.float32)
    h, w = g.shape
    return {1: g, 2: cv2.resize(g, (w // 2, h // 2), interpolation=cv2.INTER_AREA), 4: cv2.resize(g, (w // 4, h // 4), interpolation=cv2.INTER_AREA)}


def features(g):
    k, d = cv2.SIFT_create(6000, contrastThreshold=.02).detectAndCompute(g.astype(np.uint8), None)
    d = d / np.maximum(np.abs(d).sum(1, keepdims=True), 1e-9)
    return np.array([p.pt for p in k], float), np.sqrt(d).astype(np.float32)


def skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def relative_pose(f0, f1, K):
    """Turn R and unit direction t with x1 = R x0 + t, from the photos alone. None if too few points."""
    if len(f0[0]) < MIN_INLIERS or len(f1[0]) < MIN_INLIERS:
        return None
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(f0[1], f1[1], k=2)
    m = [a[0] for a in m if len(a) == 2 and a[0].distance < .8 * a[1].distance]
    best = {}
    for a in m:                                   # one partner per point of the second photo
        if a.trainIdx not in best or a.distance < best[a.trainIdx].distance:
            best[a.trainIdx] = a
    m = list(best.values())
    m = [a for a in m if np.hypot(*np.subtract(f0[0][a.queryIdx], f1[0][a.trainIdx])) >= 1.]   # what stands still in the photo is fixed to the car
    if len(m) < MIN_INLIERS:
        return None
    p0 = f0[0][[a.queryIdx for a in m]]
    p1 = f1[0][[a.trainIdx for a in m]]
    Ki = np.linalg.inv(K)
    x0 = (np.c_[p0, np.ones(len(p0))] @ Ki.T)
    x1 = (np.c_[p1, np.ones(len(p1))] @ Ki.T)
    f = (K[0, 0] + K[1, 1]) / 2
    E, ok = cv2.findEssentialMat(x0[:, :2], x1[:, :2], np.eye(3), method=cv2.USAC_MAGSAC, prob=.9999, threshold=1. / f, maxIters=20000)
    if E is None or E.shape != (3, 3) or ok.sum() < MIN_INLIERS:
        return None
    n, R, t, _ = cv2.recoverPose(E, x0[:, :2], x1[:, :2], np.eye(3), mask=ok.copy())
    t = t[:, 0]

    def sampson(R, t, a, b):
        E = skew(t) @ R
        l1 = a @ E.T
        l0 = b @ E
        return f * (b * l1).sum(1) / np.sqrt(l1[:, 0] ** 2 + l1[:, 1] ** 2 + l0[:, 0] ** 2 + l0[:, 1] ** 2)

    for _ in range(3):                            # refine on the points that fit within 1.5 pixels
        use = np.abs(sampson(R, t, x0, x1)) < 1.5
        if use.sum() < MIN_INLIERS:
            return None
        a, b = x0[use], x1[use]
        B = np.linalg.svd(t[None])[2][1:]         # two directions across t

        def unpack(q, R=R, t=t, B=B):
            v = t + q[3] * B[0] + q[4] * B[1]
            return cv2.Rodrigues(q[:3])[0] @ R, v / np.linalg.norm(v)
        q = least_squares(lambda q: sampson(*unpack(q), a, b), np.zeros(5), loss='cauchy', f_scale=.3, x_scale=[1e-3, 1e-3, 1e-3, 1e-2, 1e-2]).x
        R, t = unpack(q)
    r = np.abs(sampson(R, t, x0, x1))
    return dict(R=R, t=t, inliers=int((r < 1.5).sum()), matches=len(m), miss=float(np.median(r[r < 1.5])))


def ncc(img, mx, my, ref):
    """img sampled at (mx, my) [n, d, j] against the reference patches ref [n, j] (already normalised)."""
    n, d, j = mx.shape
    out = np.empty((n * d, j), np.float32)
    mx = mx.reshape(-1, j).astype(np.float32)
    my = my.reshape(-1, j).astype(np.float32)
    for s in range(0, n * d, 30000):
        out[s:s + 30000] = cv2.remap(img, mx[s:s + 30000], my[s:s + 30000], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    out = out.reshape(n, d, j)
    out = out - out.mean(2, keepdims=True)
    sd = np.sqrt((out ** 2).sum(2))
    return np.where(sd > 1e-3, np.einsum('ndj,nj->nd', out, ref) / np.maximum(sd, 1e-3), np.nan)


def search(P0, P1, K, R, t, uv):
    """Depth z at pixels uv of photo 0 from photo 1; t in metres. Returns z, parallax angle, ncc, accepted."""
    n = len(uv)
    Ki = np.linalg.inv(K)
    q = np.c_[uv, np.ones(n)] @ Ki.T
    r = q / np.linalg.norm(q, axis=1, keepdims=True)
    c = -R.T @ t                                  # second camera seen from the first
    cpar = r @ c
    cperp = np.linalg.norm(c - cpar[:, None] * r, axis=1)
    f = (K[0, 0] + K[1, 1]) / 2
    side = np.cross(c, [0., 1., 0.])
    side = side / max(np.linalg.norm(side), 1e-9)
    normals = [np.array([0., 0., 1.]), np.array([0., 1., 0.]), side]   # facing the camera, ground, along the road
    KR, Kt = K @ R, K @ t

    def geometry(level, normal):
        h = HALF[level]
        o = np.arange(-h, h + 1) * float(level)
        off = np.stack(np.meshgrid(o, o), -1).reshape(-1, 2)
        p = uv[:, None] + off[None]
        qq = np.concatenate([p, np.ones((*p.shape[:2], 1))], 2) @ Ki.T
        den = qq @ normal
        num = r @ normal
        flat = (np.abs(num) > .05) & ((np.sign(den) == np.sign(num)[:, None]) & (np.abs(den) > .02)).all(1)
        s = num[:, None] / np.where(np.abs(den) > 1e-6, den, 1e-6)
        a = (qq * s[..., None]) @ KR.T            # pixel in photo 1 = a * lam + Kt
        mx = ((p[..., 0] + .5) / level - .5)[:, None]
        my = ((p[..., 1] + .5) / level - .5)[:, None]
        ref = np.empty((n, off.shape[0]), np.float32)
        for k in range(0, n, 30000):
            ref[k:k + 30000] = cv2.remap(P0[level], mx[k:k + 30000, 0].astype(np.float32), my[k:k + 30000, 0].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        ref = ref - ref.mean(1, keepdims=True)
        sd = np.sqrt((ref ** 2).sum(1))
        good = flat & np.isfinite(sd) & (sd > 1.0 * np.sqrt(off.shape[0]))   # some texture: 1 grey level
        return a, ref / np.where(good, sd, 1.)[:, None], good

    def score(level, geo, ang):
        """ang [n, d] in degrees -> ncc [n, d]."""
        a, ref, good = geo
        lam = cpar[:, None] + cperp[:, None] / np.tan(np.radians(ang))
        X = a[:, None] * lam[:, :, None, None] + Kt
        z = X[..., 2]
        bad = (z <= .1).any(2) | (lam <= 0)
        z = np.where(z > .1, z, np.nan)
        s = ncc(P1[level], (X[..., 0] / z + .5) / level - .5, (X[..., 1] / z + .5) / level - .5, ref)
        s[bad | ~good[:, None]] = np.nan
        return s

    step = np.degrees(1. / f)                     # one pixel of the full photo, in degrees
    grid = np.arange(SEARCH[0], SEARCH[1], 3. * step)
    A = np.broadcast_to(grid, (n, len(grid)))
    geo = {(l, k): geometry(l, m) for l in (4, 2, 1) for k, m in enumerate(normals)}
    coarse = np.stack([score(4, geo[4, k], A) for k in range(3)])               # [normal, n, d]
    coarse = np.where(np.isfinite(coarse), coarse, -2.)
    cand = []                                     # the three best separate peaks of each point
    left = coarse.copy()
    for _ in range(3):
        flat = left.transpose(1, 0, 2).reshape(n, -1).argmax(1)
        k, d = flat // len(grid), flat % len(grid)
        cand.append((k, d, left[k, np.arange(n), d]))
        near = np.abs(np.arange(len(grid))[None] - d[:, None]) <= 2
        left[:, near] = -2.
    res = []
    for k, d, s0 in cand:
        ang = grid[d].copy()
        best = np.full(n, np.nan)
        for level, off in ((2, np.arange(-6, 6.01, 1.)), (1, np.arange(-2.5, 2.51, .5))):
            tab = np.full((n, len(off)), np.nan)
            for m in range(3):
                w = np.where((k == m) & (s0 > -1))[0]
                if len(w):
                    g = geo[level, m]
                    AA = np.maximum(ang[w, None] + off[None] * step, .2)
                    lam = cpar[w, None] + cperp[w, None] / np.tan(np.radians(AA))
                    X = g[0][w][:, None] * lam[:, :, None, None] + Kt
                    z = np.where(X[..., 2] > .1, X[..., 2], np.nan)
                    s = ncc(P1[level], (X[..., 0] / z + .5) / level - .5, (X[..., 1] / z + .5) / level - .5, g[1][w])
                    s[(lam <= 0) | ~g[2][w][:, None]] = np.nan
                    tab[w] = s
            tab = np.where(np.isfinite(tab), tab, -2.)
            j = tab.argmax(1)
            best = tab[np.arange(n), j]
            inner = (j > 0) & (j < len(off) - 1)
            jj = np.clip(j, 1, len(off) - 2)
            y0, y1, y2 = (tab[np.arange(n), jj + e] for e in (-1, 0, 1))
            cur = y0 - 2 * y1 + y2
            sub = np.where(inner & (cur < -1e-6) & (np.minimum(y0, y2) > -1), .5 * (y0 - y2) / np.where(cur < -1e-6, cur, -1.), 0.)
            ang = np.maximum(ang + (off[j] + np.clip(sub, -.5, .5) * (off[1] - off[0])) * step, .2)
        res.append((ang, best, inner))
    ang = np.stack([x[0] for x in res])
    val = np.stack([x[1] for x in res])
    i = val.argmax(0)
    a = ang[i, np.arange(n)]
    v = val[i, np.arange(n)]
    inside = np.stack([x[2] for x in res])[i, np.arange(n)]
    other = np.where(np.abs(ang - a) > 4. * step, val, -2.).max(0)
    lam = cpar + cperp / np.tan(np.radians(a))
    z = lam * r[:, 2]
    ok = inside & (v >= NCC_MIN) & (other <= v - MARGIN) & (a >= ACCEPT[0]) & (a <= ACCEPT[1]) & (z >= Z_OK[0]) & (z <= Z_OK[1])
    return z, a, v, ok


def weighted_median(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, c[-1] / 2.)])


def pick(dist, side, targets=(1.5, 4., 10.)):
    """Neighbours of one photo: dist = metres to every frame of the clip, side = -1 before, +1 after, 0 itself."""
    out = []
    for s in (-1, 1):
        for g in targets:
            i = np.where(side == s)[0]
            i = [k for k in i if abs(dist[k] - g) <= .4 * g and (k, s) not in out]
            if i:
                out.append((min(i, key=lambda k: abs(dist[k] - g)), s))
    return out


def draw(mask, seed, bins=5, each=120):
    """Pixels with laser depth, the same number from each fifth (by height in the photo). Returns uv, bin."""
    v, u = np.nonzero(mask)                       # sorted by row
    g = np.random.default_rng(seed)
    uv, b = [], []
    for k, part in enumerate(np.array_split(np.arange(len(v)), bins)):
        p = np.sort(g.choice(part, min(each, len(part)), replace=False))
        uv.append(np.c_[u[p], v[p]])
        b.append(np.full(len(p), k))
    return np.concatenate(uv).astype(float), np.concatenate(b)


def measure(ref, K, near, uv_sets, feat=features):
    """ref: grey photo. near: list of (grey photo, metres, side). uv_sets: pixel sets to measure.
    Returns for each set an array [neighbour, point] of ln z (nan = not accepted), and the pose records."""
    P0, f0 = pyramid(ref), feat(ref)
    poses, out = [], [np.full((len(near), len(uv)), np.nan) for uv in uv_sets]
    for i, (g, metres, side) in enumerate(near):
        p = relative_pose(f0, feat(g), K)
        poses.append(None if p is None else dict(R=p['R'].tolist(), t=p['t'].tolist(), inliers=p['inliers'], matches=p['matches'], miss=p['miss']))
        if p is None:
            continue
        P1 = pyramid(g)
        for o, uv in zip(out, uv_sets):
            z, a, v, ok = search(P0, P1, K, p['R'], p['t'] * metres, uv)
            o[i, ok] = np.log(z[ok])
    return out, poses


def farthest(lnz, metres):
    """A pixel takes the depth from the farthest neighbour that accepted it: there a wrong distance weighs least."""
    m = np.full(lnz.shape[1], np.nan)
    for i in np.argsort(metres):
        k = np.isfinite(lnz[i])
        m[k] = lnz[i, k]
    return m


def half(lnz, lnlaser, b, metres):
    """One half of the neighbours: ln(laser / motion), median with every fifth of the photo counting equally."""
    if len(lnz) == 0:
        return np.nan, 0
    m = farthest(lnz, metres)
    seen = np.isfinite(m) & np.isfinite(lnlaser)
    x, w = [], []
    for k in np.unique(b):
        i = seen & (b == k)
        if i.sum() >= 5:
            x.append((lnlaser - m)[i])
            w.append(np.full(i.sum(), 1. / i.sum()))
    n = sum(map(len, x))
    if len(x) < 3 or n < 50:
        return np.nan, int(seen.sum())
    return weighted_median(np.concatenate(x), np.concatenate(w)), int(seen.sum())


def shift(lnz, lnz2, change, b, metres):
    """Gate 5 for one half: the slope of the motion depth's change against the laser's change, from the pixels to
    those 5.5 rows further. Straight line through 0 with the least sum of absolute misses, that is the weighted
    median of got / change with weight |change| / (pixels in its fifth). Returns slope, mean |change|, pixels."""
    if len(lnz) == 0:
        return np.nan, 0., 0
    got = farthest(lnz, metres) - farthest(lnz2, metres)
    seen = np.isfinite(got) & np.isfinite(change) & (change != 0)
    k = [seen & (b == j) for j in np.unique(b)]
    k = [i for i in k if i.sum() >= 5]
    if len(k) < 3 or sum(i.sum() for i in k) < 50:
        return np.nan, 0., int(seen.sum())
    w = np.concatenate([np.abs(change[i]) / i.sum() for i in k])
    return weighted_median(np.concatenate([got[i] / change[i] for i in k]), w), float(w.sum() / len(k)), int(seen.sum())


def main(argc: int, *argv: str) -> int:
    print(__doc__)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
