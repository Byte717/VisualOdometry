"""Shared geometry: outlines of near things in a depth map, planted faults, made-up pictures with exact depth. No file of any data set is opened here."""
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

STEP = 1.12                     # an outline needs a depth step of at least 12%
SPARSE = {'DDAD', 'KITTI', 'RELLIS-3D'}


def points(d):
    """Valid pixels of a depth map: places (n, 2) and depths."""
    v, u = np.nonzero(d > 0); return np.stack([u, v], 1).astype(float), d[v, u].astype(float)


def outline_dense(d):
    """Border pixels of near things in a dense map. A gap without depth of up to 2.5% of the width may lie between near and far side (shadows of depth cameras). A slope is no outline: the near side must be flat against the step. -> places, outward direction (+-x or +-y), near depth, far depth."""
    h, w = d.shape; gap = 1+w//40; out = []
    for ax in (0, 1):
        for sg in (1, -1):
            D = d if ax == 0 else d.T; D = D[:, ::sg]; H, W = D.shape; n = W; far = np.zeros_like(D)       # far = next valid depth to the right within the gap
            for g in range(gap, 0, -1):
                s = np.zeros_like(D); s[:, :n-g] = D[:, g:]; far = np.where(s > 0, s, far)
            b1, b2 = np.zeros_like(D), np.zeros_like(D); b1[:, 3:], b2[:, 6:] = D[:, :-3], D[:, :-6]; ok = (D > 0) & (far > 0) & (b1 > 0) & (b2 > 0); L = lambda a, b: np.log(np.where(ok, a, 1)/np.where(ok, b, 1)); st = L(far, D); ok &= (st > np.log(STEP)) & (abs(L(D, b2)) < st/3)
            ok &= uniform_filter(ok.astype(np.float32), (9, 5))*45 >= 4.5                     # part of a line, not a single pixel
            y, x = np.nonzero(ok); z, f = D[y, x], far[y, x]; x = (x+.5) if sg == 1 else (W-1-x-.5); q = np.stack([x, y], 1) if ax == 0 else np.stack([y, x], 1); nrm = np.zeros((len(q), 2)); nrm[:, ax] = sg; out.append((q.astype(float), nrm, z, f))
    return [np.concatenate(x).astype(float) for x in zip(*out)]


def seen(X, z, gap):
    """Points without those seen through a nearer surface: gone if 10% nearer points lie in all eight cells around."""
    c = (X/(1.5*gap)).astype(int)+1; D = np.full(tuple(c.max(0)+2), np.inf); np.minimum.at(D, (c[:, 0], c[:, 1]), z); N = np.max([D[c[:, 0]+a, c[:, 1]+b] for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b], 0); return z <= 1.1*N


def outline_sparse(X, z):
    """Outermost near points with neighbours over 20% farther, moved outward by half the distance between points (method of edge_points() in code/x6_truth.py)."""
    gap = np.median(cKDTree(X).query(X[::5], 9)[0][:, -1])/1.7; s = seen(X, z, gap); X, z = X[s], z[s]; d, j = cKDTree(X).query(X, 13, distance_upper_bound=6*gap); w = 1/np.r_[z, np.inf][j]; D = np.r_[X, [[0, 0]]][j]-X[:, None]; far = (w < w[:, :1]/1.2) & np.isfinite(d); near = np.isfinite(d) & ~far; near[:, 0] = False; k = near.sum(1); i = np.flatnonzero(far.any(1) & (k >= 3))
    d, w, D, far, near, k = d[i], w[i], D[i], far[i], near[i], k[i]; n = (D*far[..., None]).sum(1); n /= np.linalg.norm(n, axis=1)[:, None]+1e-9; g = np.where(near, d, 0).max(1)*np.sqrt(np.pi/2/k); out = np.where(near, np.einsum('nki,ni->nk', D, n), -np.inf).max(1)
    s = (out < .5*g) & (w[:, 0]-np.where(far, w, 0).max(1) > 3*np.where(near, abs(w-w[:, :1]), 0).max(1)); s = np.flatnonzero(s); return X[i[s]]+n[s]*g[s, None]/2, n[s], z[i[s]], 1/np.where(far, w, np.inf).min(1)[s].clip(1e-9)


def outline(d, sparse):
    return outline_sparse(*points(d)) if sparse else outline_dense(d)


def support(q, n, a, b, w):
    """Weight of each outline point: how many others continue it in a straight line on the same thing, times the depth step. Long clean edges count, leaves and grass hardly."""
    o = np.zeros(len(q)); r = w/18
    for ax in (0, 1):                                             # ax: direction across the edge
        k = np.flatnonzero(abs(n[:, ax]) > .8)
        if len(k) < 3:
            continue
        T = cKDTree(q[k]/np.where(np.arange(2) == ax, .006*w, r)); d, j = T.query(T.data, 13, distance_upper_bound=1.); c = np.r_[a[k], np.inf][j]; o[k] = ((abs(np.log(c/a[k][:, None])) < .15).sum(1)-1)*np.log(b[k]/a[k]).clip(0, .7)
    return o


def moved(X, z, fault, unit, zn):
    """Points X with depths z under a planted fault. unit = pixels of size 1; zn = depth of the near quarter, where a shift moves points by just that much (turn: everywhere)."""
    if fault is None:
        return X
    a = np.deg2rad(fault['direction']); k = fault['times']*unit*(np.ones_like(z) if fault['kind'] == 'turn' else np.minimum(zn/z, 1.5)); return X+k[:, None]*np.array([np.cos(a), np.sin(a)])


def planted(d, sparse, fault, unit):
    """The depth map as it would have been filed with this fault: made from moved points, whole pixels, the nearest wins. So a planted drawing is made in the same way as one as filed: dots on the same straight grid, outlines found in the new map.
    dense: each column is laid anew. Between two neighbours on one surface the depth is filled in evenly; where a near thing uncovers something, the far depth goes on. Holes stay holes. Up and down only."""
    if fault is None:
        return d
    h, w = d.shape; assert fault['direction'] in (90, 270); u, v = np.nonzero(d.T > 0); z = d[v, u].astype(float); y = moved(np.stack([u, v], 1).astype(float), z, fault, unit, float(np.quantile(z, .25)))[:, 1]; o = np.full((h, w), np.inf)

    def put(r, c, x):
        k = (r >= 0) & (r < h); np.minimum.at(o, (r[k], c[k]), x[k])
    if sparse:
        put(np.rint(y).astype(int), u, z)
    else:
        pair = (u[1:] == u[:-1]) & (v[1:] == v[:-1]+1); end = ~(np.r_[pair, False] & np.r_[False, pair]); put(np.rint(y[end]).astype(int), u[end], z[end]); i = np.flatnonzero(pair); a, b, za, zb = y[i], y[i+1], z[i], z[i+1]; one = np.maximum(za, zb) < STEP*np.minimum(za, zb); lo, hi = np.minimum(a, b), np.maximum(a, b); r = np.ceil(lo).astype(int); k = np.flatnonzero(r <= hi)
        while len(k):
            t = ((r[k]-a[k])/np.where(b[k] == a[k], 1, b[k]-a[k])).clip(0, 1); put(r[k], u[i[k]], np.where(one[k], 1/((1-t)/za[k]+t/zb[k]), np.maximum(za, zb)[k])); r[k] += 1; k = k[r[k] <= hi[k]]
    o[~np.isfinite(o)] = 0; return o.astype(d.dtype)


# ---- made-up pictures ----
def world(kind, seed):
    """Boxes (x0, y0, z0, x1, y1, z1) in metres, camera at the origin, y down. room: walls and furniture; street: road, house fronts, posts, cars."""
    g = np.random.default_rng(seed); B = []; u = g.uniform
    if kind == 'room':
        H = u(1.2, 1.6); W = u(1.8, 2.6); L = u(3.5, 6); B += [(-W-.1, -2.6+H, -1, -W, H, L), (W, -2.6+H, -1, W+.1, H, L), (-W, -2.6+H, L, W, H, L+.1), (-W, H, -1, W, H+.1, L), (-W, -2.7+H, -1, W, -2.6+H, L)]
        for _ in range(9):
            x, z, a, b, c = u(-W, W-.4), u(1.3, L-.7), u(.15, .9), u(.3, 1.5), u(.2, .6); B.append((x, H-b, z, x+a, H, z+c))
        for _ in range(3):
            x, y, z = u(-W, W-.4), u(-1, .2), u(1.6, L-.4); B.append((x, y, z, x+u(.2, .7), y+u(.15, .5), z+.08))
    else:
        H = u(1.5, 1.9); B += [(-80, H, 1, 80, H+.1, 120)]
        for s in (-1, 1):
            z = 4.
            while z < 90:
                l = u(6, 14); x = u(6, 9); B.append((s*x if s > 0 else -x-8, H-u(5, 11), z, s*x+8 if s > 0 else -x, H, z+l)); z += l+u(0, 5)
            for z in np.arange(u(5, 9), 60, u(7, 12)):
                x = s*u(3.6, 5); B.append((x, H-u(3, 6), z, x+u(.12, .3), H, z+.2))
        for _ in range(5):
            x, z = g.choice([-1, 1])*u(1.8, 3.2)-.9, u(6, 40); B.append((x, H-1.5, z, x+1.8, H-.2, z+4.2))
    return np.array(B)


def cast(B, o, D):
    """Distance factor t along rays o + t D to the nearest box, its number and the axis hit."""
    best = np.full(len(D), np.inf); who = np.zeros(len(D), int); axis = np.zeros(len(D), int); D = np.where(abs(D) < 1e-9, 1e-9, D)
    for i, b in enumerate(B):
        a, c = (b[:3]-o)/D, (b[3:]-o)/D; lo, hi = np.minimum(a, c), np.maximum(a, c); t = lo.max(1); hit = (t <= hi.min(1)) & (t > 0) & (t < best); best[hit] = t[hit]; who[hit] = i; axis[hit] = lo[hit].argmax(1)
    return best, who, axis


def picture(kind, seed, wh=(640, 480), f=560., lidar=None):
    """-> photo (uint8), depth map, K. Room: depth at every pixel. Street: laser points as rings from a laser beside the camera, so a few points lie behind near things, as in real sets."""
    w, h = wh; B = world(kind, seed); K = np.array([[f, 0, (w-1)/2], [0, f, (h-1)/2], [0, 0, 1]]); v, u = np.mgrid[:h, :w]; D = np.stack([(u-K[0, 2])/f, (v-K[1, 2])/f, np.ones((h, w))], -1).reshape(-1, 3); t, who, ax = cast(B, np.zeros(3), D); P = D*np.where(np.isfinite(t), t, 0)[:, None]
    g = np.random.default_rng(seed+1); col = g.uniform(50, 215, (len(B), 3)); C = col[who]*np.array([.8, 1., .62])[ax][:, None]; q = np.stack([np.where(ax == 0, P[:, 2], P[:, 0]), np.where(ax == 1, P[:, 2], P[:, 1])], 1); s = g.uniform(.25, .9, len(B))[who]; C = C*np.where((np.floor(q[:, 0]/s)+np.floor(q[:, 1]/s)) % 2 > 0, 1, g.uniform(.75, 1.0, len(B))[who])[:, None]
    C[~np.isfinite(t)] = 225, 230, 240; C = C.reshape(h, w, 3); C = (C+np.roll(C, 1, 0)+np.roll(C, 1, 1)+np.roll(C, (1, 1), (0, 1)))/4+g.normal(0, 5, (h, w, 1)); d = np.where(np.isfinite(t), t, 0).reshape(h, w)
    if kind == 'street':
        o = np.array([.1, -.35, -.1]); az, el = np.meshgrid(np.arange(-55, 55, .22), np.arange(-22, 16, .55)); az, el = np.deg2rad(az.ravel()), np.deg2rad(el.ravel()); R = np.stack([np.sin(az)*np.cos(el), np.sin(el), np.cos(az)*np.cos(el)], 1); t, _, _ = cast(B, o, R); k = np.isfinite(t) & (t < 80); P = o+R[k]*t[k][:, None]; k = P[:, 2] > .5; P = P[k]; x, y = np.rint(P[:, 0]/P[:, 2]*f+K[0, 2]).astype(int), np.rint(P[:, 1]/P[:, 2]*f+K[1, 2]).astype(int); k = (x >= 0) & (x < w) & (y >= 0) & (y < h); d = np.full((h, w), np.inf); np.minimum.at(d, (y[k], x[k]), P[k, 2]); d[~np.isfinite(d)] = 0
    return C.clip(0, 255).astype(np.uint8), d.astype(np.float32), K
