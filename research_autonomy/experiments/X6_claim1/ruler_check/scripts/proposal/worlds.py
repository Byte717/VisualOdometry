"""Made-up worlds for the wide search. x right, y down, z ahead; metres. Caster after the auditor's w.py, with bushes, painted edges, things only in the photo and things only in the laser."""
import sys, os
import numpy as np, cv2
cv2.setNumThreads(1)
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code')
import x6_truth as g
from scipy.spatial.transform import Rotation as Ro

def ball(o, d, c, R):
    m = o-c; A = (d*d).sum(1); B = (m*d).sum(1); C = (m*m).sum(1)-R*R; q = B*B-A*C; h = (-B-np.sqrt(np.maximum(q, 0)))/A; return h, (q > 0) & (h > 1e-6)

def cast(o, d, S):
    """o: 3 or n x 3, d: n x 3. Returns distance in units of d and object number."""
    o = np.broadcast_to(o, d.shape); n = len(d); t = np.full(n, np.inf); k = np.full(n, -1)
    with np.errstate(all='ignore'):
        for i, s in enumerate(S):
            if s[0] == 'plane':
                a, c = s[1], s[2]; h = (c-o[:, a])/d[:, a]; ok = h > 1e-6
            elif s[0] == 'ball': h, ok = ball(o, d, np.array(s[1]), s[2])
            elif s[0] == 'bush':               # ('bush', centre, reach, list of balls)
                q = np.flatnonzero(ball(o, d, np.array(s[1]), s[2])[1]); h = np.full(n, np.inf); oo, dd = o[q], d[q]; hh = np.full(len(q), np.inf)
                for c, R in s[3]:
                    x, y = ball(oo, dd, np.array(c), R); hh = np.where(y & (x < hh), x, hh)
                h[q] = hh; ok = np.isfinite(h)
            elif s[0] == 'post':
                x, z, R, y0, y1 = s[1:]; mx, mz = o[:, 0]-x, o[:, 2]-z; A = d[:, 0]**2+d[:, 2]**2; B = mx*d[:, 0]+mz*d[:, 2]; C = mx**2+mz**2-R*R; q = B*B-A*C; h = (-B-np.sqrt(q))/A; y = o[:, 1]+d[:, 1]*h; ok = (q > 0) & (h > 1e-6) & (y > y0) & (y < y1)
            else:
                c, e, w = np.array(s[1]), np.array(s[2]), s[3]; Q = Ro.from_euler('y', w).as_matrix(); oo, dd = (o-c)@Q, d@Q; a, b = (-e-oo)/dd, (e-oo)/dd; h = np.minimum(a, b).max(1); ok = (h > 1e-6) & (h <= np.maximum(a, b).min(1))
            u = ok & (h < t); t[u] = h[u]; k[u] = i
    return t, k

def colour(X, k, S, seed, busy):
    """Grey value. busy: painted things with sharp edges on every face (windows, slabs, posters, shadows), which the laser cannot see."""
    G = np.random.default_rng(seed+999); n = len(S)+1; base = G.uniform(40, 210, n); X = np.where(np.isfinite(X), X, 0); f = G.uniform(1.2, 6, (n, 3)); p = G.uniform(0, 6, (n, 3)); a = G.uniform(4, 22, n)
    v = base[k]+np.sign(np.sin(X*f[k]+p[k])).prod(1)*a[k]*(1 if not busy else .6)+6*np.sin(3.1*X[:, 0]+1.7*X[:, 2])
    if busy:
        big = np.array([s[0] == 'plane' for s in S]+[False]); step = np.where(big, 1.6, .35)[k]; q = X/step[:, None]+p[k]; c = np.floor(q); r = q-c; mix = np.sin(c@np.array([12.99, 78.23, 37.72])+k*5.1)*43758.5; mix = mix-np.floor(mix); inside = ((r > .22) & (r < .8)).sum(1) >= 2       # patches: windows, posters, slabs
        v = v+np.where(inside & (mix > .35), (mix-.62)*230, 0); lines = (r < .03).any(1) & big[k]; v = v-25*lines
        sh = np.floor((X@np.array([.8, -.3, .55]))/1.7+p[0, 0]); v = np.where((np.sin(sh*91.7)*4375.8 % 1) > .6, .6*v, v)              # shadows across everything
    return np.clip(np.where(k < 0, 235, v), 0, 255)

def things(G, h, L, R, E, n):
    S = []
    for _ in range(n):
        z = np.exp(G.uniform(np.log(1.5), np.log(min(E, 14)))); x = G.uniform(max(L+.3, -.62*z), min(R-.3, .62*z)); q = G.random()
        if q < .4: e = np.array([G.uniform(.08, .6), G.uniform(.2, .95), G.uniform(.08, .6)]); S.append(('box', (x, h-e[1], z+e[2]), e, G.uniform(-.8, .8)))
        elif q < .7: S.append(('post', x, z, G.uniform(.02, .2), h-G.uniform(.8, 3), h))
        elif q < .85: e = np.array([G.uniform(.15, .5), G.uniform(.1, .4), .03]); S.append(('box', (x, h-G.uniform(1.6, 2.8), z), e, G.uniform(-.5, .5)))       # signs in the air
        else: r = G.uniform(.12, .5); S.append(('ball', (x, h-r, z), r))
    return S

def bush(G, h, L, R, E):
    z = G.uniform(3, min(E, 12)); x = G.uniform(max(L+.6, -.6*z), min(R-.6, .6*z)); r = G.uniform(.4, .9); y = h-G.uniform(r, 2.2); B = [((x, y, z)+G.normal(size=3)*r*.42, G.uniform(.05, .16)) for _ in range(35)]; B = [(c, q) for c, q in B if np.linalg.norm(c-np.array([x, y, z])) < r]; return ('bush', (x, y, z), r+.17, B)

def walk(G, busy):
    """On foot. Returns what both see, what only the photo sees, what only the laser sees."""
    h = G.uniform(1.4, 1.7); L, R, E = -G.uniform(2.5, 8), G.uniform(2.5, 8), G.uniform(9, 26); S = [('plane', 1, h), ('plane', 0, L), ('plane', 0, R), ('plane', 2, E)]+([('plane', 1, h-G.uniform(2.6, 4))] if G.random() < .4 else [])
    if not busy: return S+things(G, h, L, R, E, G.integers(9, 15)), [], []
    S += things(G, h, L, R, E, G.integers(18, 34))+[bush(G, h, L, R, E) for _ in range(G.integers(0, 4))]; return S, things(G, h, L, R, E, 2), things(G, h, L, R, E, 1)

def rays(r):
    K = np.array(r['K']); W, H = r['wh']; v, u = np.mgrid[:H, :W]; return np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones(u.shape)], -1).reshape(-1, 3)

def row(W, R, c, kind='wanderland'):
    H = W*3//4; f = W/2/g.HALF; return dict(id='x', set=kind, scene='s', K=[[f, 0, (W-1)/2], [0, f, (H-1)/2], [0, 0, 1.]], wh=[W, H], R=R.T.tolist(), t=(-R.T@c).tolist())

def picture(r, R, c, S, seed, busy):
    d = rays(r)@R.T; t, k = cast(c, d, S); W, H = r['wh']; i = colour(c+d*np.where(np.isfinite(t), t, 0)[:, None], k, S, seed, busy).reshape(H, W).astype(np.float32); i = cv2.GaussianBlur(i, (0, 0), .6)+np.random.default_rng(seed).normal(0, 3 if busy else 2, i.shape); return cv2.cvtColor(i.clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

def depth_at(r, R, c, S, u, v):
    K = np.array(r['K']); d = np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones(len(u))], -1)@R.T; return cast(c, d, S)[0]

def scan(S, seats, n, G, noise):
    O = []
    for s in seats:
        d = G.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1)[:, None]; t = cast(np.array(s, float), d, S)[0]; k = (t < 60) & (t > .3); O.append(np.array(s)+d[k]*(t[k]+G.normal(0, noise, k.sum()))[:, None])
    return np.concatenate(O)

def foot(seed, W=760, busy=True, n=130000):
    G = np.random.default_rng(seed); S, eye, las = walk(G, busy); R = Ro.from_euler('xy', [-G.uniform(-2, 14), G.uniform(-12, 12)], degrees=True).as_matrix(); c = np.zeros(3); r = row(W, R, c); img = picture(r, R, c, S+eye, seed, busy); P = scan(S+las, [(0, .05, -.05), (.25, 0, -1.1), (-.3, 0, 1.0), (.1, 0, -2.2)], n, G, .008 if busy else .004)@R; return r, img, P, lambda u, v: depth_at(r, R, c, S+las, u, v)

CAM = Ro.from_euler('y', -15, degrees=True).as_matrix(); C0 = np.array([-1.4, -2.1, 5.1])
def truck(seed, busy=True, W=816, speed=None, n=260000):
    """Truck: camera 15 degrees to the left, 2.1 m up; the side laser stands beside it. One cloud, already at the photo's moment."""
    G = np.random.default_rng(1000+seed); speed = G.choice([0, 8, 14, 20]) if speed is None else speed; S = [('plane', 1, 0.), ('plane', 0, -G.uniform(9, 22)), ('plane', 0, G.uniform(9, 22)), ('plane', 2, G.uniform(45, 95))]
    def one():
        z = np.exp(G.uniform(np.log(6), np.log(60))); x = G.choice([-1, 1])*G.uniform(2.6, 9)-.27*z*(G.random() < .6); q = G.random()
        if q < .4: e = np.array([G.uniform(.3, 1.2), G.uniform(.4, 1.6), G.uniform(.4, 2.4)]); return ('box', (x, -e[1], z+e[2]), e, G.uniform(-.5, .5))
        if q < .8: return ('post', x, z, G.uniform(.05, .35), -G.uniform(2, 7), 0.)
        c = np.array([x, -G.uniform(1.5, 4), z]); b = G.uniform(.8, 1.8); return ('bush', c, b+.4, [(c+G.normal(size=3)*b*.42, G.uniform(.12, .4)) for _ in range(30)])
    S += [one() for _ in range(G.integers(28, 48) if busy else G.integers(14, 24))]; eye, las = ([one() for _ in range(2)], [one()]) if busy else ([], [])
    r = row(W, CAM, C0, 'trucks'); q = Ro.from_matrix(np.array([[0, 0, 1.], [-1, 0, 0], [0, -1, 0]])@CAM).as_quat()[[3, 0, 1, 2]].tolist(); r.update(poses=[[int(x), speed*x*1e-6, 0, 0, 1, 0, 0, 0] for x in np.arange(-300000, 300001, 10000)], cam=dict(q=q, t=[5.1, 1.4, 2.1])); img = picture(r, CAM, C0, S+eye, seed, busy)
    az = G.uniform(-1.3, 1.3, n); el = G.uniform(-.45, .26, n); d = np.stack([np.sin(az)*np.cos(el), -np.sin(el), np.cos(az)*np.cos(el)], 1); o = np.array([-1.3, -2.2, 5.0]); h = cast(o, d, S+las)[0]; k = (h < 200) & (h > .5); P = (o+d[k]*(h[k]+G.normal(0, .015, k.sum()))[:, None]-C0)@CAM; return r, img, P, lambda u, v: depth_at(r, CAM, C0, S+las, u, v), float(speed)
