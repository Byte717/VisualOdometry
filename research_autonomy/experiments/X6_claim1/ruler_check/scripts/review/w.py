"""Reviewer's own made-up worlds: turned boxes, posts, slat fences, leaves, painted facades; day, blur, night; moving cars. Own caster. x right, y down, z ahead, metres."""
import sys, os
sys.dont_write_bytecode = True
import numpy as np, cv2
cv2.setNumThreads(1)
F = np.float32

def h3(q, s=0.):
    v = np.sin(q[:, 0]*12.9898+q[:, 1]*78.233+q[:, 2]*37.719+s)*43758.5453; return v-np.floor(v)

class World:
    """things: dicts with kind, bounding ball (c, R), and who sees them: 'all', 'eye', 'las'."""
    def __init__(s, ground, walls=()): s.y = ground; s.walls = list(walls); s.T = []
    def box(s, x, z, w, h, l, yaw=0., y=None, who='all', move=(0, 0)):
        y = s.y if y is None else y; c = np.array([x, y-h/2, z]); s.T.append(dict(k='box', c=c, e=np.array([w, h, l])/2, yaw=yaw, R=np.linalg.norm([w, h, l])/2, who=who, move=np.array([move[0], 0, move[1]])))
    def post(s, x, z, r, h, y=None, who='all'):
        y = s.y if y is None else y; s.T.append(dict(k='post', c=np.array([x, y-h/2, z]), r=r, h=h, R=np.hypot(r, h/2), who=who, move=np.zeros(3)))
    def fence(s, x, z, w, h, yaw, period, duty, y=None):
        y = s.y if y is None else y; s.T.append(dict(k='fence', c=np.array([x, y-h/2, z]), w=w, h=h, yaw=yaw, period=period, duty=duty, R=np.hypot(w, h)/2, who='all', move=np.zeros(3)))
    def bush(s, x, y, z, R, p=.10, cell=.09): s.T.append(dict(k='bush', c=np.array([x, y, z]), R=R, p=p, cell=cell, who='all', move=np.zeros(3)))

    def cast(s, o, d, eye):
        """o: 3, d: n x 3 (any length). Distance in units of d, thing number (0 ground, 1.. walls, then things; -1 sky), and the normal's kind (0,1,2) for shading."""
        o = np.asarray(o, float); n = len(d); T = np.full(n, np.inf, F); I = np.full(n, -1); A = np.zeros(n, np.int8); L = np.linalg.norm(d, axis=1).astype(F)
        with np.errstate(all='ignore'):
            for i, (a, v) in enumerate([(1, s.y)]+s.walls):
                t = ((v-o[a])/d[:, a]).astype(F); m = (t > 1e-3) & (t < T); T[m] = t[m]; I[m] = i; A[m] = a
            k0 = 1+len(s.walls)
            for i, q in enumerate(s.T):
                if q['who'] == ('las' if eye else 'eye'): continue
                c = q['c']+(q['move'] if eye else 0)-o; D = np.linalg.norm(c); R = q['R']*1.001
                if D > R:
                    dot = d@(c/D).astype(F); j = np.flatnonzero(dot > L*np.sqrt(max(0, 1-(R/D)**2)))
                else: j = np.arange(n)
                if not len(j): continue
                r = d[j]; k = q['k']; ax = np.zeros(len(j), np.int8)
                if k in ('box', 'fence'):
                    cs, sn = np.cos(q['yaw']), np.sin(q['yaw']); x, z = cs*r[:, 0]-sn*r[:, 2], sn*r[:, 0]+cs*r[:, 2]; oo = -np.array([cs*c[0]-sn*c[2], c[1], sn*c[0]+cs*c[2]])
                if k == 'box':
                    dd = np.stack([x, r[:, 1], z], 1); a, b = (-q['e']-oo)/dd, (q['e']-oo)/dd; lo = np.minimum(a, b); t = lo.max(1); ax = lo.argmax(1).astype(np.int8); ok = (t > 1e-3) & (t <= np.maximum(a, b).min(1))
                elif k == 'fence':
                    t = -oo[2]/z; u = oo[0]+t*x; v = oo[1]+t*r[:, 1]; f = u/q['period']; ok = (t > 1e-3) & (abs(u) < q['w']/2) & (abs(v) < q['h']/2) & ((f-np.floor(f) < q['duty']) | (abs(abs(v)-q['h']/2+.05) < .05)); ax += 2
                elif k == 'post':
                    aa = r[:, 0]**2+r[:, 2]**2; bb = r[:, 0]*c[0]+r[:, 2]*c[2]; cc = c[0]**2+c[2]**2-q['r']**2; g = bb*bb-aa*cc; t = (bb-np.sqrt(g))/aa; ok = (g > 0) & (t > 1e-3) & (abs(t*r[:, 1]-c[1]) < q['h']/2)
                else:                          # leaves: voxels along the chord
                    aa = (r*r).sum(1); bb = r@c.astype(F); cc = c@c-q['R']**2; g = bb*bb-aa*cc; e = np.sqrt(np.maximum(g, 0)); t0, t1 = np.maximum((bb-e)/aa, 1e-3), (bb+e)/aa; t = np.full(len(j), np.inf); w = g > 0
                    for m in np.linspace(.02, .98, 14):
                        z_ = t0+(t1-t0)*m; p = o+r*z_[:, None]; hit = w & ~np.isfinite(t) & (h3(np.floor(p/q['cell']), i) < q['p']); t[hit] = z_[hit]
                    ok = np.isfinite(t); ax += 1
                m = ok & (t < T[j]); T[j[m]] = t[m]; I[j[m]] = i+k0; A[j[m]] = ax[m]
        return T, I, A

    def colour(s, X, I, A, seed, paint=1.):
        g = np.random.default_rng(seed); n = 2+len(s.walls)+len(s.T); base = g.uniform(35, 215, n); k0 = 1+len(s.walls); X = np.where(np.isfinite(X), X, 0); v = base[I]*np.array([.8, 1.1, 1.])[A]
        flat = I < k0; step = np.where(flat, 1.3, .45); q = X/step[:, None]+3.7*(I[:, None]+1); r = q-np.floor(q); c = h3(np.floor(q), 1.3); inside = ((r > .15) & (r < .85)).sum(1) >= 2; v = v+paint*np.where(inside & (c > .45), (c-.7)*260, 0)      # windows, posters, slabs: photo edges without a depth step
        v = v-paint*18*((r < .04).any(1) & flat); sh = np.floor((X@np.array([.75, -.35, .56]))/1.9); v = np.where(h3(np.stack([sh]*3, 1), 5.) > .65, .62*v, v)              # shadows across everything
        leaf = np.array([False]*k0+[q['k'] == 'bush' for q in s.T]+[False])[I]; v = np.where(leaf, 60+90*h3(np.floor(X/.05), 2.), v); return np.where(I < 0, 225, v+5*np.sin(5*X[:, 0]+3*X[:, 2]))

def cam(W, hfov=65.):
    H = W*3//4; f = W/2/np.tan(np.radians(hfov/2)); return dict(K=[[f, 0, (W-1)/2], [0, f, (H-1)/2], [0, 0, 1.]], wh=[W, H])

def rays(r, u=None, v=None):
    K = np.array(r['K'])
    if u is None: v, u = np.mgrid[:r['wh'][1], :r['wh'][0]]; u, v = u.ravel(), v.ravel()
    return np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones(len(u))], -1).astype(F)

def yaw(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def photo(w, r, R, c, seed, light, paint=1.):
    """R camera to world, c its place. light: day, blur, night. Returns the photo and the mask of moving things (0 = leave out)."""
    g = np.random.default_rng([seed, 5]); d = rays(r); D = (d@R.T).astype(F); T, I, A = w.cast(c, D, True); v = w.colour(np.asarray(c)+D*T[:, None], I, A, seed, paint); W, H = r['wh']; im = v.reshape(H, W).astype(F); s = W/800
    if light == 'night':                       # a quarter of the contrast, falling off with distance and to the edges, much noise
        z = np.where(np.isfinite(T), T, 80).reshape(H, W); im = 14+im*(.10+.35*np.exp(-z/12.)); im = cv2.GaussianBlur(im, (0, 0), 1.*s); im = im+g.normal(0, 5, im.shape)
    elif light == 'blur':                      # hand or road shake: 7 pixels at 800 wide, plus some defocus
        k = max(3, int(round(7*s))); a = g.uniform(0, np.pi); K = np.zeros((k, k), F); [K.__setitem__((int(round((k-1)/2*(1+t*np.sin(a)))), int(round((k-1)/2*(1+t*np.cos(a))))), 1) for t in np.linspace(-1, 1, 4*k)]; im = cv2.GaussianBlur(cv2.filter2D(im, -1, K/K.sum()), (0, 0), 1.2*s)+g.normal(0, 3, im.shape)
    else: im = cv2.GaussianBlur(im, (0, 0), .7)+g.normal(0, 2.5, im.shape)
    b = cv2.imencode('.jpg', im.clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])[1]; k0 = 1+len(w.walls); go = np.array([False]*k0+[abs(q['move']).sum() > 0 for q in w.T]+[False])[I].reshape(H, W); return cv2.imdecode(b, 1), np.where(go, 0, 255).astype(np.uint8)

def rings(w, at, R, g, rate=.2):
    """One turn of a 64-beam laser at `at` (world), R camera to world; beams as in the project's notes. Points in world axes."""
    e = np.radians(np.r_[-25, -19, -14:-6, np.linspace(-6, 3, 50), 5, 8, 11, 15]); a = np.radians(np.arange(-45, 45, rate)); e, a = (x.ravel() for x in np.meshgrid(e, a, indexing='ij')); d = np.stack([np.cos(e)*np.sin(a), -np.sin(e), np.cos(e)*np.cos(a)], 1)@R.T; T, _, _ = w.cast(at, d.astype(F), False); k = np.isfinite(T) & (T < 150); return np.asarray(at)+d[k]*(T[k]+g.normal(0, .02, k.sum()))[:, None]

def scan(w, C, g, n=130000, noise=.012):
    """Walked scan: random directions from several places."""
    P = []
    for c in C:
        d = g.normal(size=(n, 3)); d[:, 1] *= .55; d[:, 2] = np.abs(d[:, 2])*1.2-.15; d /= np.linalg.norm(d, axis=1)[:, None]; T, _, _ = w.cast(c, d.astype(F), False); k = np.isfinite(T) & (T < 60); P.append(np.asarray(c)+d[k]*(T[k]+g.normal(0, noise, k.sum()))[:, None])
    return np.concatenate(P)

def lay(g, n, z0, z1, x=.6): z = np.exp(g.uniform(np.log(z0), np.log(z1), n)); return g.uniform(-x, x, n)*z, z

def make(kind, seed):
    """-> world, set, photo width. Seven kinds of place."""
    g = np.random.default_rng([77, seed, sum(map(ord, kind))]); u = g.uniform
    if kind == 'market':                       # on foot, crowded: stalls, posts, slats, bushes, painted fronts
        w = World(1.55, [(0, -u(3.5, 8)), (0, u(3.5, 8)), (2, u(12, 28))]); X, Z = lay(g, 70, 1.6, 14)
        for x, z in zip(X, Z):
            k = g.random()
            if k < .45: w.box(x, z, u(.2, 1.3), u(.3, 2.2), u(.2, 1.2), u(0, 3.1))
            elif k < .65: w.post(x, z, u(.02, .1), u(1, 3))
            elif k < .8: w.box(x, z, u(.4, 2), u(.1, .5), u(.1, .8), u(0, 3.1), y=1.55-u(1.5, 2.6))
            elif k < .9: w.box(x, z, u(.2, .8), u(.3, 1.6), .3, u(0, 3.1), who=g.choice(['eye', 'las']))
            else: w.bush(x, 1.55-u(.3, 1.5), z, u(.3, .8))
        for _ in range(3): x, z = lay(g, 1, 3, 9); w.fence(x[0], z[0], u(1.5, 4), u(.9, 1.8), u(-.5, .5), u(.1, .25), u(.35, .6))
    elif kind == 'indoor':                     # hall: walls, shelves with slats, doors, tables
        a = u(2, 5); w = World(1.5, [(0, -a), (0, a), (2, u(7, 18)), (1, -u(1, 1.6))]); X, Z = lay(g, 22, 1.4, 10)
        for x, z in zip(X, Z): w.box(np.clip(x, -a, a), z, u(.3, 1.2), u(.5, 2.), u(.3, .8), g.choice([0, 0, u(0, 3)])); 
        for q in (-1, 1): w.fence(q*(a-.4), u(3, 8), u(2, 5), 2., np.pi/2, .4, .12)
        [w.post(u(-a, a), u(2, 9), u(.03, .2), 2.6) for _ in range(4)]
    elif kind == 'park':                       # leaves, trunks, a bench, a rail
        w = World(1.55); X, Z = lay(g, 16, 2.5, 22, .7)
        for x, z in zip(X, Z): R = u(.9, 2.2); w.post(x, z, u(.07, .22), 4); w.bush(x, 1.55-u(2.4, 3.6), z, R, .12, .12)
        X, Z = lay(g, 14, 2, 15); [w.bush(x, 1.55-u(.1, .5), z, u(.3, .9)) for x, z in zip(X, Z)]; X, Z = lay(g, 7, 2, 12); [w.box(x, z, u(.3, 1.6), u(.4, 1.1), u(.3, .6), u(0, 3)) for x, z in zip(X, Z)]; w.fence(u(-3, 3), u(4, 10), 6, 1., u(-.6, .6), .14, .3)
    elif kind == 'square':                     # open paved square, few things
        w = World(1.55, [(2, u(20, 45))]); X, Z = lay(g, 11, 2.5, 22)
        for x, z in zip(X, Z): (w.box(x, z, u(.3, 1.6), u(.4, 1.8), u(.3, 1.2), u(0, 3)) if g.random() < .6 else w.post(x, z, u(.04, .15), u(1, 4)))
    elif kind == 'city':                       # truck in a street: cars (some move), poles, trees, painted houses, signs
        w = World(2.1, [(0, -u(8, 16)), (0, u(8, 16)), (2, u(60, 110))]); X, Z = lay(g, 42, 5, 60)
        for x, z in zip(X, Z):
            k = g.random()
            if k < .35: w.box(x, z, 1.8, u(1.4, 1.9), 4.4, u(-.15, .15), move=(0, 0) if g.random() < .65 else (u(-.1, .1), g.choice([-1, 1])*u(.15, .6)))
            elif k < .6: w.post(x, z, u(.05, .15), u(3, 7))
            elif k < .75: w.box(x, z, u(.5, 1.2), u(.5, 1.2), .06, u(-.3, .3), y=2.1-u(1.8, 3.5)); w.post(x, z+.05, .04, 3.5)
            elif k < .88: w.post(x, z, u(.12, .25), 5); w.bush(x, 2.1-u(3.5, 5), z, u(1.2, 2.5), .12, .2)
            else: w.box(x, z, u(.4, 2.5), u(.8, 3), u(.4, 3), u(0, 3))
    elif kind == 'rural':                      # open road, guard rail posts, far trees, few signs
        w = World(2.1); [w.box(q*u(4, 6), z, .12, .8, .12, 0) for q in (-1, 1) for z in np.arange(5, 45, u(3, 5))]; X, Z = lay(g, 14, 25, 90, .7)
        for x, z in zip(X, Z): w.post(x, z, .25, 6); w.bush(x, 2.1-u(4, 6), z, u(2, 4), .12, .3)
        X, Z = lay(g, 6, 8, 60); [w.box(x, z, u(.5, 1.8), u(.6, 1.8), .5, u(-.4, .4)) for x, z in zip(X, Z)]
    elif kind == 'depot':                      # containers, trailers, pallets with slats, lamp posts
        w = World(2.1); X, Z = lay(g, 16, 9, 60)
        for x, z in zip(X, Z): w.box(x, z, 2.5, u(2.6, 4), u(6, 12), g.choice([0, np.pi/2, u(-.2, .2)]))
        X, Z = lay(g, 12, 5, 40); [w.box(x, z, u(.8, 1.4), u(.3, 1.6), u(.8, 1.2), u(0, 3)) for x, z in zip(X, Z)]; [w.fence(*(q[0] for q in lay(g, 1, 7, 25)), u(3, 8), 2., u(-.5, .5), u(.12, .3), .3) for _ in range(3)]; X, Z = lay(g, 6, 8, 50); [w.post(x, z, .1, 7) for x, z in zip(X, Z)]
    w.T = [q for q in w.T if np.hypot(q['c'][0], q['c'][2])-q['R'] > .9]; return w, 'trucks' if kind in ('city', 'rural', 'depot') else 'wanderland', g
FOOT, ROAD = ('market', 'indoor', 'park', 'square'), ('city', 'rural', 'depot')

def scene(kind, seed, light, wide=None):
    """All photos of one scene: list of (row, photo, mask, cloud in the camera's frame, true(u, v))."""
    w, st, g = make(kind, seed); O = []; W = wide or (760 if st == 'wanderland' else 816)
    if st == 'trucks': poses = [(yaw(np.radians(a)), np.array([x, 0, 0.])) for a, x in ((-15, -1.2), (15, 1.2))]
    else: poses = [(yaw(np.radians(g.uniform(-12, 12))), np.array([g.uniform(-.4, .4), g.uniform(-.05, .05), g.uniform(-.4, .4)])) for _ in range(3)]; P = scan(w, [np.array([0, .02, -.05]), np.array([.5, 0, -1.2]), np.array([-.5, 0, .5]), np.array([.2, 0, 1.2])], g)
    for i, (R, c) in enumerate(poses):
        if st == 'trucks': P = rings(w, c+R@np.array([.1, -.1, -.1]), R, g)
        r = dict(cam(W), id=f'{kind}{seed}_{i}', set=st, scene=str(seed), R=np.eye(3).tolist(), t=[0, 0, 0]); im, m = photo(w, r, R, c, seed, light); Q = (P-c)@R; true = lambda u, v, R=R, c=c, r=r: w.cast(c, (rays(r, u, v)@R.T).astype(F), False)[0]; O.append((r, im, m, Q[Q[:, 2] > .05], true))
    return O
