"""Own scenes with clutter: things in space, painted outlines without a depth step (tiles, posters, stripes). Cloud moved by a vector (cm: side, down, ahead) and turned; what the truth is off, what (a), (b) and the outline check say. Uses judge's hit() copied, project's cells, front, change, fit, edge_score."""
import sys, os, time
ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, ROOT+'/code'); sys.dont_write_bytecode = True
import numpy as np, cv2; cv2.setNumThreads(1)
import x6_truth as t
from scipy.spatial.transform import Rotation as Ro

def row(kind, W, H, speed=0.):
    f = W/2/np.tan(np.radians(32.5)); r = dict(id='n', set=kind, scene='n', K=[[f, 0, (W-1)/2], [0, f, (H-1)/2], [0, 0, 1.]], wh=[W, H], R=np.eye(3).tolist(), t=[0, 0, 0])
    if kind == 'trucks':
        q = Ro.from_matrix(np.array([[0, 0, 1.], [-1, 0, 0], [0, -1, 0]])).as_quat()[[3, 0, 1, 2]].tolist(); r.update(cam=dict(q=q, t=[0, 0, 0]), poses=[[int(x), speed*x*1e-6, 0, 0, 1, 0, 0, 0] for x in range(-150000, 150001, 10000)])
    return r

def hit(o, d, B, planes):
    o = np.broadcast_to(o, d.shape); T = np.full(d.shape[:-1], np.inf); I = np.full(d.shape[:-1], -1); A = np.zeros(d.shape[:-1], int); n = 0
    with np.errstate(all='ignore'):
        for ax, val in planes:
            s = (val-o[..., ax])/d[..., ax]; m = (s > 1e-6) & (s < T); T = np.where(m, s, T); I = np.where(m, n, I); A = np.where(m, ax, A); n += 1
        for b in B:
            a = (np.array(b[:3])-o)/d; c = (np.array(b[3:])-o)/d; l = np.minimum(a, c); lo = l.max(-1); hi = np.maximum(a, c).min(-1); m = (lo > 1e-6) & (lo <= hi) & (lo < T); T = np.where(m, lo, T); I = np.where(m, n, I); A = np.where(m, l.argmax(-1), A); n += 1
    return T, I, A

def paint(r, B, planes, g):
    K = np.array(r['K']); v, u = np.mgrid[:r['wh'][1], :r['wh'][0]].astype(float); d = np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones(u.shape)], -1); T, I, A = hit(np.zeros(3), d, B, planes)
    X = d*np.where(np.isfinite(T), T, 90)[..., None]; n = len(planes)+len(B); base = g.uniform(40, 215, n+1); im = base[I]+np.array([-18, 14, 0])[A]
    for k in range(len(planes)):                       # posters and windows on walls, joints on floors: outlines without a depth step
        ax = planes[k][0]; p, q = [X[..., j] for j in range(3) if j != ax]; m = I == k
        if ax == 1: im = np.where(m & ((np.mod(p, .8) < .03) | (np.mod(q, .8) < .03)), im-35, im)
        else:
            for _ in range(10):
                a, b = g.uniform(-1, 1)*(6 if ax else 25), g.uniform(-3, 1); w, h = g.uniform(.3, 1.6), g.uniform(.3, 1.4); s = g.choice([-1, 1])*g.uniform(20, 70); im = np.where(m & (abs((p if ax else q)-a) < w/2) & (abs((q if ax else p)-b) < h/2), im+s, im)
    for k in range(len(B)):
        if g.random() < .5: im = np.where((I == len(planes)+k) & (np.mod(X[..., 1], g.uniform(.2, .5)) < .1), im-40, im)
    im = im+5*np.sin(7*X[..., 0])*np.sin(9*X[..., 1]+5*X[..., 2])+g.normal(0, 3, im.shape); return cv2.cvtColor(cv2.GaussianBlur(im.clip(0, 255).astype(np.float32), (0, 0), .7).astype(np.uint8), cv2.COLOR_GRAY2BGR)

def rect(P, ax, val, lo, hi, s, g):
    i, j = [k for k in range(3) if k != ax]; n = int((hi[i]-lo[i])*(hi[j]-lo[j])*s); p = np.empty((n, 3), np.float32); p[:, ax] = val; p[:, i] = g.uniform(lo[i], hi[i], n); p[:, j] = g.uniform(lo[j], hi[j], n); P.append(p)

def foot(kind, g):
    B = []; f = 1.5
    if kind == 'room': w1, w2, end, far, top, n, mm = -g.uniform(1.8, 3.2), g.uniform(1.8, 3.2), g.uniform(4, 7.5), 7, -1.1, 14, 20
    if kind == 'street': w1, w2, end, far, top, n, mm = -g.uniform(2.5, 5.5), g.uniform(2.5, 5.5), g.uniform(14, 26), 13, -5, 18, 30
    if kind == 'square': w1, w2, end, far, top, n, mm = -g.uniform(9, 12), g.uniform(9, 12), g.uniform(16, 24), 13, -4, 20, 32
    for i in range(n):
        z = g.uniform(1.6, min(far, end-.3)); x = g.uniform(-.62, .62)*z; k = g.random()
        if k < .3: w, h, l = (g.uniform(.05, .14),)*2, g.uniform(1.6, 3), .1; w = w[0]                 # post
        elif k < .75: w, h, l = g.uniform(.3, 1.2), g.uniform(.4, 1.9), g.uniform(.2, .9)
        else: w, h, l = g.uniform(.4, 1.6), .06, g.uniform(.4, .9)                                    # board in the air (table, awning)
        y = f if k < .75 else f-g.uniform(.5, 2.3); x = np.clip(x, w1+w/2, w2-w/2); B.append((x-w/2, max(y-h, top), z, x+w/2, y, z+l))
    planes = [(1, f), (0, w1), (0, w2), (2, end)]+([(1, top)] if kind == 'room' else []); lo, hi = np.array([w1, top, .3]), np.array([w2, f, end]); P = []; s = (1000/mm)**2
    for ax, val in planes: rect(P, ax, val, lo, hi, s, g)
    for b in B:
        for ax in range(3):
            for val in (b[ax], b[ax+3]): rect(P, ax, val, np.array(b[:3]), np.array(b[3:]), s, g)
    return B, planes, np.concatenate(P)

def road(g):
    f = 2.1; B = []
    for _ in range(26):
        z = g.uniform(3.5, 70)**1.; x = g.choice([-1, 1])*g.uniform(1.8, 14); k = g.random(); w, h, l = (.18, g.uniform(3, 8), .18) if k < .35 else (g.uniform(1.6, 2.6), g.uniform(1.3, 3.6), g.uniform(3.5, 9)) if k < .65 else (g.uniform(.4, 3), g.uniform(.6, 3), g.uniform(.5, 4)); B.append((x-w/2, f-h, z, x+w/2, f, z+l))
    return B, [(1, f), (0, -g.uniform(12, 24)), (0, g.uniform(12, 24))]

def shoot(o, B, planes, g, roof=False):
    az = np.radians(np.arange(-46, 46, .2)); el = np.radians(np.linspace(-45, 45, 64) if roof else np.r_[-25, -19, -14:-6, np.linspace(-6, 3, 50), 5, 8, 11, 15]); e, a = np.meshgrid(el, az, indexing='ij'); d = np.stack([np.cos(e)*np.sin(a), -np.sin(e), np.cos(e)*np.cos(a)], -1).reshape(-1, 3)
    T, I, _ = hit(np.array(o), d, B, planes); k = np.isfinite(T) & (T < 150); k &= ~((I > 0) & (I < 3) & ((o+d*np.where(k, T, 0)[:, None])[:, 1] < -9)); T = T+g.normal(0, .02, T.shape); return (o+d*np.where(k, T, 0)[:, None])[k].astype(np.float32)

def scene(kind, seed):
    g = np.random.default_rng([77, seed, *map(ord, kind)])
    if kind == 'road': r = row('trucks', 816, 612, float(g.uniform(0, 20))); B, pl = road(g); return r, B, pl, shoot([.13, -.1, 0], B, pl, g), shoot([-.9, -1.5, -.6], B, pl, g, True), paint(r, B, pl, g)
    r = row('wanderland', 760, 570); B, pl, P = foot(kind, g); return r, B, pl, P, None, paint(r, B, pl, g)

def true_err(r, B, pl, G):
    K = np.array(r['K']); h = np.isfinite(G[0]); o = np.full(G[0].shape, np.nan); d = np.stack([(G[1][h]-K[0, 2])/K[0, 0], (G[2][h]-K[1, 2])/K[1, 1], np.ones(h.sum())], -1); o[h] = np.log(G[0][h]/hit(np.zeros(3), d, B, pl)[0]); return o

def one(S, cm, deg=(0, 0, 0), fit=True, extra=None):
    """cm: side, down, ahead. Returns truth grid, true ln error, (a), (b), (c), notes"""
    r, B, pl, P0, R0, img = S; T = lambda P: (Ro.from_euler('xyz', deg, degrees=True).apply(P)+np.array(cm)/100).astype(np.float32); P = T(P0 if extra is None else np.r_[P0, extra]); P = P[P[:, 2] > .05]; bad = np.zeros(len(P), bool)
    G, at, _ = t.cells(P, bad, r); k = t.front(P, r, True)[3]; s = t.cells(P[k], bad[k], r)[0][0]; gone, lost = t.unclear(G[0], s, t.BANDS[r['set']]); G[:, gone] = np.nan; o = dict(d=G[0], true=true_err(r, B, pl, G), a=np.log(s/G[0]), cover=np.isfinite(G[0]).mean())
    if fit:
        e = t.edge_score(P, r, img); x, V, n = t.fit(P, r, img); o.update(steps=n, yes=float('nan') if e is None else e[0]/e[1], at_limit=float('nan') if x is None else abs(x).max()); o['b'] = np.full(G[0].shape, np.nan) if x is None else t.change(P, r, t.cells(t.moved(P, x, V), bad, r)[0]); o['x'] = np.zeros(7) if x is None else np.r_[x, np.zeros(7-len(x))]
        if R0 is not None: Q = T(R0); o['c'] = t.change(P, r, t.cells(Q[Q[:, 2] > .05], np.zeros((Q[:, 2] > .05).sum(), bool), r)[0]); 
    return o
