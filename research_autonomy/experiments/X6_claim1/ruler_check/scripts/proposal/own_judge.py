# Own scenes of the judge: axis-aligned boxes and planes, own caster, none of the project's made-up helpers.
import sys, time
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code')
import numpy as np, cv2
cv2.setNumThreads(1)
import x6_truth as t

def row(W, H, kind='wanderland', fov=65., speed=0.):
    f = W/2/np.tan(np.radians(fov/2)); r = dict(id='j', set=kind, scene='j', K=[[f, 0, (W-1)/2], [0, f, (H-1)/2], [0, 0, 1.]], wh=[W, H], R=np.eye(3).tolist(), t=[0, 0, 0])
    if kind == 'trucks':       # truck axes: ahead, left, up; camera looks ahead
        from scipy.spatial.transform import Rotation as Q
        q = Q.from_matrix(np.array([[0, 0, 1.], [-1, 0, 0], [0, -1, 0]])).as_quat()[[3, 0, 1, 2]].tolist()
        r.update(cam=dict(q=q, t=[0, 0, 0]), poses=[[int(x), speed*x*1e-6, 0, 0, 1, 0, 0, 0] for x in range(-150000, 150001, 10000)])
    return r

def rays(r):
    K = np.array(r['K']); v, u = np.mgrid[:r['wh'][1], :r['wh'][0]].astype(float); return np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones(u.shape)], -1)

def hit(o, d, boxes, floor=None, walls=()):
    """first thing on each ray; boxes (x0,y0,z0,x1,y1,z1); floor = y of the ground (+y down); walls = (axis, value). Returns t and the number of the thing (0 floor, 1.. walls, then boxes), -1 = nothing"""
    o = np.broadcast_to(o, d.shape); T = np.full(d.shape[:-1], np.inf); I = np.full(d.shape[:-1], -1); n = 0
    with np.errstate(all='ignore'):
        for ax, val in ([(1, floor)] if floor is not None else [])+list(walls):
            s = (val-o[..., ax])/d[..., ax]; m = (s > 1e-6) & (s < T); T = np.where(m, s, T); I = np.where(m, n, I); n += 1
        for b in boxes:
            a = (np.array(b[:3])-o)/d; c = (np.array(b[3:])-o)/d; lo = np.minimum(a, c).max(-1); hi = np.maximum(a, c).min(-1); m = (lo > 1e-6) & (lo <= hi) & (lo < T); T = np.where(m, lo, T); I = np.where(m, n, I); n += 1
    return T, I

def paint(r, boxes, floor, walls, seed=1, o=(0, 0, 0)):
    d = rays(r); T, I = hit(np.array(o, float), d, boxes, floor, walls); g = np.random.default_rng(seed).uniform(30, 225, I.max()+2)[I]; X = np.array(o)+d*np.where(np.isfinite(T), T, 50)[..., None]
    g = g+6*np.sin(7*X[..., 0])*np.sin(9*X[..., 1]+5*X[..., 2]); n = np.random.default_rng(seed+1).normal(0, 2, g.shape); im = cv2.GaussianBlur((g+n).clip(0, 255).astype(np.float32), (0, 0), .7); return T, cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_GRAY2BGR)

def skin(boxes, floor, walls, lim, mm, g):
    """cloud over all faces (hidden ones too), random, mean spacing mm; lim = x0,x1,y0,y1,z0,z1 for floor and walls"""
    s = (1000/mm)**2; O = []
    def rect(ax, val, lo, hi):
        i, j = [k for k in range(3) if k != ax]; n = int((hi[i]-lo[i])*(hi[j]-lo[j])*s); p = np.empty((n, 3), np.float32); p[:, ax] = val; p[:, i] = g.uniform(lo[i], hi[i], n); p[:, j] = g.uniform(lo[j], hi[j], n); O.append(p)
    lo, hi = np.array(lim[::2], float), np.array(lim[1::2], float)
    for ax, val in [(1, floor)]+list(walls): rect(ax, val, lo, hi)
    for b in boxes:
        for ax in range(3):
            for val in (b[ax], b[ax+3]): rect(ax, val, np.array(b[:3]), np.array(b[3:]))
    return np.concatenate(O)

def alley(g, n=10):
    """street on foot: ground 1.5 m below the eye, houses left and right, one at the end"""
    B = []
    for _ in range(n):
        z = g.uniform(2, 14); x = g.uniform(-.55, .55)*z; w, h, l = g.uniform(.25, 1.1), g.uniform(.5, 2.4), g.uniform(.2, 1.); B.append((x-w/2, 1.5-h, z, x+w/2, 1.5, z+l))
    return B, 1.5, [(0, -5.), (0, 5.), (2, 18.)], (-5, 5, -5, 1.5, .5, 18)

med = lambda x: float(np.nanmedian(x)) if np.isfinite(x).sum() >= 20 else float('nan')
