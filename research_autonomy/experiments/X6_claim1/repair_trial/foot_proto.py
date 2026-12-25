"""PROTOTYPE, repair trial on foot: one shift (right, down, ahead) of the lens per scanner, from photo matches and filed poses alone. No laser, no depth model. Not used by any step of the run.
World -> camera of a filed pose: x = R X + t. True lens place = filed place + d, d in camera axes (right, down, ahead, metres), so x_true = x - d. A photo is taken t seconds after its stamp and read out over ru seconds along its short side.
usage: python foot_proto.py selftest            made-up walks, known shifts, a minute
       python foot_proto.py walk <folder>       the one walk marked as seen (images.bin, transforms.json, m1.npz of the earlier judge)"""
import json
import struct
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Rot

F = 400.                                       # focal length of the makers' straightened photos, 800 x 800, 90 degrees
LAG = 12                                       # each photo is matched with the next 12
CAP = 40                                       # matches kept per pair of photos, drawn by a fixed seed: the error of a pair sits in its two poses, not in its corners
# What a filed pose may be wrong by, from photo to photo (one sigma): turn (rad) and place (m), each as a jumping part and a part that drifts over SLOW seconds. Of 39 settings tried on the open walk all give the same shift within 5 mm; this one is in the middle.
POSE = dict(rj=np.radians(.06), tj=.003, rs=np.radians(.12), ts=.006, slow=20.)
PIX = .7                                       # pixels at F
PRIOR = np.array([.2, .2, .2, .05, .03, *[np.radians(1.)]*3])      # d free in practice; time 50 ms; read-out 30 ms; turn of the camera 1 degree


class Walk:
    """Poses at the photo times, own motion of the camera, and matches."""

    def __init__(s, T, R, t, v, w, lens, I=None, J=None, P=None, Q=None):
        s.T, s.R, s.t, s.v, s.w, s.lens, s.I, s.J, s.P, s.Q = T, R, t, v, w, lens, I, J, P, Q

    def part(s, keep):
        """The same walk with only these photos (numbers in order of time)."""
        n = -np.ones(len(s.T), int); n[keep] = np.arange(len(keep)); k = (n[s.I] >= 0) & (n[s.J] >= 0); return Walk(s.T[keep], s.R[keep], s.t[keep], s.v[keep], s.w[keep], s.lens, n[s.I[k]], n[s.J[k]], s.P[k], s.Q[k])

    def only(s, k):
        return Walk(s.T, s.R, s.t, s.v, s.w, s.lens, s.I[k], s.J[k], s.P[k], s.Q[k])

    def capped(s, cap=CAP, seed=0):
        g = np.random.default_rng(seed); k = g.permutation(len(s.I)); key = s.I[k]*100000+s.J[k]; o = np.argsort(key, kind='stable'); key = key[o]; first = np.r_[True, key[1:] != key[:-1]]; at = np.arange(len(key)); rank = at-np.maximum.accumulate(np.where(first, at, 0)); k = np.sort(k[o[rank < cap]]); return Walk(s.T, s.R, s.t, s.v, s.w, s.lens, s.I[k], s.J[k], s.P[k], s.Q[k])


def raw(p, L):
    """Straightened pixel -> place on the raw photo, -.5 .. .5 along the short side (the read-out runs along it)."""
    x, y = (p[:, 0]-F)/F, (p[:, 1]-F)/F; r = np.hypot(x, y)+1e-12; a = np.arctan(r); d = a*(1+L['k1']*a**2+L['k2']*a**4+L['k3']*a**6+L['k4']*a**8); return (L['fl_x']*x*d/r+L['cx'])/L['w']-.5


def small(w):
    """Turn matrices of small rotation vectors (n,3)."""
    return Rot.from_rotvec(w).as_matrix()


def cams(W, k, p, z):
    """World -> true camera for each match, for z = d(3), t, ru, turn(3)."""
    tau = z[3]+z[4]*raw(p, W.lens); Q = small(-W.w[k]*tau[:, None]); R = Q@W.R[k]; t = np.einsum('nij,nj->ni', Q, W.t[k]-W.v[k]*tau[:, None])-z[:3]
    if np.any(z[5:8]):
        A = small(z[None, 5:8])[0].T; R, t = A@R, t@A.T
    return R, t


def hom(p):
    return np.c_[(p-F)/F, np.ones(len(p))]


def gap(Ri, ti, Rj, tj, hp, hq):
    """Distance in pixels between a match and the line that the pose pair draws (Sampson)."""
    R = Rj@Ri.transpose(0, 2, 1); t = tj-np.einsum('nij,nj->ni', R, ti); a = np.cross(t, np.einsum('nij,nj->ni', R, hp)); n = np.einsum('ni,ni->n', hq, a); b = np.einsum('nji,nj->ni', R, np.cross(hq, t)); return F*n/np.sqrt(a[:, 0]**2+a[:, 1]**2+b[:, 0]**2+b[:, 1]**2+1e-12)


def turned(R, t, a, b):
    """Camera moved by a small turn a and way b in its own axes."""
    q = small(a[None])[0]; return q@R, t@q.T+b


def solve(W, free=5, pose=POSE, pix=PIX, rounds=12, soft=2.5, d0=None, world=True):
    """The shift, with every photo's own small pose error as an unknown that is held by its expected size. Returns z (8), the covariance of the free numbers, and the residuals."""
    n = len(W.T); m = len(W.I); hp, hq = hom(W.P), hom(W.Q); z = np.zeros(8); x = np.zeros((n, 6)); e = np.r_[[.002]*3, .002, .002, [.001]*3]; u = np.r_[[.001]*3, [.002]*3]
    if d0 is not None:
        z[:3] = d0
    D = abs(W.T[:, None]-W.T[None]); C = [np.linalg.inv(pose[a+'j']**2*np.eye(n)+pose[a+'s']**2*np.exp(-D/pose['slow'])) for a in 'rt']; H0 = np.zeros((free+6*n,)*2); H0[:free, :free] = np.diag(1/PRIOR[:free]**2)
    for k in range(6):
        at = free+6*np.arange(n)+k; H0[np.ix_(at, at)] = C[k//3]
    own = np.concatenate([np.arange(free)[None].repeat(m, 0), free+6*W.I[:, None]+np.arange(6), free+6*W.J[:, None]+np.arange(6)], 1)

    B3 = W.R if world else np.eye(3)[None].repeat(n, 0)       # pose errors x are kept in room axes: a drift of the path is fixed in the room, the shift is fixed in the camera

    def res(z, x):
        x = np.concatenate([np.einsum('nij,nj->ni', B3, x[:, :3]), np.einsum('nij,nj->ni', B3, x[:, 3:])], 1); Ri, ti = cams(W, W.I, W.P, z); Rj, tj = cams(W, W.J, W.Q, z); A, B = small(x[W.I, :3]), small(x[W.J, :3]); return A@Ri, np.einsum('nij,nj->ni', A, ti)+x[W.I, 3:], B@Rj, np.einsum('nij,nj->ni', B, tj)+x[W.J, 3:]
    cost = lambda r, y: pix**2*soft**2*np.log1p((r/pix/soft)**2).sum()/pix**2+y@H0@y
    c = res(z, x); r = gap(*c, hp, hq); y = np.r_[z[:free], x.ravel()]; now = cost(r, y); lam = 1e-3
    for _ in range(rounds):
        G = np.empty((m, free+12))
        for k in range(free):
            o = np.zeros(8); o[k] = e[k]; G[:, k] = (gap(*res(z+o, x), hp, hq)-gap(*res(z-o, x), hp, hq))/2/e[k]
        for k in range(6):
            a, b = np.zeros(3), np.zeros(3); (a if k < 3 else b)[k % 3] = u[k]; G[:, free+k] = (gap(*turned(c[0], c[1], a, b), c[2], c[3], hp, hq)-gap(*turned(c[0], c[1], -a, -b), c[2], c[3], hp, hq))/2/u[k]; G[:, free+6+k] = (gap(c[0], c[1], *turned(c[2], c[3], a, b), hp, hq)-gap(c[0], c[1], *turned(c[2], c[3], -a, -b), hp, hq))/2/u[k]
        for a, i in ((free, W.I), (free+3, W.I), (free+6, W.J), (free+9, W.J)):
            G[:, a:a+3] = np.einsum('ni,nij->nj', G[:, a:a+3], B3[i])
        w = 1/(1+(r/pix/soft)**2)/pix**2; N = free+6*n; B = np.einsum('ni,n,nj->nij', G, w, G); H = np.bincount((own[:, :, None]*N+own[:, None, :]).ravel(), B.ravel(), N*N).reshape(N, N)+H0; g = np.bincount(own.ravel(), (G*(w*r)[:, None]).ravel(), N)+H0@y
        for _ in range(6):
            s = np.linalg.solve(H+lam*np.diag(np.diag(H)), -g); y1 = y+s; z1 = z.copy(); z1[:free] = y1[:free]; x1 = y1[free:].reshape(n, 6); c1 = res(z1, x1); r1 = gap(*c1, hp, hq); new = cost(r1, y1)
            if new <= now:
                break
            lam *= 10
        else:
            break
        done = now-new < 1e-4*now and np.abs(s[:3]).max() < 2e-4; y, z, x, c, r, now = y1, z1, x1, c1, r1, new; lam = max(lam/10, 1e-6)
        if done:
            break
    ev = -.5*now-.5*np.linalg.slogdet(H)[1]+.5*np.linalg.slogdet(H0)[1]-m*np.log(pix); return z, np.linalg.inv(H)[:free, :free], r, x, ev       # ev: how well these sizes of the pose errors explain the photos (Laplace); it does not look at the shift


def plain(W, free=5, fs=.7, rounds=25):
    """The earlier adviser's way (selfcal, w1): single matches, no pose errors."""
    hp, hq = hom(W.P), hom(W.Q); e = np.r_[[.002]*3, .002, .002, [.001]*3]; z = np.zeros(8); f = lambda z: gap(*cams(W, W.I, W.P, z), *cams(W, W.J, W.Q, z), hp, hq); pr = np.r_[[9.]*3, .05, .03, [np.radians(1.)]*3][:free]; cost = lambda r, z: fs**2*np.log1p((r/fs)**2).sum()+((z[:free]/pr)**2).sum(); r = f(z); now = cost(r, z); lam = 1e-3
    for _ in range(rounds):
        G = np.stack([(f(z+o)-f(z-o))/2/e[k] for k in range(free) for o in [np.eye(8)[k]*e[k]]], 1); w = 1/(1+(r/fs)**2); H = (G*w[:, None]).T@G+np.diag(1/pr**2); g = G.T@(w*r)+z[:free]/pr**2
        for _ in range(8):
            s = np.linalg.solve(H+lam*np.diag(np.diag(H)), -g); z1 = z.copy(); z1[:free] += s; r1 = f(z1); new = cost(r1, z1)
            if new <= now:
                break
            lam *= 10
        else:
            break
        done = np.abs(s[:3]).max() < 1e-4; z, r, now = z1, r1, new; lam = max(lam/10, 1e-7)
        if done:
            break
    return z, r


def tidy(W, few=30, far=5., cap=CAP):
    """At most cap matches per pair; pairs with under few matches, or lying as a whole over far pixels off after the plain fit, go out. Returns the walk, the plain answer and the share of pairs kept."""
    key = W.I*100000+W.J; u, inv, c = np.unique(key, return_inverse=True, return_counts=True); W = W.only(c[inv] >= few).capped(cap); z, r = plain(W); key = W.I*100000+W.J; v, inv = np.unique(key, return_inverse=True); med = np.array([np.median(abs(r[inv == a])) for a in range(len(v))]); return W.only(med[inv] < far), z, (med < far).sum()/len(u)


# ---- the one open walk ----
def open_walk(d):
    b = open(d+'/images.bin', 'rb').read(); n, = struct.unpack('<Q', b[:8]); o = 8; P = {}
    for _ in range(n):
        q = struct.unpack('<7d', b[o+4:o+60]); e = b.index(b'\0', o+64); m = b[o+64:e].decode().rsplit('.', 1)[0]; k, = struct.unpack('<Q', b[e+1:e+9]); o = e+9+24*k; P[m] = (Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(), np.array(q[4:]))
    lens = [f for f in json.load(open(d+'/transforms.json'))['frames'] if f['file_path'].startswith('left')][0]; L, Q = (sorted(m for m in P if m[0] == c) for c in 'lr'); st = lambda m: int(m.split('_')[1]); T4 = lambda m: np.block([[P[m][0], P[m][1][:, None]], [np.zeros((1, 3)), 1]]); rig = T4(L[0])@np.linalg.inv(T4(Q[0])); V = []
    for m, r in zip(L, Q):
        dt = (st(m)-st(r))/1e9; A = T4(m)@np.linalg.inv(rig@T4(r)); V.append((-A[:3, :3].T@A[:3, 3]/dt, -Rot.from_matrix(A[:3, :3]).as_rotvec()/dt))
    T = np.array([st(m) for m in L])/1e9; return Walk(T-T[0], np.array([P[m][0] for m in L]), np.array([P[m][1] for m in L]), np.array([a for a, _ in V]), np.array([a for _, a in V]), lens), L


def with_matches(W, L, f):
    M = np.load(f); N = [str(s) for s in M['names']]; at = np.array([L.index(s) for s in N]); W.I, W.J, W.P, W.Q = at[M['i']], at[M['j']], M['p'], M['q']; return W


# ---- made-up walks ----
LENS = dict(fl_x=1191.7, fl_y=1191.5, cx=1525.2, cy=2003.2, w=3040, h=4032, k1=-.0097, k2=-.0023, k3=-.00095, k4=-.000075)
# from the open walk: share of photo pairs with matches, middle number of matches, by the turn between the photos (degrees)
TURN, SHARE, MANY = np.array([0, 5, 10, 20, 30, 45, 90]), np.array([.71, .61, .57, .65, .58, .24]), np.array([79, 78, 186, 94, 54, 27])
WORLD = dict(rj=.06, tj=3., rs=.12, ts=6., slow=20., pix=.6, wild=.15, false=.06, jitter=.002)      # degrees, mm, s, pixels; wild: share of matches with 4 times the pixel error; false: share of pairs that belong to no true pair of poses


def smooth(g, T, length, k=1):
    """k smooth random curves over times T, size 1, that forget themselves after about `length` seconds."""
    C = np.exp(-.5*((T[:, None]-T[None])/length)**2)+1e-6*np.eye(len(T)); return np.linalg.cholesky(C)@g.standard_normal((len(T), k))


def path(g, secs=380., tilt=1., lean=(14., 8.), turn=30., speed=.2):
    """A person walking with the scanner: turning and speeds as in the open walk (tilt scales the ups and downs of the scanner, 0 = held stiffly). A photo after 15 degrees or 2 m, as the makers' files say, at most one per half second. Returns times, poses, own motion."""
    S = np.arange(0, secs, .5); a = smooth(g, S, 5., 2)*np.array([11.8, 8.6])*tilt+np.array(lean); rate = smooth(g, S, 1.5)[:, 0]*turn; yaw = np.cumsum(rate)*.5; vel = smooth(g, S, 3., 2)*speed; C = np.c_[np.cumsum(vel[:, 0])*.5, .2*tilt*smooth(g, S, 8.)[:, 0], np.cumsum(vel[:, 1])*.5]
    R = Rot.from_euler('zxy', np.c_[-a[:, 0], a[:, 1], -yaw], degrees=True).as_matrix(); k = [0]          # rows: right, down, ahead in room axes, y down
    for i in range(1, len(S)):
        c = np.clip((np.trace(R[i]@R[k[-1]].T)-1)/2, -1, 1)
        if np.degrees(np.arccos(c)) > 15 or np.linalg.norm(C[i]-C[k[-1]]) > 2:
            k.append(i)
    k = np.array(k); n = np.minimum(k+1, len(S)-1); p = np.maximum(k-1, 0); h = (n-p)*.5; w = -Rot.from_matrix(R[n]@R[p].transpose(0, 2, 1)).as_rotvec()/h[:, None]; v = np.einsum('nij,nj->ni', R[k], (C[n]-C[p])/h[:, None]); return S[k], R[k], np.einsum('nij,nj->ni', -R[k], C[k]), v, w


def make(seed, d, t=.011, ru=.028, noise=1., pix=1., world=WORLD, fewer=1., poses=None, depth=2.2, off=(0., 0., 0.), **how):
    """A made-up walk whose true shift is d (metres). noise scales the pose errors, pix the pixel errors, fewer the matches. poses: take these filed poses as the walk instead; off: the camera is also turned on the device by this (degrees), which the solver does not know."""
    g = np.random.default_rng(seed); q = world; T, R, X, v, w = path(g, **how) if poses is None else poses; n = len(T); D = abs(T[:, None]-T[None]); lens = LENS
    I, J = np.array([(i, j) for i in range(n) for j in range(i+1, min(n, i+LAG+1))]).T; a = np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n', R[I], R[J])-1)/2, -1, 1))); b = np.clip(np.searchsorted(TURN, a, 'right')-1, 0, 5); s = (g.random(len(I)) < SHARE[b]) & (a < 100); I, J, b = I[s], J[s], b[s]; m = np.clip(MANY[b]*np.exp(1.1*g.standard_normal(len(b)))*fewer, 0, CAP*1.5).astype(int)
    own = np.exp(.35*g.standard_normal(n)); bad = g.random(len(I)) < q['false']; late = t+q['jitter']*g.standard_normal(n); true = Walk(T, R, X, v, w, lens); k = np.repeat(np.arange(len(I)), 4*m); P = g.uniform(5, 795, (len(k), 2)); z = depth*own[I[k]]*np.exp(.4*g.standard_normal(len(k)))

    def cam(i, p):
        tau = late[i]+ru*raw(p, lens); Q = small(-w[i]*tau[:, None]); return Q@R[i], np.einsum('nij,nj->ni', Q, X[i]-v[i]*tau[:, None])
    Ri, ti = cam(I[k], P); Y = np.einsum('nji,nj->ni', Ri, hom(P)*z[:, None]-ti); Q = np.full((len(k), 2), 400.)
    for _ in range(4):
        Rj, tj = cam(J[k], np.clip(Q, 0, 800)); Z = np.einsum('nij,nj->ni', Rj, Y)+tj; ok = Z[:, 2] > .15; Q = F*Z[:, :2]/np.maximum(Z[:, 2:], .15)+F
    ok &= (Q > 5).all(1) & (Q < 795).all(1); f = bad[k]; Q[f] = (Q[f]-400)*1.03+400+(g.normal(0, 60, (len(I), 2)))[k[f]]; e = q['pix']*pix*np.where(g.random((len(k), 1)) < q['wild'], 4, 1); P = P+e*g.standard_normal(P.shape); Q = Q+e*g.standard_normal(Q.shape)
    r = np.cumsum(ok)-1; first = np.r_[0, np.cumsum(np.bincount(k[ok], minlength=len(I)))][k]; s = ok & (r-first < m[k])
    L = np.linalg.cholesky(np.exp(-D/q['slow'])+1e-9*np.eye(n)); G = lambda j, l: noise*(j*g.standard_normal((n, 3))+l*(L@g.standard_normal((n, 3)))); ra, rt = G(np.radians(q['rj']), np.radians(q['rs'])), G(q['tj']/1000, q['ts']/1000); E = small(np.einsum('nij,nj->ni', R, ra))
    A = small(np.radians(off)[None])[0].T; Rf = E@A@R; tf = np.einsum('nij,nj->ni', E, X@A.T)+np.einsum('nij,nj->ni', R, rt)+np.asarray(d)      # filed: true stamp pose with the errors, lens place short of d
    return Walk(T, Rf, tf, v+.02*g.standard_normal(v.shape), w+.02*g.standard_normal(w.shape), lens, I[k[s]], J[k[s]], P[s], Q[s])


# ---- the three questions around the measurement ----
def turning(R):
    """How strongly the scanner's turning shows a shift of the lens along right, down, ahead; from the poses alone. 0 = never turned about the needed axes."""
    H, n = np.zeros((3, 3)), 0
    for l in range(1, min(LAG, len(R)-1)+1):
        x = R[:-l].transpose(0, 2, 1)-R[l:].transpose(0, 2, 1); H += np.einsum('nij,nik->jk', x, x); n += len(x)
    return np.sqrt(1/np.diag(np.linalg.inv(H/n+1e-9*np.eye(3))))


FLOOR, SWELL = np.array([.0034, .0036, .0034]), 2.      # the fit's own errors are too small: doubled, and never under these (metres; 3 mm of them for a shift that differs a little from scene to scene)
TURNS = .20                                    # least turning (weakest direction) that lets a scene answer
APART = np.array([.015, .040, .015])           # largest difference of a capture group from the scanner's other groups: right, down, ahead
BETTER = 2/3                                   # share of a scene's photos in which the laser must prefer the repaired place to the filed one
BESIDE = .94                                   # mean score at the repaired place over the best of the six places 30 mm beside it: at least this


def measure(W, first=120, pose=POSE, pix=PIX):
    """The frozen measurement: the first photos of a walk -> shift, its error, how strongly the poses show it."""
    W = W.part(np.arange(min(first, len(W.T)))); C, z0, kept = tidy(W); z, V, r, x, ev = solve(C, pose=pose, pix=pix, d0=z0[:3]); return dict(shift=z[:3], error=np.sqrt(SWELL**2*np.diag(V)[:3]+FLOOR**2), late=z[3], readout=z[4], turning=turning(W.R), pairs_kept=kept, middle_gap=float(np.median(abs(r))))


def mean_of(x, e):
    w = 1/np.asarray(e)**2; return (np.asarray(x)*w).sum(0)/w.sum(0), np.sqrt(1/w.sum(0))


def apart(groups):
    """One scanner: groups = list of (shifts, errors), one entry per capture group. Largest difference of a group from the mean of the scanner's other groups, for right, down, ahead; held against APART."""
    M = [mean_of(*g) for g in groups]; q = []
    for i, (m, e) in enumerate(M):
        o, f = mean_of([a for j, (a, _) in enumerate(M) if j != i], [b for j, (_, b) in enumerate(M) if j != i]); q.append(abs(m-o))
    return np.max(q, 0)


def rivals(d):
    """Lens places held against each other by the laser: filed, repaired, repaired the wrong way round, and six places 30 mm beside the repaired one."""
    return np.array([np.zeros(3), d, -d]+[d+s*e for e in np.eye(3) for s in (-.03, .03)])


def outline_scores(E, N, img, d, v, w, late, K):
    """E, N: the laser's outlines of one photo in the filed camera (x6_truth.edge_points); how well they lie on the photo's edges of the same direction, at each rival place. No fit."""
    import cv2
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 4*img.shape[1]/800); G = [cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)]; m = np.hypot(*G); m = m+np.quantile(m, .9)+1e-9; Q = Rot.from_rotvec(-w*late).apply(E-v*late); o = []
    for p in rivals(d):
        q = Q-p; a, b = ((K[i, i]*q[:, i]/q[:, 2]+K[i, 2]).astype(np.float32) for i in (0, 1)); o.append(float(abs(cv2.remap(G[0]/m, a, b, cv2.INTER_LINEAR).ravel()*N[:, 0]+cv2.remap(G[1]/m, a, b, cv2.INTER_LINEAR).ravel()*N[:, 1]).mean()))
    return np.array(o)


def laser_says(S):
    """S: scores of one scene, photos x 9 places (rivals), with the shift taken from the scanner's OTHER capture groups. True if the laser prefers the repaired place to the filed one and no place 30 mm beside it is clearly better."""
    m = np.asarray(S).mean(0); return bool(np.mean(S[:, 1] > S[:, 0]) >= BETTER and m[1] >= BESIDE*m[3:].max())


def main(argc, *argv):
    np.set_printoptions(suppress=True, precision=1, linewidth=150); mm = lambda x: 1000*np.asarray(x)
    if argc > 2 and argv[1] == 'walk':
        W, L = open_walk(argv[2]); W = with_matches(W, L, argv[2]+'/m1.npz'); W = W.part(np.arange(185))
        for a, b in ((0, 120), (65, 185), (0, 60), (60, 120), (125, 185)):
            q = measure(W.part(np.arange(a, b)), b-a); print(f'photos {a}-{b}: shift', mm(q['shift']), '+-', mm(q['error']), 'late', mm(q['late']).round(1), 'ms, turning', q['turning'].round(2))
        return 0
    bad = 0
    for s, d in enumerate(((0, 0, 0), (25, -54, -16), (-30, 20, 25), (40, 0, -40))):
        d = np.array(d)/1000; W = make(s, d, world=dict(WORLD, rj=.12, tj=6, rs=.25, ts=12)); q = measure(W); e = np.linalg.norm(q['shift']-d); bad += e > .03; print('made-up walk', s, 'put in', mm(d), 'found', mm(q['shift']), '+-', mm(q['error']), 'turning', q['turning'].round(2)); h = np.array([.017, -.031, .022]); W.t = W.t+h; bad += np.linalg.norm(measure(W)['shift']-q['shift']-h) > .003
    print('self test', 'FAILED' if bad else 'passed'); return int(bad > 0)


if __name__ == '__main__':
    sys.exit(main(len(sys.argv), *sys.argv))
