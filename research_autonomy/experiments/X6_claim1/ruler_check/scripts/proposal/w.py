# Made-up worlds with clutter for the gate; own caster; edge_points comes from the project's x6_truth.py (only read)
import sys, time, os
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code')
import numpy as np, cv2
cv2.setNumThreads(1)
from scipy.spatial.transform import Rotation as Q
import x6_truth as t

SH = (.05, .10, .15, .20, .25, .30, .40); TU = (.25, .5, 1., 2., 4.)
MOVES = [(None, 0.)]+[(k, s*c) for k in range(3) for c in SH for s in (-1, 1)]+[(3+k, s*c) for k in range(3) for c in TU for s in (-1, 1)]
BL = (1, 2, 4)

def row(W, kind='wanderland'):
    H = W*3//4; f = W/2/t.HALF; return dict(id='g', set=kind, scene='g', K=[[f, 0, (W-1)/2], [0, f, (H-1)/2], [0, 0, 1.]], wh=[W, H])

def hitall(o, d, B, S):
    """first thing on rays o+d*T: boxes B (n,6), spheres S (n,4). d (m,3). Returns T, id (boxes first)"""
    T = np.full(len(d), np.inf, np.float32); I = np.full(len(d), -1, np.int32)
    with np.errstate(all='ignore'):
        inv = 1/d
        for i, b in enumerate(B):
            a = (b[:3]-o)*inv; c = (b[3:]-o)*inv; lo = np.minimum(a, c).max(1); hi = np.maximum(a, c).min(1); m = (lo > 1e-3) & (lo <= hi) & (lo < T); T[m] = lo[m]; I[m] = i
            if i == 0:          # the room, seen from inside
                T = hi.astype(np.float32); I[:] = 0
        dd = (d*d).sum(1)
        for i, s in enumerate(S):
            v = s[:3]-o; b = d@v; q = b*b-dd*(v@v-s[3]**2); m = q > 0; u = np.where(m, (b-np.sqrt(np.maximum(q, 0)))/dd, np.inf); m &= (u > 1e-3) & (u < T); T[m] = u[m]; I[m] = len(B)+i
    return T, I

def photo(r, R, c, B, S, look, soft=.7):
    """R camera->world, c place; draws thing by thing inside its picture box"""
    K = np.array(r['K']); W, H = r['wh']; v, u = np.mgrid[:H, :W].astype(np.float32); d = np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones_like(u)], -1)@R.T.astype(np.float32); c = np.asarray(c, float)
    T = np.full((H, W), np.inf, np.float32); I = np.full((H, W), -1, np.int32)
    A = [(b[:3], b[3:]) for b in B]+[(s[:3]-s[3], s[:3]+s[3]) for s in S]
    for i, (a, b) in enumerate(A):
        X = np.array([[x, y, z] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])]); X = (X-c)@R
        if i == 0 or X[:, 2].min() < .05:
            if X[:, 2].max() < .05: continue
            y0, y1, x0, x1 = 0, H, 0, W
        else:
            x = K[0, 0]*X[:, 0]/X[:, 2]+K[0, 2]; y = K[1, 1]*X[:, 1]/X[:, 2]+K[1, 2]; x0, x1, y0, y1 = max(int(x.min())-1, 0), min(int(x.max())+3, W), max(int(y.min())-1, 0), min(int(y.max())+3, H)
            if x1 <= x0 or y1 <= y0: continue
        e = d[y0:y1, x0:x1].reshape(-1, 3); s, _ = hitall(c, e, [np.r_[a, b]] if i == 0 else [], []) if i == 0 else (None, None)
        if i:
            with np.errstate(all='ignore'):
                if i < len(B):
                    p = (a-c)/e; q = (b-c)/e; lo = np.minimum(p, q).max(1); hi = np.maximum(p, q).min(1); s = np.where((lo > 1e-3) & (lo <= hi), lo, np.inf)
                else:
                    w = S[i-len(B)]; z = w[:3]-c; f = e@z; g = (e*e).sum(1); q = f*f-g*(z@z-w[3]**2); s = np.where(q > 0, (f-np.sqrt(np.maximum(q, 0)))/g, np.inf); s = np.where(s > 1e-3, s, np.inf)
        s = s.reshape(y1-y0, x1-x0); m = s < T[y0:y1, x0:x1]; T[y0:y1, x0:x1][m] = s[m]; I[y0:y1, x0:x1][m] = i
    X = c+d*T[..., None]; X[~np.isfinite(X)] = 0; base, cell, ph, amp = look; i = I.clip(0)
    # face shading by the axis of the face for boxes, tiles (windows, posters, bricks, paving) with part of them of another grey
    j = np.floor((X+ph[i][..., None])/cell[i][..., None]); h = np.sin(j@np.array([12.9898, 78.233, 37.719])+4.1*i)*43758.5453; h -= np.floor(h); h2 = (h*97)%1
    g = base[i]+amp*np.where(h < .4, h2*2-1, 0); lo = np.array([a for a, _ in A], np.float32); hi = np.array([b for _, b in A], np.float32); ax = np.minimum(abs(X-lo[i]), abs(X-hi[i])).argmin(-1); g = g+12.*ax+5*np.sin(9*X[..., 0]+4*X[..., 2])*np.sin(8*X[..., 1]+5*X[..., 2])
    n = np.random.default_rng(int(1e6*abs(c[0]))+5).normal(0, 2.5, g.shape); im = cv2.GaussianBlur(g.astype(np.float32), (0, 0), soft*W/760)+n; return T, im.clip(0, 255).astype(np.float32)

def looks(g, n, amp):
    return g.uniform(35, 215, n).astype(np.float32), g.uniform(.12, .7, n).astype(np.float32), g.uniform(.3, .9, n).astype(np.float32), amp

def foot(seed, amp=45., mm=30, noise=.01):
    """a walled yard or hall: boxes, posts, tables on legs, bushes; three cameras at eye height, 1 to 6 m apart"""
    g = np.random.default_rng(seed); X, Z, top = g.uniform(5, 9), g.uniform(7, 12), g.uniform(-3.5, -1.2); fl = 1.5; B = [np.array([-X, top, -Z, X, fl, Z])]; S = []; area = 4*X*Z
    put = lambda: (g.uniform(-X+.3, X-.3), g.uniform(-Z+.3, Z-.3))
    for _ in range(int(area*.12)):
        x, z = put(); w, h, l = g.uniform(.2, 1.4), g.uniform(.3, 2.4), g.uniform(.2, 1.2); B.append(np.array([x-w/2, fl-h, z-l/2, x+w/2, fl, z+l/2]))
    for _ in range(int(area*.06)):
        x, z = put(); w = g.uniform(.04, .15); B.append(np.array([x-w/2, fl-g.uniform(.9, 3.), z-w/2, x+w/2, fl, z+w/2]))
    for _ in range(int(area*.02)):
        x, z = put(); w, l, h = g.uniform(.4, .9), g.uniform(.4, .7), g.uniform(.6, 1.1); B.append(np.array([x-w, fl-h-.06, z-l, x+w, fl-h, z+l])); B += [np.array([x+a*w*.9-.03, fl-h, z+b*l*.9-.03, x+a*w*.9+.03, fl, z+b*l*.9+.03]) for a in (-1, 1) for b in (-1, 1)]
    for _ in range(int(area*.012)):
        x, z = put(); y = fl-g.uniform(.4, 1.6); S += [np.r_[x+g.normal(0, .3), y+g.normal(0, .3), z+g.normal(0, .3), g.uniform(.06, .2)] for _ in range(18)]
    lo = np.array([b[:3] for b in B[1:]]+[s[:3]-s[3] for s in S]); hi = np.array([b[3:] for b in B[1:]]+[s[:3]+s[3] for s in S]); C = []
    while len(C) < 3:
        c = np.array([g.uniform(-X+1, X-1), g.uniform(-.15, .15), g.uniform(-Z+1, Z-1)]); psi = g.uniform(-np.pi, np.pi)
        if np.linalg.norm(np.maximum(np.maximum(lo-c, c-hi), 0), axis=1).min() < .7: continue
        R = Q.from_euler('yx', [psi, g.uniform(-.12, .12)]).as_matrix(); f = R[:, 2]
        wall = hitall(c, f[None], B, S)[0][0]
        if wall > 2.5: C.append((R, c))
    s = (1000/mm)**2; O = []
    for b in B:
        for k in range(3):
            i, j = [x for x in range(3) if x != k]; e = b[3:]-b[:3]
            for v in (b[k], b[k+3]):
                n = g.poisson(e[i]*e[j]*s); p = b[:3]+e*g.random((n, 3)); p[:, k] = v; O.append(p.astype(np.float32))
    for q in S:
        n = g.poisson(4*np.pi*q[3]**2*s); p = g.normal(size=(n, 3)); O.append((q[:3]+q[3]*p/np.linalg.norm(p, axis=1)[:, None]).astype(np.float32))
    P = np.concatenate(O); P += g.normal(0, noise, P.shape).astype(np.float32); return B, S, C, P, looks(g, len(B)+len(S), amp), g

def road(seed, amp=45., noise=.02, speed=None):
    """street, yard or terminal from a truck; world x right, y down, z ahead; ground y = 0; two front cameras 2.1 m up, 2.4 m apart, each with a side laser beside it"""
    g = np.random.default_rng(seed); w0 = g.uniform(9, 22); B = [np.array([-w0, -14., -40, w0, 0, 130])]; S = []; v = g.uniform(0, 22) if speed is None else speed
    for _ in range(26):
        z = g.uniform(5, 70); x = g.choice([-1, 1])*g.uniform(3.2, w0-.5); w, h, l = g.uniform(.4, 2.6), g.uniform(.8, 4.5), g.uniform(.4, 7); B.append(np.array([x-w/2, -h, z, x+w/2, 0, z+l]))
    for _ in range(26):
        z = g.uniform(5, 70); x = g.choice([-1, 1])*g.uniform(2.8, w0-.5); w = g.uniform(.06, .3); h = g.uniform(1, 8); B.append(np.array([x-w/2, -h, z-w/2, x+w/2, 0, z+w/2]))
        if g.random() < .5: a = g.uniform(.3, .9); B.append(np.array([x-a/2, -h, z-.03-w/2, x+a/2, -h+g.uniform(.3, .9), z-w/2]))
    for _ in range(5):
        z = g.uniform(8, 50); x = g.choice([-1, 1])*g.uniform(3.5, w0-.5); S += [np.r_[x+g.normal(0, .8), -g.uniform(1.5, 4.5), z+g.normal(0, .8), g.uniform(.15, .5)] for _ in range(20)]
    C, P = [], []; el = np.radians(np.r_[-25, -19, np.arange(-14, -6), np.linspace(-6, 3, 50), 5, 8, 11, 15]); az = np.radians(np.arange(-48, 48, .2)); E, A = np.meshgrid(el, az, indexing='ij'); d = np.stack([np.cos(E)*np.sin(A), -np.sin(E), np.cos(E)*np.cos(A)], -1).reshape(-1, 3)
    for sg in (-1, 1):
        R = Q.from_euler('yx', [sg*np.radians(4), g.normal(0, .02)]).as_matrix(); c = np.array([sg*1.2, -2.1, 0]); C.append((R, c)); lag = -.012+(A.ravel())/(2*np.pi)*.1; o = np.array([sg*1.2, -2.2, .1])+np.stack([0*lag, 0*lag, v*lag], -1); T = np.full(len(d), np.inf); 
        with np.errstate(all='ignore'):
            for i, b in enumerate(B):
                p = (b[:3]-o)/d; q = (b[3:]-o)/d; lo = np.minimum(p, q).max(1); hi = np.maximum(p, q).min(1)
                if i == 0: T = hi
                else: m = (lo > .3) & (lo <= hi) & (lo < T); T[m] = lo[m]
            for s in S:
                z = s[:3]-o; f = (d*z).sum(1); q = f*f-((z*z).sum(1)-s[3]**2); u = np.where(q > 0, f-np.sqrt(np.maximum(q, 0)), np.inf); m = (u > .3) & (u < T); T[m] = u[m]
        k = T < 200; P.append((o+d*(T+g.normal(0, noise, len(T)))[:, None])[k].astype(np.float32))
    return B, S, C, P, looks(g, len(B)+len(S), amp), g

def stats(P, r, im):
    """for each blur and move: S = mean over outlines; A0, A1 = the same at the given and at the moved place over outlines that the move shifts across themselves by 3 blur widths or more; t of the paired difference, blocks of the picture as units; n moving"""
    E, N = t.edge_points(P, r); K = np.array(r['K']); W, H = r['wh']; M = len(MOVES); o = np.full((len(BL), M, 5), np.nan, np.float32)
    if len(E) < 50: return o, len(E)
    uv = lambda X: np.stack([K[0, 0]*X[:, 0]/X[:, 2]+K[0, 2], K[1, 1]*X[:, 1]/X[:, 2]+K[1, 2]], 1); U = [uv((Q.from_rotvec(np.eye(3)[k-3]*np.radians(c)).apply(E) if k is not None and k > 2 else E+(0 if k is None else np.eye(3)[k]*c))) for k, c in MOVES]
    blk = (U[0][:, 0]*12/W).astype(int).clip(0, 11)+12*(U[0][:, 1]*9/H).astype(int).clip(0, 8)
    for b, s in enumerate(BL):
        g = cv2.GaussianBlur(im, (0, 0), s*W/800); G = [cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)]; m = np.hypot(*G); m = m+np.quantile(m, .9)+1e-9; G = [x/m for x in G]
        v = [abs(sum(cv2.remap(x, u[:, 0].astype(np.float32), u[:, 1].astype(np.float32), cv2.INTER_LINEAR).ravel()*N[:, k] for k, x in enumerate(G))) for u in U]
        for i in range(M):
            go = abs(((U[i]-U[0])*N).sum(1)) >= 3*s*W/800; d = np.bincount(blk[go], (v[0]-v[i])[go], 108); o[b, i] = v[i].mean(), v[0][go].mean() if go.any() else np.nan, v[i][go].mean() if go.any() else np.nan, d.sum()/np.sqrt((d*d).sum()+1e-9), go.sum()
    return o, len(E)

def faults(g):
    """name -> (shift, turn in degrees) of the cloud in the camera's frame; one set of signs per scene, so all photos of a scene share the fault"""
    F = {'right': (np.zeros(3), np.zeros(3)), 'small': (g.normal(0, .025, 3), g.normal(0, .12, 3)), 'mid': (g.normal(0, .04, 3), g.normal(0, .25, 3))}
    for k, n in enumerate(('side', 'down', 'ahead')):
        s = g.choice([-1, 1]); F.update({f'{n}{int(100*c)}': (np.eye(3)[k]*s*c, np.zeros(3)) for c in (.10, .15, .25, .40)})
    for c in (1., 2.): v = g.normal(size=3); F[f'turn{c:g}'] = (np.zeros(3), c*v/np.linalg.norm(v))
    v = g.normal(size=3); w = g.normal(size=3); F['mixed'] = (.25*v/np.linalg.norm(v), w/np.linalg.norm(w)); return F

def cam(P, R, c, r, m=60):
    X = (P-c.astype(np.float32))@R.astype(np.float32); K = np.array(r['K']); z = np.maximum(X[:, 2], .05); return X[(X[:, 2] > .1) & (abs(K[0, 0]*X[:, 0]/z) < r['wh'][0]/2+K[0, 0]*.45/z+m) & (abs(K[1, 1]*X[:, 1]/z) < r['wh'][1]/2+K[1, 1]*.45/z+m)]

CEN = [(None, 0.)]+[(k, s*c) for k in range(3) for c in (.25, .40) for s in (-1, 1)]+[(3+k, s*c) for k in range(3) for c in (1.5, 3.) for s in (-1, 1)]
from scipy.stats import qmc
QS = [2*qmc.Sobol(6, seed=i).random(n)-1 for i, n in enumerate((128, 64, 32))]; HS = np.r_[[.10]*3, [np.radians(.5)]*3]

def boxes(P, r, im, most=700):
    """best mean score at blur 2 inside each of 25 equal boxes of +-10 cm and +-.5 degrees: around the given place and around places moved by 25 and 40 cm or turned by 1.5 and 3 degrees; and where in the box it lies"""
    E, N = t.edge_points(P, r)
    if len(E) < 50: return np.full((len(CEN), 7), np.nan, np.float32)
    k = np.random.default_rng(0).permutation(len(E))[:most]; E, N = E[k], N[k].astype(np.float32); K = np.array(r['K']); W = r['wh'][0]; G = {}
    for s in (4, 2):
        g = cv2.GaussianBlur(im, (0, 0), s*W/800); X = [cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)]; m = np.hypot(*X); m = m+np.quantile(m, .9)+1e-9; G[s] = [x/m for x in X]
    def score(E, x, s):
        A = E.T[None]+x[:, :3, None]+np.cross(x[:, None, 3:], E[None]).transpose(0, 2, 1); u = (K[0, 0]*A[:, 0]/A[:, 2]+K[0, 2]).astype(np.float32); v = (K[1, 1]*A[:, 1]/A[:, 2]+K[1, 2]).astype(np.float32)
        return abs(cv2.remap(G[s][0], u, v, cv2.INTER_LINEAR)*N[:, 0]+cv2.remap(G[s][1], u, v, cv2.INTER_LINEAR)*N[:, 1]).mean(1)
    o = []
    for a, c in CEN:
        F = Q.from_rotvec(np.eye(3)[a-3]*np.radians(c)).apply(E) if a is not None and a > 2 else E+(0 if a is None else np.eye(3)[a]*c)
        x = np.r_[np.zeros((1, 6)), QS[0]]*HS; x = x[np.argsort(-score(F, x, 4))[:3]]; x = np.concatenate([x]+[(y+QS[1]*HS/3).clip(-HS, HS) for y in x]); x = x[np.argsort(-score(F, x, 2))[:1]]; x = np.concatenate([x, (x+QS[2]*HS/9).clip(-HS, HS)]); q = score(F, x, 2); o.append(np.r_[q.max(), x[q.argmax()]])
    return np.array(o, np.float32)

NOFIT = 'NOFIT' in os.environ
def after(P, r, im):
    """scores S[place, blur, move] at the given place and at the place that the project's own fit() of part (b) finds; the fit's settings; number of outlines; share of outlines that a move carries 3 blur widths across themselves"""
    EN = _ep(P, r); E, N = EN; K = np.array(r['K']); W, H = r['wh']; o = np.full((2, len(BL), len(MOVES)), np.nan, np.float32); go = np.full(len(MOVES), np.nan, np.float32)
    if len(E) < 50: return o, np.full(7, np.nan), len(E), go
    t.edge_points = lambda *_: EN; x, V, _ = (np.zeros(6), np.zeros(6), 0) if NOFIT else t.fit(P, r, cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_GRAY2BGR)); t.edge_points = _ep; uv = lambda X: np.stack([K[0, 0]*X[:, 0]/X[:, 2]+K[0, 2], K[1, 1]*X[:, 1]/X[:, 2]+K[1, 2]], 1).astype(np.float32); G = {}
    for s in BL:
        g = cv2.GaussianBlur(im, (0, 0), s*W/800); X = [cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)]; m = np.hypot(*X); m = m+np.quantile(m, .9)+1e-9; G[s] = [q/m for q in X]
    for p, F in enumerate((E,) if NOFIT else (E, t.moved(E, x, V))):
        U = np.stack([uv((Q.from_rotvec(np.eye(3)[k-3]*np.radians(c)).apply(F) if k is not None and k > 2 else F+(0 if k is None else np.eye(3)[k]*c))) for k, c in MOVES])
        for b, s in enumerate(BL): o[p, b] = abs(sum(cv2.remap(q, U[..., 0], U[..., 1], cv2.INTER_LINEAR)*N[:, k].astype(np.float32) for k, q in enumerate(G[s]))).mean(1)
        if p == 0: go = (abs(((U-U[:1])*N).sum(-1)) >= 6*W/800).mean(1)
    return o, np.r_[x, np.zeros(7-len(x))], len(E), go
_ep = t.edge_points
