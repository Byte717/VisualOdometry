"""K18 (X2.11): do tile, ceiling panel and brick sizes give true scale? CPU. Rules: experiments/X2/K18/AMENDMENT_1.md, open choices: NOTES.md there. All logs natural.
usage: python x2_grid.py selftest marks                          the three marks on made-up votes: one world must pass, others must not
       python x2_grid.py selftest photos <out> [no|yes|list n]   500 made-up photos without repeats, 200 with, 200 with listed sizes
       python x2_grid.py roles <c1 target root> <source ark dir> <out>    ARKitScenes frames of role train (node that holds the target dirs)
       python x2_grid.py check <ark dir> <panel full dir> <out>  blind check of the photos to be scored: files, depth, planes. No repeat is searched
       python x2_grid.py pilot <index.jsonl> <ids.txt> <out>     photos that are NOT scored: rates, time, pictures
       python x2_grid.py find ark|dev <data dir> <out>           the search on the scored photos; prints no pitch
       python x2_grid.py sheets <out>                            pictures for the two readers, surface outlined, no number of any size
       python x2_grid.py score <out> <reader1.txt> <reader2.txt> <step0.json>       ONE look
A search = one plane and one direction in it. Score of a lag L = the lowest of A(L), A(2L), A(3L), A(4L), minus the mean of A from L/2 to 9L/2; A = masked autocorrelation along the direction."""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import collections
import hashlib
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import scipy.fft as sf
from scipy.interpolate import make_interp_spline
from scipy.spatial import cKDTree
from scipy.special import ndtr

cv2.setNumThreads(1)
SIZES = {'t': [(a+3)/1000 for a in (100, 108, 150, 200, 203, 250, 300, 305, 333, 400, 450, 457, 500, 600, 610, 900)], 'c': [.6, .61, .625, 1.2], 'b': [.0677, .075, .0833, .2032, .225, .25]}
KIND = dict(t='tile or paving', c='ceiling panel', b='brick or block', o='other repeat', n='nothing visible')
LO, HI, WIN, KER, PEAK = .06, 1.25, .02, .25, .015              # metres; ln units
NCOPY, NREP, PX, AREA = 49, 5, 8, .05
STEP, SPL, ROWS, NK, FLOOR, DEAD = 2**(1/3), 12, 2, 4, .5, 1.    # lag bands; samples per shortest lag of a band; rows averaged; multiples used; grey levels per pixel (two)
CLOSED = ('delivery_area', 'pipes', 'terrace')
PROC = 16
rd = lambda p: [json.loads(x) for x in open(p)]
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()


def wr(p, R):
    with open(p+'.part', 'w') as f:
        f.writelines(json.dumps(r)+'\n' for r in R)
    os.replace(p+'.part', p)


# ================ planes
def planes(d, K, g, C=8, most=8):
    """Planes from true depth, largest first: (n, c, pixel mask, share of the photo), n . X = c. Works on 8 px cells, so sparse laser depth counts too."""
    h, w = d.shape; H, W = -(-h//C), -(-w//C); v = d > 0; yy, xx = np.nonzero(v); z = d[v].astype(np.float64); P = np.stack([(xx-K[0, 2])/K[0, 0]*z, (yy-K[1, 2])/K[1, 1]*z, z], 1); tol = .01+.005*z; cell = (yy//C)*W+xx//C
    if len(z) < 200:
        return []
    tot = np.bincount(cell, minlength=H*W).astype(np.float32).reshape(H, W); taken = np.zeros((H, W), bool); s = g.permutation(len(z))[:30000]; left = np.ones(len(s), bool); Q, T, U = P[s], tol[s], np.stack([xx[s], yy[s]], 1).astype(float); out, bad = [], 0
    while len(out) < most and bad < 4 and left.sum() > max(200, .02*len(s)):
        i = np.flatnonzero(left); tr = cKDTree(U[i]); a = g.choice(i, 400); r = g.choice([.04, .1, .25], 400)*w; an = g.uniform(0, 2*np.pi, (2, 400)); b, c = (i[tr.query(U[a]+(r*g.uniform(.4, 1, 400))[:, None]*np.stack([np.cos(t), np.sin(t)], 1))[1]] for t in an)
        n = np.cross(Q[b]-Q[a], Q[c]-Q[a]); l = np.linalg.norm(n, axis=1); ok = l > 1e-9; n = n[ok]/l[ok, None]; e = (n*Q[a[ok]]).sum(1); t = i[g.permutation(len(i))[:3000]]; cnt = (abs(Q[t]@n.T-e) < T[t, None]).sum(0); best = (0, None, None)
        for j in np.argsort(-cnt)[:8]:
            m, q = n[j], e[j]
            for _ in range(4):
                k = i[abs(Q[i]@m-q) < T[i]]
                if len(k) < 50:
                    break
                wt = 1/T[k]**2; mu = (wt[:, None]*Q[k]).sum(0)/wt.sum(); D = (Q[k]-mu)*np.sqrt(wt)[:, None]; m = np.linalg.eigh(D.T@D)[1][:, 0]; q = m@mu
            c_ = int((abs(Q[i]@m-q) < T[i]).sum()); best = (c_, m, float(q)) if c_ > best[0] else best
        if best[1] is None:
            break
        m, q = best[1], best[2]; inl = abs(P@m-q) < tol; left &= ~(abs(Q@m-q) < T); ni = np.bincount(cell[inl], minlength=H*W).astype(np.float32).reshape(H, W); M = np.zeros((H, W), bool); known = np.zeros((H, W), bool)
        for k in (1, 3, 5) if v.mean() > .3 else (1, 3, 5, 9, 13):   # cells without depth take the vote of cells up to two away; between laser lines up to six
            A, B = (cv2.boxFilter(x, -1, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT) for x in (ni, tot)); u = ~known & (B > .5); M |= u & (A > .6*B); known |= u
        M = cv2.morphologyEx((M & ~taken).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); nl, lb, st, _ = cv2.connectedComponentsWithStats(M, connectivity=4); M = np.isin(lb, [x for x in range(1, nl) if st[x, 4] >= .01*H*W])
        if M.mean() < AREA:
            bad += 1; continue
        taken |= M; px = np.repeat(np.repeat(M, C, 0), C, 1)[:h, :w]; o = np.zeros((h, w), np.uint8); o[yy[~inl], xx[~inl]] = 1; px &= ~(cv2.dilate(o, np.ones((3, 3), np.uint8)) > 0)
        if q < 0:
            m, q = -m, -q
        out.append((m, q, px, float(px.mean())))
    return sorted((p for p in out if p[3] >= AREA), key=lambda p: -p[3])


# ================ one plane, flattened
def frame(K, n, c, px):
    """Plane axes and, for every pixel of the plane, its place (u, v) in metres and the photo pixels per metre along both axes."""
    y, x = np.nonzero(px); r = np.stack([(x-K[0, 2])/K[0, 0], (y-K[1, 2])/K[1, 1], np.ones(len(x))], 1); t = c/(r@n); ok = (t > 0) & (t < 1e3); y, x, X = y[ok], x[ok], (r*t[:, None])[ok]; p0 = X.mean(0); p0 = p0-(p0@n-c)*n
    a = np.eye(3)[np.argmin(abs(n))]; e1 = np.cross(n, a); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); return dict(K=K, p0=p0, e1=e1, e2=e2, y=y, x=x, u=(X-p0)@e1, v=(X-p0)@e2, J=[jac(K, X, e) for e in (e1, e2)])


def jac(K, X, e):
    return K[0, 0]*(e[0]*X[..., 2]-X[..., 0]*e[2])/X[..., 2]**2, K[1, 1]*(e[1]*X[..., 2]-X[..., 1]*e[2])/X[..., 2]**2


def edges(gray):
    b = cv2.GaussianBlur(gray, (0, 0), 1); return cv2.Sobel(b, cv2.CV_32F, 1, 0)/8, cv2.Sobel(b, cv2.CV_32F, 0, 1)/8


def directions(gx, gy, F):
    """Up to four directions in the plane: the two sharpest peaks of the edge directions and their perpendiculars. Repetition plays no part in the choice."""
    gx, gy = gx[F['y'], F['x']], gy[F['y'], F['x']]; (xu, yu), (xv, yv) = F['J']; th = np.degrees(np.arctan2(gx*xv+gy*yv, gx*xu+gy*yu)) % 180; q = np.hypot(gx, gy); m = np.minimum(q, 20)*(q > 1); H = np.bincount(np.floor(th).astype(int) % 180, m, 180); f = sf.rfft(H); k = np.arange(len(f)); s = lambda d: sf.irfft(f*np.exp(-2*(np.pi*k*d/180)**2), 180); D = s(1.5)-s(12); out = []; o = [i for i in np.argsort(-D) if D[i] >= D[i-1] and D[i] >= D[(i+1) % 180]]
    far = lambda t, d: all(abs((t-x+90) % 180-90) >= d for x in out)
    for i in o:
        l, c, r = D[i-1], D[i], D[(i+1) % 180]; t = i+.5+(.5*(l-r)/(l-2*c+r) if l-2*c+r < 0 else 0)
        if far(t, 15):
            out.append(t)
        if len(out) == 2:
            break
    for t in list(out):
        if far(t+90, 8):
            out.append((t+90) % 180)
    return [float(np.radians(t)) for t in out]


def steps(gx, gy, F, th):
    """Brightness steps met when walking along th, in grey levels per photo pixel: upward and downward steps apart, each with its pyramid. Lines that run along th leave no step.
    Taken at the photo's own sharpness, so a thin joint survives when a wide lag is looked at coarsely. Steps below DEAD do not count: noise and the 8 pixel grid of JPEG files."""
    c, s = np.cos(th), np.sin(th); (xu, yu), (xv, yv) = F['J']; dx, dy = c*xu+s*xv, c*yu+s*yv; y, x = F['y'], F['x']; g = np.zeros_like(gx); g[y, x] = (gx[y, x]*dx+gy[y, x]*dy)/np.hypot(dx, dy); P = []
    for q in (g, -g):
        q = [np.clip(q-DEAD, 0, 10)]
        while len(q) < 7:
            q.append(cv2.pyrDown(q[-1]))
        P.append(q)
    return P


def flatten(P, F, th, L0):
    """The part of the plane with at least PX photo pixels per L0 along th, flattened: columns run along th, SPL samples per L0; upward steps in the first half of the rows, downward in the second. Returns (steps, mask) or None."""
    c, s = np.cos(th), np.sin(th); (xu, yu), (xv, yv) = F['J']; keep = np.hypot(c*xu+s*xv, c*yu+s*yv)*L0 >= PX; h, w = P[0][0].shape
    if keep.sum() < .01*h*w:
        return None
    u, v = F['u'][keep], F['v'][keep]; A, B = u*c+v*s, v*c-u*s; ds = L0/SPL; a0, a1, b0, b1 = A.min(), A.max(), B.min(), B.max()
    if a1-a0 < NREP*L0:
        return None
    na, nb = int(np.ceil((a1-a0)/ds)), ROWS*max(1, int((b1-b0)/ds/ROWS)); ea, eb = c*F['e1']+s*F['e2'], c*F['e2']-s*F['e1']; X = (F['p0']+(b0+(np.arange(nb)+.5)*ds)[:, None, None]*eb+(a0+(np.arange(na)+.5)*ds)[None, :, None]*ea).astype(np.float32); K = F['K']; ok = X[..., 2] > .05; X[..., 2] = np.where(ok, X[..., 2], 1)
    x, y = (K[0, 0]*X[..., 0]/X[..., 2]+K[0, 2]).astype(np.float32), (K[1, 1]*X[..., 1]/X[..., 2]+K[1, 2]).astype(np.float32); R = np.zeros((h, w), np.uint8); R[F['y'][keep], F['x'][keep]] = 1; R = cv2.erode(R, np.ones((5, 5), np.uint8)); M = (cv2.remap(R, x, y, cv2.INTER_NEAREST, borderValue=0) > 0) & ok; m = M.reshape(nb//ROWS, ROWS, na).astype(np.float32); n = m.sum(1)
    lev = np.clip(np.floor(np.log2(np.maximum(np.hypot(*jac(K, X, ea))*ds, 1e-6))+.5), 0, len(P[0])-1).astype(int); L = [int(l) for l in np.unique(lev[M])]; out = []
    for p in P:
        G = np.zeros((nb, na), np.float32)
        for l in L:
            q = lev == l; G[q] = cv2.remap(p[l], x/2**l, y/2**l, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[q]
        out.append((G.reshape(m.shape)*m).sum(1)/np.maximum(n, 1))
    return np.concatenate(out), np.tile(n >= ROWS/2, (2, 1))


def whiten(G, M):
    """Takes out slow changes along the columns and evens the contrast. FLOOR keeps blank walls blank."""
    k = int(2.45*SPL*STEP)//2*2+1; box = lambda x: cv2.blur(cv2.blur(x, (k, 1), borderType=cv2.BORDER_CONSTANT), (k, 1), borderType=cv2.BORDER_CONSTANT); m = M.astype(np.float32); n = np.maximum(box(m), 1e-3); a = (G-box(G*m)/n)*m; return np.clip(a/np.sqrt(box(a*a)/n+FLOOR**2), -3, 3)


BATCH = 5e5
GRID = np.arange(SPL, SPL*STEP, .05)
LAG = int(np.ceil((NK+.5)*GRID[-1]))+2
_sp = make_interp_spline(np.arange(LAG+1), np.eye(LAG+1), 3)
AT = np.stack([_sp(k*GRID).T for k in range(1, NK+1)]).astype(np.float32)               # reads A at L, 2L, 3L, 4L
LEVEL = np.mean([_sp(k*GRID) for k in np.linspace(.5, NK+.5, 65)], 0).T.astype(np.float32)


def deskew(a, M):
    """Shifts the rows so that lines nearly across the direction (within 3 degrees) stand upright. A row's own autocorrelation does not change, but a straight cut then keeps such a line whole in the copies too."""
    n = a.shape[1]; R = len(a)//2; T = int(np.ceil(.052*R*ROWS)); nb = min(R, 32); b = (np.arange(R)-(R-1)/2)/max(R-1, 1); q = np.array_split(np.arange(R), nb); N = sf.next_fast_len(n+2*T, real=True); f = np.arange(N//4)/N; bb = np.array([b[k].mean() for k in q]); F = [sf.rfft(np.stack([x[k].sum(0) for k in q]), N)[:, :N//4] for x in (a[:R], a[R:])]
    if T < 1:
        return a, M
    t = np.arange(-T, T+1); E = [sum((abs((x*np.exp(-2j*np.pi*f*(k*bb)[:, None])).sum(0))**2).sum() for x in F) for k in t]; k = t[int(np.argmax(E))]; sh = np.round(k*b).astype(int); sh -= sh.min(); w = n+int(sh.max()); A, B = (np.zeros((2*R, w), np.float32) for _ in range(2))
    for i in range(R):
        for j in (i, i+R):
            A[j, sh[i]:sh[i]+n] = a[j]; B[j, sh[i]:sh[i]+n] = M[j]
    return A, B


def scores(a, M, L0, n0):
    """a, M: (copies, rows, columns); n0: length of the plane in samples. Returns for every lag of the band and every copy the score and the smoother mean over the four multiples, which only serves to place the peak.
    Score = lowest A at L, 2L, 3L, 4L, minus the mean of A from L/2 to 9L/2, so every multiple must show the repeat. Lags with too little overlap or fewer than NREP repeats get -9."""
    n = a.shape[-1]; N = sf.next_fast_len(n+LAG+1, real=True); fa, fm, fe = (sf.rfft(x, N, axis=-1) for x in (a, M, a*a)); ir = lambda x: sf.irfft(x.sum(1), N, axis=-1); num = ir(fa.real**2+fa.imag**2)[:, :LAG+1]; cn = ir(fm.real**2+fm.imag**2)[:, :LAG+1]; e = ir(fe*np.conj(fm)); e1, e2 = e[:, :LAG+1], np.concatenate([e[:, :1], e[:, :-LAG-1:-1]], 1); sh = np.maximum(cn/np.maximum(cn[:, :1], 1), 0)
    A = num/np.sqrt(np.maximum(e1, .01*cn+1e-3)*np.maximum(e2, .01*cn+1e-3))*np.sqrt(sh); q = A@AT; lv = A@LEVEL; bad = (sh[:, np.ceil(NK*GRID).astype(int)] < .1) | (NREP*GRID > n0) | (GRID*L0/SPL > HI); return np.where(bad, -9, q.min(0)-lv), np.where(bad, -9, q.mean(0)-lv)


def best(S, C, L):
    """Per row: highest local maximum of the score S; and the shortest lag whose local maximum is within 10% of it, moved to the nearby peak of C."""
    P = np.full_like(S, -9); P[:, 1:-1] = np.where((S[:, 1:-1] >= S[:, :-2]) & (S[:, 1:-1] >= S[:, 2:]) & (S[:, :-2] > -9) & (S[:, 2:] > -9), S[:, 1:-1], -9); top = P.max(1); i = np.argmax((P > -9) & (P >= .9*top[:, None]), 1); r = np.arange(len(S)); i = np.where(top > 0, i, P.argmax(1)); m = S.shape[1]-1
    for _ in range(5):                                            # at most 2% away
        c = np.stack([i, np.maximum(i-1, 0), np.minimum(i+1, m)]); i = c[C[r, c].argmax(0), r]
    l, c, q = C[r, np.maximum(i-1, 0)], C[r, i], C[r, np.minimum(i+1, m)]; den = l-2*c+q; d = np.where(den < -1e-9, .5*(l-q)/np.where(den < -1e-9, den, 1), 0); return top, np.exp(np.log(L[i])+np.clip(d, -.5, .5)*np.log(L[1]/L[0]))


def search(P, F, th, g):
    """One plane, one direction: (score, pitch, scores of the copies) or None."""
    B, L0 = [], LO
    while L0 < HI:
        q = flatten(P, F, th, L0)
        if q is not None and q[1].any():
            B.append((L0, q[0].shape[1])+deskew(whiten(*q), q[1].astype(np.float32)))
        L0 *= STEP
    if not B:
        return None
    L = np.concatenate([GRID*b[0]/SPL for b in B]); cat = lambda q, x: np.concatenate(q, x); s0, p = best(*(cat(x, 1) for x in zip(*(scores(a[None], m[None], l, n0) for l, n0, a, m in B))), L)
    if s0[0] <= -9:
        return None
    Sc = []
    for l, n0, a, m in B:
        n = a.shape[1]; w = p[0]/(l/SPL); O = []
        for _ in range(NCOPY):                                    # strips of .5 to 1.5 times the best lag, random order
            e = np.cumsum(g.uniform(.5, 1.5, int(2*n/w)+3)*w); cut = np.concatenate([[0], np.unique(e[e < n].round().astype(int)), [n]]); cut = np.unique(cut); O.append(np.concatenate([np.arange(cut[j], cut[j+1]) for j in g.permutation(len(cut)-1)]))
        k = max(1, min(NCOPY, int(BATCH/a.size))); Sc.append([cat(x, 0) for x in zip(*(scores(np.stack([a[:, o] for o in O[j:j+k]]), np.stack([m[:, o] for o in O[j:j+k]]), l, n0) for j in range(0, NCOPY, k)))])
    sc = best(*(cat(x, 1) for x in zip(*Sc)), L)[0]; ok = sc > -9
    if ok.sum() < .9*NCOPY:                                       # no fair comparison: the strips leave too little overlap
        return None
    return float(s0[0]), float(p[0]), np.where(ok, sc, sc[ok].min())


def detect(rgb, d, K, seed):
    """The whole photo. found = its best score, in units of its own copies, beats the best of every scrambled photo."""
    t0 = time.time(); g = np.random.default_rng(zlib.crc32(seed.encode())); K = np.asarray(K, float); gx, gy = edges(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)); PL = planes(d, K, g); R = []
    for i, (n, c, px, ar) in enumerate(PL):
        F = frame(K, n, c, px)
        for th in directions(gx, gy, F):
            q = search(steps(gx, gy, F, th), F, th, g)
            if q:
                R.append((i, th)+q)
    o = dict(planes=len(PL), area=[round(p[3], 3) for p in PL], searches=len(R), found=False)
    if R:
        sc = np.array([r[4] for r in R]); s0 = np.array([r[2] for r in R]); z0 = (s0-sc.mean(1))/np.maximum(sc.std(1, ddof=1), .002); m = NCOPY; su, sq = sc.sum(1, keepdims=True)-sc, (sc**2).sum(1, keepdims=True)-sc**2; mu = su/(m-1); sd = np.sqrt(np.maximum((sq-(m-1)*mu**2)/(m-2), 0)); zc = ((sc-mu)/np.maximum(sd, .002)).max(0); j = int(z0.argmax()); i, th, s, p = R[j][:4]; F = frame(K, *PL[i][:3]); (xu, yu), (xv, yv) = F['J']; A = F['u']*np.cos(th)+F['v']*np.sin(th); rho = np.hypot(np.cos(th)*xu+np.sin(th)*xv, np.cos(th)*yu+np.sin(th)*yv); k = rho*p >= PX
        o.update(found=bool(z0[j] > zc.max()), z=float(z0[j]), limit=float(zc.max()), score=s, pitch=p, plane=i, th=th, px=float(np.median(rho[k])*p) if k.any() else 0., repeats=float(np.ptp(A[k])/p) if k.any() else 0., dist=float(abs(PL[i][1])))
    o['sec'] = round(time.time()-t0, 2); return o, PL


# ================ made-up photos
def noise2(g, n, al, st):
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.rfftfreq(n), indexing='ij'); r = np.hypot(fy*st, fx/st); r[0, 0] = 1; x = sf.irfft2(sf.rfft2(g.normal(size=(n, n)).astype(np.float32))*r**-al, (n, n)); return ((x-x.mean())/x.std()).astype(np.float32)


def plain(g, span):
    """A surface without repeats over span metres: noise, irregular boards, lines, rectangles and dots at random places."""
    n = 1024 if span < 8 else 2048; T = np.zeros((n, n), np.float32); q = lambda m: m/span*n
    for k in g.choice(6, g.integers(1, 4), replace=False):
        if k == 0:
            T += g.uniform(3, 25)*noise2(g, n, g.uniform(.5, 2), np.exp(g.uniform(-1.5, 1.5)))
        elif k in (1, 2):                                         # lines at uniform random places, one or both ways
            for ax in g.choice(2, g.integers(1, 3), replace=False):
                for x in g.uniform(0, n, g.integers(3, 40)):
                    s = slice(int(x), int(x+max(1, q(g.uniform(.003, .02))))); T[(s, slice(None)) if ax else (slice(None), s)] += g.choice([-1, 1])*g.uniform(10, 60)
        elif k == 3:                                              # boards of very uneven width
            x, m, cv = 0, q(np.exp(g.uniform(np.log(.08), np.log(.8)))), g.uniform(.5, 1); ax = g.integers(2)
            while x < n:
                w = max(2, g.gamma(1/cv**2, m*cv**2)); s = slice(int(x), int(x+w)); T[(s, slice(None)) if ax else (slice(None), s)] += g.normal(0, 12); s = slice(int(x), int(x)+max(1, int(q(.004)))); T[(s, slice(None)) if ax else (slice(None), s)] -= 30; x += w
        elif k == 4:
            for _ in range(g.integers(3, 25)):
                x, y = g.uniform(-.1, 1, 2)*n; a, b = np.exp(g.uniform(np.log(.05), np.log(1.5), 2)); cv2.rectangle(T, (int(x), int(y)), (int(x+q(a)), int(y+q(b))), float(g.uniform(-60, 60)), -1)
        else:
            for x, y, r in zip(g.integers(0, n, 300), g.integers(0, n, 300), g.uniform(.005, .04, 300)):
                cv2.circle(T, (int(x), int(y)), max(1, int(q(r))), float(g.uniform(-50, 50)), -1)
    return cv2.GaussianBlur(T, (0, 0), g.uniform(.8, 1.5))


def room(g):
    """Camera in a room of six planes, or, one time in three, in a street: far walls, no ceiling. Returns size, K, oversampled rays' hit points, depth and plane index."""
    w, h = 1024, int(g.choice([512, 683, 768])); f = w*g.uniform(.55, 1.4); K = np.array([[f, 0, w/2], [0, f, h/2], [0, 0, 1.]]); rot = lambda a, i: cv2.Rodrigues(np.eye(3)[i]*np.radians(a))[0]; Rm = rot(g.uniform(0, 360), 1)@rot(g.uniform(-35, 25), 0)@rot(g.normal(0, 3), 2); hc = g.uniform(1, 1.8); far = g.random() < .33; W = lambda: g.uniform(3, 40) if far else g.uniform(1, 7); D = np.array([W(), hc, W(), W(), 1e4 if far else g.uniform(2.3, 3.2)-hc, W()])
    y, x = np.mgrid[:h*2, :w*2].astype(np.float32); r = np.stack([((x+.5)/2-.5-w/2)/f, ((y+.5)/2-.5-h/2)/f, np.ones_like(x)], -1)@Rm.T.astype(np.float32); t = np.concatenate([D[:3]/np.where(r > 1e-6, r, np.nan), D[3:]/np.where(r < -1e-6, -r, np.nan)], -1); t = np.where(np.isfinite(t), t, 1e9); Z = t.min(-1).astype(np.float32); return w, h, K, r*Z[..., None], Z, t.argmin(-1)


def tiling(g, X, q, listed):
    """A plane and a clear repeat on it: 11 photo pixels or more per repeat, 7 repeats or more, over 5.5% of the photo. None if this room has no place for one."""
    i = int(g.integers(6)); m = q == i; k = [x for x in range(3) if x != i % 3]; kind = str(g.choice(['t', 'b', 'c'], p=[.5, .3, .2])); ph = g.choice([0, g.uniform(0, np.pi)]) if i % 3 == 1 else 0.; c, s = np.cos(ph), np.sin(ph); U, V = X[..., k[0]], X[..., k[1]]; u, v = c*U+s*V, c*V-s*U
    if m.mean() < .08:
        return None
    G = [np.hypot(np.gradient(z, axis=0), np.gradient(z, axis=1))*2 for z in (u, v)]
    for _ in range(20):
        if listed:
            a, b = (float(g.choice([.2032, .225, .25])), float(g.choice([.0677, .075, .0833]))) if kind == 'b' else (float(g.choice(SIZES[kind])),)*2
        else:
            b = float(np.exp(g.uniform(np.log(.07), np.log(1.1)))); a = b*(g.uniform(2.5, 3.5) if kind == 'b' else g.choice([1, 1, 1, 1.5, 2]))
        ok = m & (G[0] < b/11) & (G[1] < b/11)
        if a < 1.24 and ok.mean() > .055 and np.ptp(v[ok]) > 7*b and np.ptp(u[ok]) > 2*a:
            return i, kind, u, v, a, b, [b]+([a] if np.ptp(u[ok]) > 7*a else [])


def samp(T, x, y):
    """T at the points (x, y); cv2.remap takes at most 32,767 rows, so the list is folded."""
    n = len(x); f = lambda a: np.resize(np.pad(a.astype(np.float32), (0, -n % 4096)), (-(-n//4096), 4096)); return cv2.remap(T, f(x), f(y), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()[:n]


def fake(seed, rep, listed=False):
    """Made-up photo of a room with things in front. rep: one plane carries tiles, panels or bricks. Returns rgb, depth, K, true pitches, kind."""
    g = np.random.default_rng([18, seed, int(rep), int(listed)]); tl = None
    while True:
        w, h, K, X, Z, q = room(g); tl = tiling(g, X, q, listed) if rep else None
        if tl or not rep:
            break
    I = np.zeros(Z.shape, np.float32)
    for i in range(6):
        m = q == i
        if m.mean() < 1e-3:
            continue
        k = [x for x in range(3) if x != i % 3]; U, V = X[..., k[0]][m], X[..., k[1]][m]; base = g.uniform(70, 200)
        if Z[m].min() > 1e3:
            I[m] = base+50; Z[m] = 0; continue
        nz = Z[m] < np.percentile(Z[m], 2)+8; u0, v0 = np.percentile(U[nz], 1), np.percentile(V[nz], 1); sp = max(np.percentile(U[nz], 99)-u0, np.percentile(V[nz], 99)-v0); T = plain(g, sp); n = len(T)-1; tex = samp(T, (U-u0)/sp*n, (V-v0)/sp*n)
        if g.random() < .5:                                       # fine grain, stronger in some places
            tex = tex+g.uniform(2, 15)*g.normal(size=len(U))*np.exp(samp(noise2(g, 256, 1.5, 1), (U-u0)/sp*255, (V-v0)/sp*255))
        if tl and tl[0] == i:
            _, kind, u, v, a, b, _ = tl; u, v = u[m], v[m]; j = {'t': g.uniform(.003, .008), 'b': g.uniform(.008, .012), 'c': g.uniform(.015, .025)}[kind]; row = np.floor(v/b); uu = u+(.5*a*(row % 2) if kind == 'b' else 0); col = np.floor(uu/a); J = (uu-col*a < j) | (v-row*b < j); shade = g.normal(0, g.uniform(0, 10), 4096)[((row*7919+col*104729) % 4096).astype(int)]; I[m] = base+shade+g.choice([-1, 1])*g.uniform(40, 80)*J+.15*tex
        else:
            I[m] = base+tex
    for _ in range(g.integers(0, 4)):
        M = np.zeros(Z.shape, np.uint8); cx, cy = int(g.uniform(0, w*2)), int(g.uniform(0, h*2)); a, b = (int(x) for x in g.uniform(.03, .15, 2)*w*2)
        if g.random() < .5:
            cv2.ellipse(M, (cx, cy), (a, b), g.uniform(0, 180), 0, 360, 1, -1)
        else:
            cv2.rectangle(M, (cx-a, cy-b), (cx+a, cy+b), 1, -1)
        m = M > 0; Z[m] = max(.4, np.percentile(Z[m][Z[m] > 0], 5)*g.uniform(.5, .9)) if (Z[m] > 0).any() else 5; I[m] = g.uniform(40, 210)+g.uniform(0, 20)*cv2.resize(noise2(g, 256, 1, 1), (w*2, h*2))[m]
    I = cv2.resize(I, (w, h), interpolation=cv2.INTER_AREA)*(g.uniform(1.2, 2.5) if g.random() < .33 else 1); y, x = np.mgrid[:h, :w]; I = I*(1+g.uniform(-.3, .3)*(x/w-.5)+g.uniform(-.3, .3)*(y/h-.5)); I = cv2.GaussianBlur(I.astype(np.float32), (0, 0), g.uniform(.3, .8)); I = np.clip(I+g.normal(0, np.exp(g.uniform(np.log(.3), np.log(4))), I.shape), 0, 255).astype(np.uint8); I = cv2.imdecode(cv2.imencode('.jpg', I, [1, int(g.integers(85, 96))])[1], 0)
    d = Z[1::2, 1::2]*(1+.004*cv2.resize(noise2(g, 64, 1.5, 1), (w, h))+.002*g.normal(size=(h, w))); d[cv2.resize(noise2(g, 128, 1.5, 1), (w, h)) > 1.4] = 0
    if g.random() < .25:                                          # depth from a laser: thin lines
        k = int(g.integers(4, 30)); d[np.arange(h) % k > 0] = 0; d[g.random((h, w)) < .5] = 0
    return np.repeat(I[..., None], 3, 2), d.astype(np.float32), K, tl[6] if tl else [], tl[1] if tl else ''


def fakejob(a):
    rgb, d, K, true, kind = fake(*a); o, PL = detect(rgb, d, K, f'fake{a}'); o.update(seed=a[0], rep=a[1], listed=a[2], true=true, kind=kind); o['err'] = min((abs(np.log(o['pitch']/t)) for t in true), default=None) if o['found'] else None; return o


# ================ marks
def inwin(x, sizes):
    return (abs(np.asarray(x)[..., None]-np.log(sizes)) <= WIN).any(-1)


def windows():
    """Union of the 2% windows of the whole list, in ln."""
    I = sorted((np.log(s)-WIN, np.log(s)+WIN) for v in SIZES.values() for s in v); o = [list(I[0])]
    for a, b in I[1:]:
        if a <= o[-1][1]:
            o[-1][1] = max(b, o[-1][1])
        else:
            o.append([a, b])
    return np.array(o)


def votes(R):
    """Found pitches -> votes (site, ln pitch, weight): within a site, neighbours less than 3% apart are merged by their median; a site's votes share a weight of 1."""
    S = collections.defaultdict(list); [S[r['set'], r['family'], r['scene']].append(np.log(r['pitch'])) for r in R]; o = []
    for s in sorted(S):
        v = np.sort(S[s]); c = np.split(v, np.flatnonzero(np.diff(v) >= .03)+1); o += [(s, float(np.median(x)), 1/len(c)) for x in c]
    return o


def ratio(R, n=2000, seed=0):
    """Mark 2: weight inside the windows over what the smooth curve of the same votes puts there. The curve is kept inside the searchable range."""
    V = votes(R)
    if not V:
        return None
    x, w = np.array([v[1] for v in V]), np.array([v[2] for v in V]); sit = sorted({v[0] for v in V}); ix = np.array([sit.index(v[0]) for v in V]); lo, hi = np.log(LO), np.log(HI); W = np.clip(windows(), lo, hi); m = (ndtr((W[:, 1]-x[:, None])/KER)-ndtr((W[:, 0]-x[:, None])/KER)).sum(1)/(ndtr((hi-x)/KER)-ndtr((lo-x)/KER)); h = inwin(x, sum(SIZES.values(), [])).astype(float)
    a, b = (np.bincount(ix, w*y, len(sit)) for y in (h, m)); g = np.random.default_rng(seed); q = g.integers(len(sit), size=(n, len(sit))); B = a[q].sum(1)/b[q].sum(1); return dict(ratio=float(a.sum()/b.sum()), ci=[float(v) for v in np.percentile(B, [2.5, 97.5])], sites=len(sit), votes=len(V), inside=float(a.sum()/len(sit)), expected=float(b.sum()/len(sit)))


GX = np.round(np.arange(-.7, .7001, .005), 3)


def comb(V, kind):
    """A kind's size curve from the votes given: smooth part plus peaks, weights by 40 rounds of expectation-maximisation. Returns a function of ln pitch (a table with steps of .001)."""
    c = np.log(SIZES[kind]); nk = len(c); N = lambda x, m, s: np.exp(-.5*((x-m)/s)**2)/s/np.sqrt(2*np.pi); y = np.array([v[1] for v in V]); w = np.array([v[2] for v in V]); flat = 1/np.log(HI/LO); sm = (lambda x: (N(x[..., None], y, KER)*w).sum(-1)/w.sum()) if len(V) else (lambda x: np.full(x.shape, flat)); p = np.r_[.5, np.full(nk, .5/nk)]
    if len(V):
        L = np.concatenate([sm(y)[:, None], N(y[:, None], c, PEAK)], 1)
        for _ in range(40):
            r = L*p; r /= r.sum(1, keepdims=True); p = (w[:, None]*r).sum(0)+np.r_[1, np.full(nk, 1/nk)]; p /= p.sum()
    X = np.arange(-5, 3, .001); Y = p[0]*sm(X)+(N(X[:, None], c, PEAK)*p[1:]).sum(-1); return lambda x: np.interp(x, X, Y)


def gain(t, f, key):
    """Mark 3 for one photo: 200 wrong scales, hill times comb, median. The hill is centred on the wrong scale, as in use."""
    e = np.random.default_rng(zlib.crc32(('k18gain:'+key).encode())).normal(0, .15, 200); x = e[:, None]+GX; L = -.5*(GX/.15)**2+np.log(np.maximum(f(t+x), 1e-300)); c = np.cumsum(np.exp(L-L.max(1, keepdims=True)), 1); m = x[np.arange(200), (c >= .5*c[:, -1:]).argmax(1)]; return float(1-abs(m).mean()/abs(e).mean())


def shares(D):
    """Weight of each dev photo: photos equal in a site, sites equal in a family, families equal."""
    n = collections.Counter((r['family'], r['scene']) for r in D); s = collections.Counter(f for f, _ in n); return np.array([1/(len(s)*s[r['family']]*n[r['family'], r['scene']]) for r in D])


def bootmean(D, y, n=2000, seed=0):
    """95% interval of a dev share, sites redrawn within families."""
    S = collections.defaultdict(lambda: collections.defaultdict(list)); [S[r['family']][r['scene']].append(v) for r, v in zip(D, y)]; g = np.random.default_rng(seed); o = np.zeros(n)
    for f in S:
        m = np.array([np.mean(v) for v in S[f].values()]); o += m[g.integers(len(m), size=(n, len(m)))].mean(1)/len(S)
    return [float(v) for v in np.percentile(o, [2.5, 97.5])]


def marks(D, A):
    """D: all dev photos, A: ARKitScenes photos; rows with found, pitch, label (one of KIND). Returns the three marks and the verdict."""
    w = shares(D); F = [r for r in D+A if r['found']]; cov = np.array([float(r['found'] and r['label'] in SIZES) for r in D]); m1 = float(w@cov); m2 = ratio(F); byk = {k: [r for r in F if r['label'] == k] for k in SIZES}; G = np.zeros(len(D)); cache = {}
    for i, r in enumerate(D):
        if cov[i]:
            s = (r['set'], r['family'], r['scene']); k = r['label']
            if (s, k) not in cache:
                cache[s, k] = comb([v for v in votes(byk[k]) if v[0] != s], k)
            G[i] = gain(np.log(r['pitch']), cache[s, k], r['id'])
    m3 = float(w@G); r2 = m2['ratio'] if m2 else 0.; ok = [m1 >= .12, bool(m2 and r2 >= 2 and m2['ci'][0] > 1.3), m3 >= .05]; v = 'KILL' if m1 < .06 or r2 < 1.3 else 'PASS' if all(ok) else 'NOT PASSED'
    return dict(verdict=v, coverage=m1, coverage_ci=bootmean(D, cov), ratio=m2, paper_gain=m3, paper_gain_ci=bootmean(D, G), met=dict(coverage=bool(ok[0]), ratio=ok[1], gain=bool(ok[2])), covered=int(cov.sum()), gain_per_covered=float(G[cov > 0].mean()) if cov.any() else 0.), G


def world(seed, cover, std, focus, err=.006):
    """Made-up photos: cover = chance of a found pitch of a listed kind; std = share of those at a listed size; focus = how few sizes carry most of the weight."""
    g = np.random.default_rng([181, seed]); W = {k: g.dirichlet(np.full(len(v), focus)) for k, v in SIZES.items()}; R = []
    for f, ns, per in [('dev%d' % i, 20, 2) for i in range(10)]+[('ARKitScenes', 380, 4)]:
        for s in range(ns):
            k = str(g.choice(['t', 'c', 'b'], p=[.6, .15, .25])); has = g.random() < cover*1.4; other = g.random() < .15; sz = float(g.choice(SIZES[k], p=W[k])) if g.random() < std else float(np.exp(np.clip(g.normal(np.log(np.median(SIZES[k])), .5), np.log(.062), np.log(1.2))))
            for i in range(per):
                r = dict(id=f'{f}/{s}/{i}', set='ark' if f == 'ARKitScenes' else 'dev', family=f, scene=str(s), found=False, label='n')
                if has and g.random() < 1/1.4:
                    r.update(found=True, label=k, pitch=float(np.clip(sz*np.exp(g.normal(0, err)), LO, HI)))
                elif other:
                    r.update(found=True, label='o', pitch=float(np.exp(g.uniform(np.log(LO), np.log(HI)))))
                R.append(r)
    return [r for r in R if r['set'] == 'dev'], [r for r in R if r['set'] == 'ark']


def job_world(a):
    r = marks(*world(*a))[0]; return r['verdict'], r['coverage'], r['ratio']['ratio'], r['ratio']['ci'][0], r['paper_gain'], r['gain_per_covered']


# ================ photos
def load(p):
    z = np.load(p); return z['rgb'], z['depth'], z['K']


def outline(rgb, px, w=800):
    """The photo with the surface outlined."""
    k = w/max(rgb.shape[:2]); im = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)[..., ::-1].copy()
    if px is not None:
        m = cv2.morphologyEx(cv2.resize(px.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(im, c, -1, (0, 0, 0), 4); cv2.drawContours(im, c, -1, (0, 255, 255), 2)
    return im


def findjob(a):
    r, p, md = a
    try:
        rgb, d, K = load(p); assert rgb.shape[:2] == d.shape, 'size'; o, PL = detect(rgb, np.where(np.isfinite(d), d, 0), K, r['id'])
        if o['found'] and md:
            cv2.imwrite(f"{md}/{sha('k18:'+r['id'])[:16]}.png", PL[o['plane']][2].astype(np.uint8)*255)
        return dict(r, **o)
    except Exception as e:
        return dict(r, found=False, error=repr(e)[:200])


def run(jobs, out, name):
    """Resumable: one line per photo, written as it comes."""
    p = f'{out}/{name}.jsonl'; done = {r['id'] for r in rd(p)} if os.path.exists(p) else set(); J = [j for j in jobs if j[0]['id'] not in done]; t0 = time.time(); print(name, len(jobs), 'photos,', len(done), 'done before', flush=True)
    with ProcessPoolExecutor(PROC) as ex, open(p, 'a') as f:
        for i, r in enumerate(ex.map(findjob, J)):
            f.write(json.dumps(r)+'\n'); f.flush()
            if (i+1) % 100 == 0:
                print(i+1, 'of', len(J), round(time.time()-t0), 's', flush=True)
    return rd(p)


def sources(kind, src, out):
    """The photos to be scored: (row, file). dev: dev half only. ark: role train only, as listed by `roles`."""
    if kind == 'ark':
        L = json.load(open(f'{out}/ark_train.json')); bad = set(L['held']); R = L['photos']; assert len(R) == 1513 and len({r['scene'] for r in R}) == 381 and not bad & {r['scene'] for r in R}, 'site roles'; return [(dict(id='ARKitScenes/'+r['id'], set='ark', family='ARKitScenes', scene=r['scene']), f"{src}/{r['npz']}") for r in R]
    R = [r for r in map(json.loads, open(f'{src}/index.jsonl')) if r['half'] == 'dev']; assert len(R) == 330 and len({(r['family'], r['scene']) for r in R}) == 198 and not any(r['family'] == 'ETH3D' and r['scene'] in CLOSED for r in R); return [(dict(id=r['id'], set='dev', family=r['family'], scene=r['scene']), f"{src}/{r['npz']}") for r in R]


def checkjob(a):
    r, p = a
    try:
        rgb, d, K = load(p); assert rgb.shape[:2] == d.shape, 'size'; t = time.time(); PL = planes(np.where(np.isfinite(d), d, 0), np.asarray(K, float), np.random.default_rng(0)); return dict(r, hw=list(d.shape), depth=float((d > 0).mean()), f=float(K[0, 0]/max(d.shape)), skew=float(abs(K[0, 0]/K[1, 1]-1)), planes=len(PL), area=float(sum(q[3] for q in PL)), sec=time.time()-t)
    except Exception as e:
        return dict(r, error=repr(e)[:200])


def main(argc, *argv):
    c = argv[1]
    if c == 'selftest' and argv[2] == 'marks':
        W = windows(); cov = float((np.clip(W, np.log(LO), np.log(HI))[:, 1]-np.clip(W, np.log(LO), np.log(HI))[:, 0]).sum()/np.log(HI/LO)); print('windows', len(W), 'cover', round(cov, 3)); assert abs(cov-.26) < .01; N = 100; C = dict(standard=(.25, .85, .5), smooth=(.25, 0, .5), rare=(.035, .85, .5), many=(.14, .6, 50)); T = {}
        V = votes([dict(set='a', family='f', scene='s', pitch=x) for x in (.300, .305, .309, .5)]); assert len(V) == 2 and abs(np.exp(V[0][1])-.305) < 1e-9 and V[0][2] == .5
        with ProcessPoolExecutor(PROC) as ex:
            for n, p in C.items():
                q = list(ex.map(job_world, [(s,)+p for s in range(N)])); T[n] = collections.Counter(x[0] for x in q); print(n, dict(T[n]), 'mean coverage %.3f ratio %.2f lower end %.2f paper gain %.3f, per covered photo %.2f' % tuple(np.mean([x[1:] for x in q], 0)), flush=True)
        assert T['standard']['PASS'] >= .95*N and T['smooth']['PASS'] == 0 and T['smooth']['KILL'] >= .9*N and T['rare']['KILL'] >= .95*N and T['many']['PASS'] <= .05*N; print('ok'); return 0
    if c == 'selftest':
        out = argv[3]; os.makedirs(out, exist_ok=True); part = argv[4] if argc > 4 else 'all'; k = int(argv[5]) if argc > 5 else 10**9; T = dict(no=(500, False, False), yes=(200, True, False), list=(200, True, True)); res = {}
        with ProcessPoolExecutor(PROC) as ex:
            for n, (N, rep, li) in T.items():
                if part in ('all', n):
                    t = time.time(); R = list(ex.map(fakejob, [(s, rep, li) for s in range(min(N, k))])); wr(f'{out}/{n}.jsonl', R); f = np.array([r['found'] for r in R]); e = np.array([r['err'] for r in R if r['found'] and rep], float); res[n] = dict(photos=len(R), found=float(f.mean()), within=float((e < .02).mean()) if len(e) else None, median_err=float(np.median(e)) if len(e) else None, sec=float(np.mean([r['sec'] for r in R])), wall=round(time.time()-t)); print(n, res[n], flush=True)
        if part == 'all':
            res['ok'] = bool(res['no']['found'] <= .04 and min(res['yes']['found'], res['list']['found']) >= .8 and min(res['yes']['within'], res['list']['within']) >= .9)
            for n in ('yes', 'list'):                             # through the search and into mark 2: sizes at random against listed sizes
                res[n+'_ratio'] = ratio([dict(set='made up', family='f', scene=str(r['seed']), pitch=r['pitch']) for r in rd(f'{out}/{n}.jsonl') if r['found']]); print(n, 'ratio', res[n+'_ratio'])
        json.dump(res, open(f'{out}/selftest_{part}.json', 'w'), indent=1); print(res.get('ok')); return 0
    if c == 'roles':
        import train_c1 as t; root, src, out = argv[2:5]; os.makedirs(out, exist_ok=True); R = t.load(','.join(f'{root}/{k}' for k in ('ark', 'av2', 'ca', 'hs', 'pi', 'ta', 'ms1', 'ms2'))); A = [r for r in R if r['family'] == 'ARKitScenes']; tr = {r['id'] for r in A if r['role'] == 'train'}; held = sorted({r['scene'] for r in A if r['role'] != 'train'}); I = [r for r in rd(f'{src}/index.jsonl') if r['id'] in tr]; assert len(I) == len(tr) and not set(held) & {r['scene'] for r in I}; json.dump(dict(photos=I, held=held), open(f'{out}/ark_train.json', 'w')); print('ARKitScenes train', len(I), 'photos', len({r['scene'] for r in I}), 'sites; held back', len(held)); return 0
    if c == 'check':
        out = argv[4]; o = {}
        for k, s in (('ark', argv[2]), ('dev', argv[3])):
            with ProcessPoolExecutor(PROC) as ex:
                R = list(ex.map(checkjob, sources(k, s, out)))
            for f in sorted({r['family'] for r in R}):
                q = [r for r in R if r['family'] == f]; g = [r for r in q if 'error' not in r]; o[f] = dict(photos=len(q), errors=len(q)-len(g), hw=sorted({tuple(r['hw']) for r in g}), depth=[round(float(x), 3) for x in np.percentile([r['depth'] for r in g], [0, 50, 100])], focal=[round(float(x), 2) for x in np.percentile([r['f'] for r in g], [0, 50, 100])], skew=round(max(r['skew'] for r in g), 4), no_plane=float(np.mean([r['planes'] == 0 for r in g])), planes=float(np.mean([r['planes'] for r in g])), area=round(float(np.mean([r['area'] for r in g])), 2), sec=round(float(np.mean([r['sec'] for r in g])), 1)); print(f, o[f], flush=True)
        json.dump(o, open(f'{out}/check.json', 'w'), indent=1); return 0
    if c == 'pilot':
        ix, ids, out = argv[2:5]; os.makedirs(out+'/masks', exist_ok=True); W = set(open(ids).read().split()); B = os.path.dirname(ix); R = run([(dict(id=r['family']+'/'+r['id'], set='pilot', family=r['family'], scene=r['scene']), f"{B}/{r['npz']}", out+'/masks') for r in rd(ix) if r['id'] in W], out, 'pilot'); P = {r['family']+'/'+r['id']: f"{B}/{r['npz']}" for r in rd(ix)}; F = [r for r in R if r['found']]; print('photos', len(R), 'errors', sum('error' in r for r in R), 'found', len(F), 'sec', np.percentile([r.get('sec', 0) for r in R], [50, 95, 100]).tolist())
        for j in range(0, len(F), 6):
            page([(f"{r['id']} {r['pitch']*1000:.0f}mm z{r['z']:.1f}/{r['limit']:.1f} s{r['score']:.2f} px{r['px']:.0f} n{r['repeats']:.0f}", outline(load(P[r['id']])[0], mask(out, r['id']))) for r in F[j:j+6]], f'{out}/pilot_{j//6:02d}.jpg', 3)
        return 0
    if c == 'find':
        k, src, out = argv[2:5]; os.makedirs(out+'/masks', exist_ok=True); h = sha(open(__file__).read()); p = f'{out}/frozen.txt'
        if not os.path.exists(p):
            open(p, 'w').write(h)
        assert open(p).read() == h, 'the script changed after the search began'; R = run([(r, q, out+'/masks') for r, q in sources(k, src, out)], out, 'found_'+k); print(k, 'photos', len(R), 'errors', sum('error' in r for r in R), 'with a pitch', sum(r['found'] for r in R)); return 0
    if c == 'sheets':
        out, ark, dev = argv[2:5]; R = []
        for k, s in (('ark', ark), ('dev', dev)):
            P = {r['id']: q for r, q in sources(k, s, out)}; F = rd(f'{out}/found_{k}.jsonl'); assert len(F) == len(P); R += [(r['id'], P[r['id']]) for r in F if r['found']]
        R.sort(key=lambda r: sha('k18sheet:'+r[0])); os.makedirs(out+'/sheets', exist_ok=True); json.dump({f'{i+1:04d}': r[0] for i, r in enumerate(R)}, open(out+'/sheet_key.json', 'w'))
        for j in range(0, len(R), 4):
            page([(f'{j+i+1:04d}', outline(load(p)[0], mask(out, x))) for i, (x, p) in enumerate(R[j:j+4])], f'{out}/sheets/{j//4+1:03d}.jpg', 2)
        print(len(R), 'photos on', -(-len(R)//4), 'sheets'); return 0
    if c == 'score':
        out = argv[2]; assert not os.path.exists(f'{out}/score.json'), 'scored before'; assert open(f'{out}/frozen.txt').read() == sha(open(__file__).read()), 'the script changed'; key = json.load(open(f'{out}/sheet_key.json')); T = []
        for p in argv[3:5]:
            t = dict(l.split()[:2] for l in open(p) if l.strip() and l[0] != '#'); assert set(t) == set(key) and set(t.values()) <= set(KIND), p; T.append(t)
        lab = {key[i]: T[0][i] if T[0][i] == T[1][i] else 'o' for i in key}; D, A = ([dict(r, label=lab[r['id']] if r['found'] else 'n') for r in rd(f'{out}/found_{k}.jsonl')] for k in ('dev', 'ark')); assert len(D) == 330 and len(A) == 1513 and not any('error' in r for r in D+A); o, G = marks(D, A); st = {m['id'] for m in json.load(open(argv[5]))['marks']}; S = collections.defaultdict(list); [S[r['set'], r['family'], r['scene']].append(np.log(r['pitch'])) for r in D+A if r['found']]
        o['report_only'] = dict(step0_photos_found=float(np.mean([r['found'] for r in D if r['id'] in st])), found_dev=sum(r['found'] for r in D), found_ark=sum(r['found'] for r in A), sd_within_site=float(np.sqrt(np.mean([np.var(v, ddof=1) for v in S.values() if len(v) > 1]))), sites_with_two=sum(len(v) > 1 for v in S.values()), ratio_dev=ratio([r for r in D if r['found']]), ratio_ark=ratio([r for r in A if r['found']]), readers_agree=float(np.mean([T[0][i] == T[1][i] for i in key])), labels={k: dict(dev=sum(r['found'] and r['label'] == k for r in D), ark=sum(r['found'] and r['label'] == k for r in A)) for k in KIND}, family={f: dict(coverage=float(shares([r for r in D if r['family'] == f])@[r['found'] and r['label'] in SIZES for r in D if r['family'] == f])) for f in sorted({r['family'] for r in D})})
        wr(f'{out}/photos.jsonl', [dict({k: r.get(k) for k in ('id', 'set', 'family', 'scene', 'found', 'label', 'pitch', 'z', 'limit', 'score', 'px', 'repeats')}, gain=g) for r, g in zip(D+A, list(G)+[None]*len(A))]); json.dump(o, open(f'{out}/score.json', 'w'), indent=1); print(json.dumps(o, indent=1)); return 0
    print(__doc__); return 2


def mask(out, i):
    m = cv2.imread(f"{out}/masks/{sha('k18:'+i)[:16]}.png", 0); return m > 0


def page(L, p, nc):
    """Pictures with a caption, nc to a row."""
    H = max(im.shape[0] for _, im in L)+34; W = max(im.shape[1] for _, im in L); S = np.full((H*-(-len(L)//nc), W*nc, 3), 255, np.uint8)
    for i, (t, im) in enumerate(L):
        y, x = i//nc*H, i % nc*W; S[y+34:y+34+im.shape[0], x:x+im.shape[1]] = im; cv2.putText(S, t, (x+6, y+25), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(p, S, [1, 88])


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
