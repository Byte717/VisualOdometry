"""X1 kill test K1: do depth models fail in a consistent way on random VALID patch swaps between photos with measured depth?
Specification and marks: context/driver/X1_ideas.md, sections 3 and 4 with amendment 1 (fixed). Open choices: experiments/X1/K1/NOTES.md.
K1 IS CLOSED AS NOT VALID (experiments/X1/K1/RULING_2.md: the main arm is empty). Do not run 'score' on it; the code is kept for the successor K1b.

usage: python x1_swap.py pick <train dir> <out> <set> <first> <last>    hosts of rank first..last-1 per family (main = 0 80, pilot = 80 88) and, once, the donors (CPU)
       python x1_swap.py base <out> <model> <set or ->                    GPU: untouched hosts of the set and all donors ('-' = donors only); resumable
       python x1_swap.py match <out> <set>                                CPU: candidates and the picks of every arm; loosens the border limit once by the spec's rule
       python x1_swap.py build <out> <set> [poisson]                      CPU: the swapped pictures and their true depth
       python x1_swap.py run <out> <set> <model> [poisson]                GPU: predictions (moge2 all arms; the others arms 1, 3, 5, 8 at the large size); resumable
       python x1_swap.py rows <out> <set> [poisson]                       CPU: medians per picture
       python x1_swap.py score <out> <set> <json> [poisson]               the marks. ONE look, on the main set only
       python x1_swap.py check <out> <set>                                matching rates and validity numbers (arms 1 and 2 only); no deciding statistic
       python x1_swap.py sheet <out> <set> <jpg> <host> [host ...]        pictures and true depth of all arms
       python x1_swap.py selftest [quick]                                 made-up data with known answers
Geometry: pixel i covers [i, i+1]. Canvas = the photo cropped around its principal point to a C1 shape and shrunk evenly. A maps a canvas pixel to a donor photo pixel, A = K_donor diag(m,1,1) Q(yaw) K_canvas^-1,
m = -1 mirrors the donor. Its third output is q_z; a donor surface at depth Z has depth Z / q_z in the host camera (rule 1). Truth and predictions are kept at every second canvas pixel."""
import collections
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time

import cv2
import numpy as np

import train_c1 as c1

T, S, BAND, NP, NB = 14, 2, 3, 12, 48                 # token, stored step, band in tokens, places, border points
SIZES, YAWS = (6, 12), tuple(range(-20, 21, 5))
R90, LOOSE, COL, FULL, FAR, NEAR = .05, .08, 25/255, .05, .15, .03
MODELS = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
FAM = {'ARKitScenes': ('ark', '', 1), 'Hypersim': ('hs', '', 1), 'MetricScenes-photo': ('ms1', '', 1), 'PanoInfinigen': ('pi', 'indoor', 1), 'TartanAirV2': ('ta', '', 2)}      # source, id prefix, hosts per site
NATIVE = ['ark', 'av2', 'ca', 'hs', 'pi', 'ta', 'ms1', 'ms2']
NDON, OTHERS = 600, (1, 3, 5, 8)
DECIDE = {'pass', 'raw_pass', 'after_fit_pass', 'finding', 'owner_confirmed', 'with_content', 'context_decides', 'use_own', 'kill'}      # decisions; emptied when the test is not valid
cv2.setNumThreads(1)                                     # a forked worker hangs if the parent has used OpenCV's threads
B = {}                                                   # shared with forked workers
sha = lambda x: hashlib.sha256(f'x1:{x}'.encode()).hexdigest()
rng = lambda *a: np.random.default_rng(int(sha(':'.join(map(str, a)))[:12], 16))
rd = lambda p: [json.loads(x) for x in open(p)]


def wr(p, R):
    open(p+'.tmp', 'w').writelines(json.dumps(r)+'\n' for r in R); os.replace(p+'.tmp', p)


def save(p, a, z=False):
    t = f'{p}.{os.getpid()}.tmp'; f = open(t, 'wb'); np.savez(f, **a) if z else np.save(f, a); f.close(); os.replace(t, p)


# ---------------------------------------------------------------- geometry

def frame(p):
    z = np.load(p); d = z['depth'].astype(np.float32); return z['rgb'], np.where(np.isfinite(d) & (d > 0), d, 0), z['K'].astype(np.float64)


def crop(h, w, K):
    """Largest crop centred on the principal point with the nearest C1 shape's aspect: box, shape, photo pixels per canvas pixel, camera matrix of the canvas."""
    hw, hh = min(K[0, 2], w-K[0, 2]), min(K[1, 2], h-K[1, 2]); H, W = c1.shape(hh, hw); k = min(2*hw/W, 2*hh/H); cw, ch = int(W*k+1e-6), int(H*k+1e-6); x, y = min(max(round(K[0, 2]-cw/2), 0), w-cw), min(max(round(K[1, 2]-ch/2), 0), h-ch)
    return (x, y, cw, ch), (H, W), min(cw/W, ch/H), np.array([[W/cw, 0, -x*W/cw], [0, H/ch, -y*H/ch], [0, 0, 1]]) @ K


def yawm(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def hom(Kd, yaw, m, Kc, zoom=None):
    """Canvas pixel -> donor photo pixel. zoom = (k, x, y): the content is enlarged k times about canvas point (x, y)."""
    A = Kd @ np.diag([m, 1., 1.]) @ yawm(yaw) @ np.linalg.inv(Kc)
    return A if zoom is None else A @ np.array([[1/zoom[0], 0, zoom[1]*(1-1/zoom[0])], [0, 1/zoom[0], zoom[2]*(1-1/zoom[0])], [0, 0, 1]])


def proj(A, u):
    s = np.einsum('...ij,...mj->...mi', A, np.concatenate([u, np.ones_like(u[..., :1])], -1)); return s[..., :2]/s[..., 2:], s[..., 2]


def stretch(A, p, s):
    """Smallest and largest donor pixels per canvas pixel (singular values of the local map)."""
    J = (A[..., None, :2, :2]-p[..., None]*A[..., None, 2:, :2])/s[..., None, None]; a, b, c, d = J[..., 0, 0], J[..., 0, 1], J[..., 1, 0], J[..., 1, 1]; u, v = np.hypot(a+d, c-b), np.hypot(a-d, b+c); return abs(u-v)/2, (u+v)/2


def near(d, p, hw):
    """Depth at photo pixels p (nearest sample; the depth map may be coarser than the photo). Outside the photo: 0."""
    x, y = np.floor(p[..., 0]*d.shape[1]/hw[1]).astype(int), np.floor(p[..., 1]*d.shape[0]/hw[0]).astype(int); ok = (x >= 0) & (y >= 0) & (x < d.shape[1]) & (y < d.shape[0]); return np.where(ok, d[np.clip(y, 0, d.shape[0]-1), np.clip(x, 0, d.shape[1]-1)], 0)


def five(x, y, L):
    return np.array([[x, y], [x+L, y], [x+L, y+L], [x, y+L], [x+L/2, y+L/2]], float)


def grid(x, y, L, step, at):
    g = np.arange(0, L, step)+at; return np.stack(np.meshgrid(x+g, y+g), -1)


def warp(rgb, A, x, y, L):
    """L x L canvas pixels from (x, y), filled from the donor photo: cubic samples at donor resolution or finer, then the mean over each canvas pixel."""
    q = five(x, y, L); n = math.ceil(L*max(1, float(stretch(A, *proj(A, q))[1].max()))-1e-6); M = lambda a, bx, by: np.array([[a, 0, bx], [0, a, by], [0, 0, 1.]])
    im = cv2.warpPerspective(rgb, M(1, -.5, -.5) @ A @ M(L/n, x+.5*L/n, y+.5*L/n), (n, n), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101); return im if n == L else cv2.resize(im, (L, L), interpolation=cv2.INTER_AREA)


def truth(d, hw, A, x, y, L):
    p, q = proj(A, grid(x, y, L, S, .5).reshape(-1, 2)); return (near(d, p, hw)/q).reshape(L//S, L//S).astype(np.float32)


def canvas(rgb, d, K):
    (x, y, cw, ch), (H, W), k, Kc = crop(*rgb.shape[:2], K); im = cv2.resize(rgb[y:y+ch, x:x+cw], (W, H), interpolation=cv2.INTER_AREA); u = np.stack(np.meshgrid(np.arange(W)+.5, np.arange(H)+.5), -1); z = near(d, u*[cw/W, ch/H]+[x, y], rgb.shape[:2]); return im, z.astype(np.float32), Kc, k


def places(z, n):
    """All tiles of n x n tokens at least 2 tokens from the edge with depth on >= 80%: rows and columns in tokens."""
    h, w = z.shape[0]//T, z.shape[1]//T; k = (z > 0).reshape(h, T, w, T).mean((1, 3)); c = np.pad(k.cumsum(0).cumsum(1), ((1, 0), (1, 0))); a = (c[n:, n:]-c[:-n, n:]-c[n:, :-n]+c[:-n, :-n])/n**2; ok = np.zeros_like(a, bool); ok[2:h-n-1, 2:w-n-1] = a[2:h-n-1, 2:w-n-1] >= .8-1e-9; return np.argwhere(ok)


# ---------------------------------------------------------------- hosts and donors

def src(root, out, k):
    return next(p for p in (f'{out}/src/{k}', f'{root}/src/{k}') if os.path.exists(f'{p}/index.jsonl'))


def rows_ok(root, out):
    """Frames of the five families on C1 'train' sites that pass the C1 filter; roles come from train_c1.load over all eight native target dirs."""
    R = c1.load(','.join(f'{root}/c1/{k}' for k in NATIVE)); role = {(r['g'], r['scene']): r['role'] for r in R}; ok = {(r['family'], r['id']): r for r in R if r['v'] == 0 and r['al'] < .25 and abs(r['e']) < 1}; o = {}
    for f, (k, pre, cap) in FAM.items():
        d = src(root, out, k); q = [dict(family=f, id=r['id'], scene=r['scene'], p=f"{d}/{r['npz']}") for r in rd(f'{d}/index.jsonl') if r['family'] == f and r['id'].startswith(pre) and (f, r['id']) in ok and ok[f, r['id']]['role'] == 'train']; o[f] = sorted(q, key=lambda r: sha(r['id']))
        assert q and all(role[c1.fam(r)[0], r['scene']] == 'train' for r in q); print(f, 'usable train frames', len(q), 'sites', len({r['scene'] for r in q}), flush=True)
    return o


def fits(r):
    z = np.load(r['p']); return crop(*z['rgb'].shape[:2], z['K'].astype(np.float64))[2] >= 1


def try_host(r):
    cv2.setNumThreads(1); rgb, d, K = frame(r['p']); im, z, Kc, k = canvas(rgb, d, K)
    if k < 1:
        return None
    P = {n: places(z, n) for n in SIZES}
    if min(map(len, P.values())) < NP:
        return None
    return dict(r, hw=im.shape[:2], P={n: P[n][rng(r['id'], n).permutation(len(P[n]))[:NP]].tolist() for n in SIZES}, known=float((z > 0).mean())), dict(rgb=im, z=z[::S, ::S], K=Kc)


def put_donor(a):
    cv2.setNumThreads(1); i, r, p = a; rgb, d, K = frame(r['p']); im, z, Kc, k = canvas(rgb, d, K); assert k >= 1; save(p, dict(rgb=im, z=z[::S, ::S], K=Kc), True); return dict(r, hw=im.shape[:2])


def pick(root, out, name, a, b):
    F = rows_ok(root, out); o = f'{out}/{name}'; os.makedirs(f'{o}/h', exist_ok=True); H = []
    with mp.Pool(16) as pool:
        for f, q in F.items():
            n, use, bad = collections.Counter(), [], collections.Counter()
            for r in q:
                if len(use) == b:
                    break
                if n[r['scene']] < FAM[f][2]:
                    t = try_host(r); bad['tried'] += 1
                    if t:
                        n[r['scene']] += 1; use.append(t)
            for r, z in use[a:b]:
                save(f"{o}/h/{len(H)}.npz", z, True); H.append(r)
            print(f, 'hosts', len(use[a:b]), 'of ranks', a, b, 'tried', bad['tried'], flush=True)
        wr(f'{o}/hosts.jsonl', H)
        if not os.path.exists(f'{out}/donors.jsonl'):
            D = []; os.makedirs(f'{out}/d', exist_ok=True)
            for f, q in F.items():
                q = [r for r, k in zip(q, pool.map(fits, [r for r in q], 8)) if k]; s = collections.defaultdict(list); [s[r['scene']].append(r) for r in q]; L = [r for i in range(max(map(len, s.values()))) for v in s.values() for r in v[i:i+1]][:NDON]; print(f, 'donors', len(L), 'sites', len({r['scene'] for r in L}), 'frames large enough', len(q), flush=True); D += L
            wr(f'{out}/donors.jsonl', pool.map(put_donor, [(i, r, f'{out}/d/{i}.npz') for i, r in enumerate(D)], 4))


# ---------------------------------------------------------------- matching

def pct(x, q):
    """Row-wise percentile that leaves out nan; nan if a row has none."""
    x = np.sort(x, -1); n = np.isfinite(x).sum(-1); t = np.maximum(n-1, 0)*q; i = np.floor(t).astype(int); j = np.minimum(i+1, np.maximum(n-1, 0)); g = lambda k: np.take_along_axis(x, k[..., None], -1)[..., 0]; return np.where(n > 0, g(i)+(g(j)-g(i))*(t-i), np.nan)


def ln(x):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(x > 0, np.log(np.maximum(x, 1e-9)), np.nan)


def belief(out, name, i):
    """Mean and spread of the five models' ln depth on an untouched canvas; None if a model has not run."""
    p = [f'{out}/{name}base/{m}/{i}.npy' for m in MODELS]
    if not all(map(os.path.exists, p)):
        return None
    L = np.stack([ln(np.load(q)) for q in p]); return np.stack([L.mean(0), L.std(0)], -1).astype(np.float32)


def flat(L):
    n = [a.shape[0]*a.shape[1] for a in L]; return dict(a=np.concatenate([a.reshape(n[i], -1) for i, a in enumerate(L)]), o=np.r_[0, np.cumsum(n)[:-1]], hw=np.array([a.shape[:2] for a in L]))


def look(f, d, p, hw):
    """Values of the flattened maps f of donors d at points p given in an image of size hw."""
    h, w = f['hw'][d, 0][:, None], f['hw'][d, 1][:, None]; x, y = np.clip(np.floor(p[..., 0]*w/hw[:, 1:]).astype(int), 0, w-1), np.clip(np.floor(p[..., 1]*h/hw[:, :1]).astype(int), 0, h-1); return f['a'][f['o'][d][:, None]+y*w+x]


def load_donor(r):
    cv2.setNumThreads(1); rgb, d, K = frame(r['p']); return d, K, rgb.shape[:2], crop(*rgb.shape[:2], K)[0]


def bank(out, f, pool):
    D = [(i, r) for i, r in enumerate(rd(f'{out}/donors.jsonl')) if r['family'] == f]; L = pool.map(load_donor, [r for _, r in D], 8); C = [np.load(f'{out}/d/{i}.npz')['rgb'] for i, _ in D]; M = [belief(out, '', f'd{i}') for i, _ in D]
    return dict(i=np.array([i for i, _ in D]), id=np.array([r['id'] for _, r in D]), scene=np.array([r['scene'] for _, r in D]), z=flat([a[0][..., None] for a in L]), K=np.stack([a[1] for a in L]), hw=np.array([a[2] for a in L]), box=np.array([a[3] for a in L]), rgb=flat(C), mu=flat(M) if all(m is not None for m in M) else None)


def border(x, y, L):
    t = (np.arange(NB//4)+.5)*L/(NB//4); o = np.zeros_like(t); return np.concatenate([np.stack(q, -1) for q in ((x+t, y+o), (x+t, y+o+L), (x+o, y+t), (x+o+L, y+t))])


def host_at(H, u):
    """Host values at canvas points u (..., 2): ln measured depth, colour, belief."""
    b, (hh, ww) = H['box'], H['rgb'].shape[:2]; iy, ix = np.clip(u[..., 1].astype(int), 0, hh-1), np.clip(u[..., 0].astype(int), 0, ww-1); return ln(near(H['d'], u*[b[2]/ww, b[3]/hh]+[b[0], b[1]], H['hw'])), H['rgb'][iy, ix].astype(np.float32), None if H['mu'] is None else H['mu'][iy//S, ix//S]


def donor_at(d, A, u):
    """Donor values at canvas points u of candidates (donor d, map A), moved into the host camera."""
    D = B['D']; p, q = proj(A, u); c = (p-D['box'][d, None, :2])/D['box'][d, None, 2:]*D['rgb']['hw'][d][:, None, ::-1]; lq = np.log(q); m = None if D['mu'] is None else look(D['mu'], d, c, D['rgb']['hw'][d]).copy()
    if m is not None:
        m[..., 0] -= lq
    return ln(look(D['z'], d, p, D['hw'][d])[..., 0])-lq, look(D['rgb'], d, c, D['rgb']['hw'][d]).astype(np.float32), m


def bhat(a, b):
    v, w = a[..., 1]**2+.02**2, b[..., 1]**2+.02**2; return (a[..., 0]-b[..., 0])**2/(v+w)/4+.5*np.log((v+w)/2/np.sqrt(v*w))


def search(a):
    """All candidates for one host and tile size; returns the picks of every arm and the counts."""
    i, r, n, thr = a; D = B['D']; L = n*T; z = np.load(f"{B['o']}/h/{i}.npz"); _, d, K = frame(r['p']); H = dict(d=d, hw=np.load(r['p'])['rgb'].shape[:2], rgb=z['rgb'], mu=belief(B['o'], '/', i) if D['mu'] is not None else None); H['box'] = crop(*H['hw'], K)[0]; g = rng(r['id'], n, 'arms'); P = np.array(r['P'][str(n)])
    X = [(k, y, m) for k in range(len(D['i'])) for y in YAWS for m in (1, -1)]; dn, yw, mi = (np.array(v) for v in zip(*X)); Q = np.stack([np.diag([m, 1., 1.]) @ yawm(y) for y in YAWS for m in (1, -1)]) @ np.linalg.inv(z['K']); A = (D['K'][:, None] @ Q[None]).reshape(-1, 3, 3)
    q = np.stack([five(c*T, y*T, L) for y, c in P]); p, s = proj(A[:, None], q[None]); lo = D['box'][dn, :2][:, None, None]; hi = lo+D['box'][dn, 2:][:, None, None]; ok = ((s > 0) & (p >= lo).all(-1) & (p <= hi).all(-1) & (stretch(A[:, None], p, s)[0] >= 1-1e-6)).all(-1) & (D['id'][dn] != r['id'])[:, None]
    ci, pi = np.nonzero(ok); same = D['scene'][dn[ci]] == r['scene']; U = np.stack([border(c*T, y*T, L) for y, c in P]); bz, bc, bm = host_at(H, U); N = len(ci); V = {k: np.full(N, np.nan) for k in ('r90', 'gap', 'bd', 'mr90')}; G = np.ones((N, 3)); kn = np.zeros(N, int)
    for t in range(0, N, 20000):
        e = slice(t, t+20000); j, k = ci[e], pi[e]; lz, col, m = donor_at(dn[j], A[j], U[k]); x = abs(lz-bz[k]); kn[e] = np.isfinite(x).sum(-1); V['r90'][e] = pct(x, .9); G[e] = np.clip(bc[k].mean(1)/np.maximum(col.mean(1), 1), .8, 1.25); V['gap'][e] = abs(col*G[e][:, None]-bc[k]).mean((1, 2))/255
        if m is not None:
            V['bd'][e] = pct(bhat(m, bm[k]), .9); V['mr90'][e] = pct(abs(m[..., 0]-bm[k][..., 0]), .9)
    el = (kn >= .75*NB) & ~same; ms = el & (V['r90'] <= thr); own = np.zeros(N, bool)
    if D['mu'] is not None and ms.any():
        w = np.nonzero(el)[0]; own[w[np.argsort(V['bd'][w], kind='stable')[:ms.sum()]]] = True
    col = V['gap'] <= COL; keep = np.nonzero(((kn >= .75*NB) & (V['r90'] <= max(thr, R90)) | own) & col)[0]; W = np.stack([grid(c*T, y*T, L, T//2, T/4).reshape(-1, 2) for y, c in P]); hz, hc, hm = host_at(H, W); e = np.zeros((2*n, 2*n), bool); e[2:-2, 2:-2] = True; e = e.ravel(); F = {k: np.full(N, np.nan) for k in ('I', 'mI', 'look', 'cov')}

    def inside(c):
        for t in range(0, len(c), 2000):
            v = c[t:t+2000]; j, k = ci[v], pi[v]; lz, cc, m = donor_at(dn[j], A[j], W[k]); F['cov'][v] = np.isfinite(lz).mean(-1); F['I'][v] = pct(abs(lz-hz[k])[:, e], .5); F['look'][v] = abs(cc*G[v][:, None]-hc[k]).mean((1, 2))/255
            if m is not None:
                F['mI'][v] = pct(abs(m[..., 0]-hm[k][..., 0])[:, e], .5)
    inside(keep); cov = F['cov'] >= .8-1e-9; sc, ms, own = V['r90']/R90+V['gap']/COL, ms & col & cov, own & col & cov; so = V['mr90']/R90+V['gap']/COL
    base = dict(h=i, family=r['family'], scene=r['scene'], id=r['id'], n=n); pk = lambda v, arm, k, gain=True: dict(base, arm=arm, k=k, r=int(P[pi[v]][0]), c=int(P[pi[v]][1]), d=int(D['i'][dn[ci[v]]]), did=str(D['id'][dn[ci[v]]]), dscene=str(D['scene'][dn[ci[v]]]), yaw=int(yw[ci[v]]), m=int(mi[ci[v]]), gain=[float(x) for x in G[v]] if gain else [1., 1., 1.], **{a: float(x[v]) for a, x in (*V.items(), *F.items())})

    def two(mask, score):
        """Best candidate of each donor frame, then the best 20 donors, then 2 of them at random."""
        v = np.nonzero(mask)[0]; v = v[np.argsort(score[v], kind='stable')]; v = v[np.sort(np.unique(dn[ci[v]], return_index=True)[1])][:20]; return list(g.permutation(v)[:2])
    a4, a5, a6, a7 = (two(q, s) for q, s in ((ms & (F['I'] <= FULL), sc), (ms & (F['I'] >= FAR), sc), (own & (F['mI'] <= FULL), so), (own & (F['mI'] >= FAR), so))); O = [pk(v, m, k) for m, q in ((4, a4), (5, a5), (6, a6), (7, a7)) for k, v in enumerate(q)]; O += [dict(pk(v, 3, k)) for k, v in enumerate(a5)]
    v = np.nonzero(cov & col & (V['r90'] <= R90) & (F['I'] <= NEAR))[0]; O += [pk(v[np.argmin(F['look'][v])], 2, 0)] if len(v) else []
    f = np.nonzero(~same)[0]; f = g.permutation(f)[:400]; inside(f); f = f[F['cov'][f] >= .8-1e-9]; O += [pk(f[0], 8, 0, False)] if len(f) else []
    y, c = (P[pi[a5[0]]] if a5 else P[0]); O.append(dict(base, arm=1, k=0, r=int(y), c=int(c), d=-1, yaw=0, m=1, gain=[1., 1., 1.]))
    for v in a5:
        x, y = P[pi[v]][1]*T, P[pi[v]][0]*T; M = A[ci[v]] @ np.array([[1/1.41, 0, (x+L/2)*(1-1/1.41)], [0, 1/1.41, (y+L/2)*(1-1/1.41)], [0, 0, 1]])
        if stretch(M, *proj(M, five(x, y, L)))[0].min() >= 1-1e-6:
            O.append(pk(v, 9, 0)); break
    m5 = ms & (F['I'] >= FAR); return sorted(O, key=lambda r: (r['arm'], r['k'])), dict(base, valid=int(N), known=int(el.sum()), matched=int((el & (V['r90'] <= thr)).sum()), colour=int((el & (V['r90'] <= thr) & col).sum()), full=int((ms & (F['I'] <= FULL)).sum()), far=int(m5.sum()), donors5=len(set(dn[ci[m5]])), arms={str(m): sum(o['arm'] == m for o in O) for m in range(1, 10)})


def match(out, name):
    o = f'{out}/{name}'; H = rd(f'{o}/hosts.jsonl')
    def go(thr):
        R, C, t0 = [], [], time.time()
        for f in FAM:
            q = [(i, r, n, thr) for i, r in enumerate(H) if r['family'] == f for n in SIZES]
            if q:
                with mp.Pool(16) as pool:
                    B.update(D=bank(out, f, pool), o=o)
                with mp.Pool(16) as pool:
                    for a, c in pool.imap(search, q):
                        R += a; C.append(dict(c, thr=thr))
            print(f, 'limit', thr, 'share with two arm-5 donors', np.mean([c['arms']['5'] == 2 for c in C if c['family'] == f] or [np.nan]).round(3), 'own output', B['D']['mu'] is not None, round(time.time()-t0), 's', flush=True)
        return R, C, float(np.mean([c['arms']['5'] == 2 for c in C]))
    R, C, s = go(R90)
    if s < .6:
        print('share', s, '< .6: border limit loosened once to', LOOSE, flush=True); wr(f'{o}/counts_tight.jsonl', C); R, C, s = go(LOOSE)
    R.sort(key=lambda r: (r['h'], r['n'], r['arm'], r['k'])); wr(f'{o}/recipes.jsonl', R); wr(f'{o}/counts.jsonl', C); print('DONE pictures', len(R), 'share with two arm-5 donors', s, flush=True)


# ---------------------------------------------------------------- pictures

def harmonic(t, b, l, r):
    """Smooth field on an n x n tile that equals the given values on the four sides just outside it (discrete Laplace equation)."""
    from scipy.fft import dstn, idstn
    n = len(t); f = np.zeros((n, n)); f[0] -= t; f[-1] -= b; f[:, 0] -= l; f[:, -1] -= r; k = 2*np.cos(np.pi*np.arange(1, n+1)/(n+1))-2; return idstn(dstn(f, type=1)/(k[:, None]+k[None]), type=1)


def compose(im, r, rgb, Kd, Kc, poisson=False):
    """The canvas with the tile of recipe r pasted in. rgb, Kd: the donor photo (for arm 1 the host photo itself)."""
    L = r['n']*T; x, y = r['c']*T, r['r']*T; o = im.copy(); h = im[y:y+L, x:x+L].astype(np.float32); A = hom(Kd, r['yaw'], r['m'], Kc, (1.41, x+L/2, y+L/2) if r['arm'] == 9 else None)
    t = warp(rgb, A, x-1, y-1, L+2).astype(np.float32)*np.float32(r['gain']); q = np.clip(t[1:-1, 1:-1], 0, 255)
    if poisson and r['arm'] != 1:        # the repair: every paste gets the smooth field that closes its colour step (Poisson blending with the paste's own gradients)
        e = im[y-1:y+L+1, x-1:x+L+1].astype(np.float32)-t; q = np.clip(q+np.stack([harmonic(e[0, 1:-1, c], e[-1, 1:-1, c], e[1:-1, 0, c], e[1:-1, -1, c]) for c in range(3)], -1), 0, 255)
    if r['arm'] == 3:                    # the host's own tile plus the colour step arm 5 shows at the border (in the repair: the step that is left there), fading over 1.5 tokens
        j, i = np.mgrid[:L, :L]; s = np.stack([j, L-1-j, i, L-1-i]); w = s.argmin(0); jj, ii = np.choose(w, [0*j, 0*j+L-1, j, j]), np.choose(w, [i, i, 0*i, 0*i+L-1]); q = h+(q-h)[jj, ii]*np.clip(1-s.min(0)/(1.5*T), 0, 1)[..., None]
    o[y:y+L, x:x+L] = np.clip(np.round(q), 0, 255); return o


def make(a):
    i, R, H, D, out, o, sub, poisson = a; cv2.setNumThreads(1); z = np.load(f'{o}/h/{i}.npz'); im, Kc = z['rgb'], z['K']; pics, tz, own, ld = [], np.zeros((len(R), 84, 84), np.float32), np.full((len(R), 84, 84), np.nan, np.float32), {}
    for j, r in enumerate(R):
        k = r['d']
        if k not in ld:
            ld[k] = frame(H['p'] if k < 0 else D[k]['p'])
        rgb, d, K = ld[k]; L = r['n']*T; x, y = r['c']*T, r['r']*T; pics.append(compose(im, r, rgb, K, Kc, poisson)); s = L//S
        if r['arm'] == 3:
            tz[j, :s, :s] = z['z'][y//S:(y+L)//S, x//S:(x+L)//S]
        else:
            A = hom(K, r['yaw'], r['m'], Kc, (1.41, x+L/2, y+L/2) if r['arm'] == 9 else None); tz[j, :s, :s] = truth(d, rgb.shape[:2], A, x, y, L); m = belief(out, '', f'd{k}') if r['arm'] in (6, 7) else None
            if m is not None:
                own[j, :s, :s] = donor_map(m[..., 0], rgb.shape[:2], K, D[k]['hw'], A, grid(x, y, L, S, .5))
    save(f'{o}/{sub}pics/{i}.npz', dict(rgb=np.stack(pics), tz=tz, own=own), True); return len(R)


def donor_map(v, hw, K, chw, A, u):
    """Values v (every second pixel of the donor's canvas) at host canvas points u; adds the depth change when v is ln depth. nan outside the donor canvas."""
    b = crop(*hw, K)[0]; p, q = proj(A, u.reshape(-1, 2)); c = np.floor((p-b[:2])/b[2:]*[chw[1], chw[0]]/S).astype(int); ok = (q > 0) & (c >= 0).all(-1) & (c[:, 0] < v.shape[1]) & (c[:, 1] < v.shape[0]); o = np.full(len(c), np.nan); o[ok] = v[c[ok, 1], c[ok, 0]]-np.log(q[ok]); return o.reshape(u.shape[:-1])


def build(out, name, poisson):
    o, sub = f'{out}/{name}', 'poisson_' if poisson else ''; os.makedirs(f'{o}/{sub}pics', exist_ok=True); H, D = rd(f'{o}/hosts.jsonl'), rd(f'{out}/donors.jsonl'); G = collections.defaultdict(list); [G[r['h']].append(r) for r in rd(f'{o}/recipes.jsonl')]; t0 = time.time()
    with mp.Pool(16) as pool:
        print('DONE pictures', sum(pool.imap_unordered(make, [(i, R, H[i], D, out, o, sub, poisson) for i, R in G.items()])), round(time.time()-t0), 's', flush=True)


# ---------------------------------------------------------------- models

class Net:
    def __init__(self, name):
        import torch
        import models
        self.t, self.name, self.m, self.tok = torch, name, models.load(name), None
        if name == 'moge2':
            self.m.m.encoder.register_forward_hook(lambda m, a, o: setattr(self, 'tok', o[0]))

    def __call__(self, ims, tok=False):
        """Depth at every second pixel, no intrinsics given. MoGe-2 sees the picture on its own token grid, so it does no resizing."""
        if self.name != 'moge2':
            return np.stack([self.m.predict(np.ascontiguousarray(i))['depth'][::S, ::S] for i in ims]).astype(np.float32)
        t = self.t; h, w = ims[0].shape[0]//T, ims[0].shape[1]//T; D, K = [], []
        for k in range(0, len(ims), 8):
            x = t.from_numpy(np.stack(ims[k:k+8])).cuda().permute(0, 3, 1, 2).float()/255; d = self.m.m.infer(x, num_tokens=h*w, apply_mask=False, use_fp16=False)['depth'].float().cpu().numpy(); assert self.tok.shape[-2:] == (h, w); D.append(np.where(np.isfinite(d) & (d > 0), d, np.nan)[:, ::S, ::S]); K += list(self.tok.half().cpu().numpy()) if tok else []
        return (np.concatenate(D).astype(np.float32), K) if tok else np.concatenate(D).astype(np.float32)


def base(out, model, name):
    J = [(f'{out}/d/{i}.npz', f'{out}/base/{model}/d{i}.npy', r['hw']) for i, r in enumerate(rd(f'{out}/donors.jsonl'))]+([] if name == '-' else [(f'{out}/{name}/h/{i}.npz', f'{out}/{name}/base/{model}/{i}.npy', r['hw']) for i, r in enumerate(rd(f'{out}/{name}/hosts.jsonl'))]); J = [j for j in J if not os.path.exists(j[1])]
    for p in {os.path.dirname(j[1]) for j in J}:
        os.makedirs(p, exist_ok=True)
    net = Net(model); G = collections.defaultdict(list); [G[tuple(j[2])].append(j) for j in J]; t0 = time.time(); n = 0
    for g in G.values():
        for k in range(0, len(g), 8):
            for j, d in zip(g[k:k+8], net([np.load(j[0])['rgb'] for j in g[k:k+8]])):
                save(j[1], d); n += 1
            if n % 200 < 8:
                print(model, 'untouched', n, len(J), '%.3f s a picture' % ((time.time()-t0)/n), flush=True)
    print('DONE base', model, n, round(time.time()-t0), 's', flush=True)


def ring(n):
    e = np.ones((n, n), bool); e[1:-1, 1:-1] = False; return e


def run(out, name, model, sub):
    o = f'{out}/{name}'; os.makedirs(f'{o}/{sub}pred/{model}', exist_ok=True); G = collections.defaultdict(list); [G[r['h']].append(r) for r in rd(f'{o}/recipes.jsonl')]; net = Net(model); t0 = time.time(); n = 0
    for i, R in G.items():
        p = f'{o}/{sub}pred/{model}/{i}.npz'; J = [j for j, r in enumerate(R) if model == 'moge2' or r['arm'] in OTHERS and r['n'] == 12]
        if os.path.exists(p) or not J:
            continue
        P = np.load(f'{o}/{sub}pics/{i}.npz')['rgb']; ims = [P[j] for j in J]
        if model == 'moge2':
            d, K = net(ims, True); q = {f't{j}': K[a][:, R[j]['r']:R[j]['r']+R[j]['n'], R[j]['c']:R[j]['c']+R[j]['n']][:, ring(R[j]['n'])].T for a, j in enumerate(J) if R[j]['arm'] in (1, 5)}
        else:
            d, q = net(ims), {}
        save(p, dict(j=np.array(J), d=d, **q), True); n += len(J)
        if i % 20 == 0:
            print(model, 'host', i, len(G), 'pictures', n, '%.3f s a picture' % ((time.time()-t0)/n), flush=True)
    print('DONE run', model, n, round(time.time()-t0), 's', flush=True)


# ---------------------------------------------------------------- medians per picture

def med(x):
    x = x[np.isfinite(x)]; return float(np.median(x)) if len(x) >= 30 else np.nan


def measure(a):
    """r = ln(prediction / truth). in = tile, band = 3 tokens around it, out = everything outside the tile; 0 = the untouched host at the same pixels; d = the same surfaces in the untouched donor."""
    i, R, H, D, out, o, sub = a; z = np.load(f'{o}/h/{i}.npz'); lt, Kc = ln(z['z']), z['K']; P = np.load(f'{o}/{sub}pics/{i}.npz'); h, w = lt.shape; muB = belief(out, f'{os.path.basename(o)}/', i); O, cache = [], {}
    for m in MODELS:
        p = f'{o}/{sub}pred/{m}/{i}.npz'
        if not os.path.exists(p):
            continue
        q = np.load(p); l0 = ln(np.load(f'{o}/base/{m}/{i}.npy'))-lt; pred = q['d']
        for a, j in enumerate(q['j']):
            r = R[j]; L, t = r['n']*T, T//S; y, x, s, e = r['r']*t, r['c']*t, r['n']*t, BAND*t; tile = np.zeros((h, w), bool); tile[y:y+s, x:x+s] = True; bd = np.zeros((h, w), bool); bd[max(0, y-e):y+s+e, max(0, x-e):x+s+e] = True; bd &= ~tile; tt = lt.copy()
            if r['arm'] not in (1, 3):
                tt[y:y+s, x:x+s] = ln(P['tz'][j, :s, :s])
            lp = ln(pred[a]); v = lp-tt; g = dict(model=m, j=int(j), rin=med(v[tile]), rband=med(v[bd]), rout=med(v[~tile]), rin0=med(l0[tile]), rband0=med(l0[bd]), rout0=med(l0[~tile]))
            if r['arm'] in (6, 7) and muB is not None:
                g['Gown'] = med(lp[tile]-P['own'][j, :s, :s].ravel())-med((lp-muB[..., 0])[bd])
            if r['arm'] in (2, 4, 5, 6, 7, 8):
                k = r['d']
                if (m, k) not in cache:
                    c = np.load(f'{out}/d/{k}.npz'); cache[m, k] = ln(np.load(f'{out}/base/{m}/d{k}.npy'))-ln(c['z'])
                if ('K', k) not in cache:
                    c = np.load(D[k]['p']); cache['K', k] = c['K'].astype(np.float64), c['rgb'].shape[:2]
                Kd, hw = cache['K', k]; A = hom(Kd, r['yaw'], r['m'], Kc); yy, xx = np.mgrid[:h, :w]; u = np.stack([xx*S+.5, yy*S+.5], -1); f = donor_map(cache[m, k], hw, Kd, D[k]['hw'], A, u)+np.log(proj(A, u.reshape(-1, 2))[1]).reshape(h, w); g.update(rind=med(f[tile]), rbandd=med(f[bd]))
            if m == 'moge2':
                q9 = np.nanpercentile(tt[tile], [10, 90]) if np.isfinite(tt[tile]).any() else [np.nan]*2; g.update(step=med(tt[tile])-med(tt[bd]), bdepth=med(tt[bd]), hdepth=med(lt), relief=float(q9[1]-q9[0]), row=(r['r']+r['n']/2)*t/h, fratio=float(np.log(Kc[0, 0]/cache['K', r['d']][0][0, 0])) if ('K', r['d']) in cache else np.nan)
            O.append({**{k: r[k] for k in ('h', 'family', 'scene', 'n', 'arm', 'k', 'yaw', 'm', 'd') if k in r}, **{k: r.get(k, np.nan) for k in ('r90', 'gap', 'I', 'mr90', 'mI', 'look')}, **g})
    return O


def rows(out, name, sub):
    o = f'{out}/{name}'; H, D = rd(f'{o}/hosts.jsonl'), rd(f'{out}/donors.jsonl'); G = collections.defaultdict(list); [G[r['h']].append(r) for r in rd(f'{o}/recipes.jsonl')]
    with mp.Pool(16) as pool:
        R = [r for q in pool.imap(measure, [(i, R, H[i], D, out, o, sub) for i, R in G.items()]) for r in q]
    wr(f'{o}/{sub}rows.jsonl', R); print('DONE rows', len(R), flush=True)


# ---------------------------------------------------------------- marks

def weights(R):
    """Average within site, sites equal within family, families equal."""
    n = collections.Counter((r['family'], r['scene']) for r in R); s = collections.Counter(f for f, _ in n); return np.array([1/(len(s)*s[r['family']]*n[r['family'], r['scene']]) for r in R])


def draws(R, n=2000, seed=0):
    """Site-bootstrap weights, one row per draw: sites resampled within families."""
    g = np.random.default_rng(seed); w = weights(R); S_ = sorted({(r['family'], r['scene']) for r in R}); at = {s: i for i, s in enumerate(S_)}; F = np.array([f for f, _ in S_]); M = np.zeros((n, len(S_)))
    for f in sorted(set(F)):
        i = np.nonzero(F == f)[0]; M[:, i] = g.multinomial(len(i), np.full(len(i), 1/len(i)), size=n)
    return M[:, [at[r['family'], r['scene']] for r in R]]*w


ci = lambda p, b: [round(float(p), 4)]+[round(float(v), 4) for v in np.nanpercentile(b, [2.5, 97.5])]


def mean(R, v):
    """Weighted mean with a 95% site-bootstrap interval; rows with nan are left out."""
    v = np.asarray(v, float); k = np.isfinite(v); R, v = [r for r, a in zip(R, k) if a], v[k]
    if not len(v):
        return [np.nan]*3
    w = weights(R); W = draws(R); return ci((w*v).sum()/w.sum(), W @ v/W.sum(1))


def ranks(R, a, b, n=2000):
    """Mean over families of the rank correlation within a family; a, b are lists of paired columns, averaged over the pairs."""
    from scipy.stats import rankdata
    F = collections.defaultdict(lambda: collections.defaultdict(list)); [F[r['family']][r['scene']].append(i) for i, r in enumerate(R)]; X = [np.asarray(x, float) for x in (*a, *b)]; g = np.random.default_rng(0)
    def one(I):
        return np.mean([np.corrcoef(rankdata(X[k][I]), rankdata(X[k+len(a)][I]))[0, 1] for k in range(len(a))])
    p = {f: one(np.concatenate(list(s.values())).astype(int)) for f, s in F.items() if sum(map(len, s.values())) >= 8}; q = np.zeros(n)
    for t in range(n):
        q[t] = np.nanmean([one(np.concatenate([v[i] for i in g.integers(len(v), size=len(v))]).astype(int)) for f in p for v in [list(F[f].values())]])
    return ci(np.mean(list(p.values())), q), {f: round(float(v), 3) for f, v in p.items()}


def unstep(y, s):
    """y without a cubic fit on the true step s. Amendment 1: steps flattened alike by every model are no shared failure."""
    y, s = np.asarray(y, float), np.asarray(s, float); return y-np.polyval(np.polyfit(s, y, 3), s)


def fold(r):
    return int(sha(f"fold:{r['family']}:{r['scene']}")[:8], 16) % 5


def trees(R, X, y):
    """Held-out R2 of boosted trees, five folds by host site."""
    from sklearn.ensemble import GradientBoostingRegressor
    k = np.array([fold(r) for r in R]); w = weights(R)*len(R); p = np.zeros(len(y))
    for f in range(5):
        p[k == f] = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=.05, random_state=0).fit(X[k != f], y[k != f], w[k != f]).predict(X[k == f])
    return float(1-(w*(y-p)**2).sum()/(w*(y-(w*y).sum()/w.sum())**2).sum()), p


def travel(R):
    """tile error in the swap = a_A x its error in the donor photo + a_B x the host's error + one constant per family."""
    f = sorted({r['family'] for r in R}); X = np.array([[r['rind'], r['rout0']]+[float(r['family'] == g) for g in f] for r in R]); y = np.array([r['rin'] for r in R]); k = np.isfinite(X).all(1) & np.isfinite(y); R, X, y = [r for r, a in zip(R, k) if a], X[k], y[k]
    s = lambda w: np.linalg.lstsq(X*np.sqrt(w)[:, None], y*np.sqrt(w), rcond=None)[0][:2]; p, b = s(weights(R)), np.array([s(w) for w in draws(R)]); return dict(a_A=ci(p[0], b[:, 0]), a_B=ci(p[1], b[:, 1]), n=len(R))


def corr(R, a, b):
    """Correlation within family, families equal, sites equal."""
    a, b = np.array([r[a] for r in R], float), np.array([r[b] for r in R], float); k = np.isfinite(a) & np.isfinite(b); R, a, b = [r for r, q in zip(R, k) if q], a[k], b[k]; F = np.array([r['family'] for r in R])
    def one(w):
        o = []
        for f in sorted(set(F)):
            i = F == f; v = w[i]/w[i].sum(); x, y = a[i]-(v*a[i]).sum(), b[i]-(v*b[i]).sum(); o.append((v*x*y).sum()/np.sqrt((v*x*x).sum()*(v*y*y).sum()+1e-30))
        return o
    p = one(weights(R)); return ci(np.mean(p), [np.mean(one(w)) for w in draws(R)]), {f: round(float(v), 3) for f, v in zip(sorted(set(F)), p)}


def probe(o, sub):
    """How well a linear probe on MoGe-2's border tokens tells arm 5 from arm 1 (five folds by host)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    X, y, h, pic = [], [], [], []; G = collections.defaultdict(list); [G[r['h']].append(r) for r in rd(f'{o}/recipes.jsonl')]
    for i, R in G.items():
        q = np.load(f'{o}/{sub}pred/moge2/{i}.npz')
        for j, r in enumerate(R):
            if r['arm'] == 1 or r['arm'] == 5 and r['k'] == 0:
                t = q[f't{j}'].astype(np.float32); X.append(t); y += [r['arm'] == 5]*len(t); h += [i % 5]*len(t); pic += [i*1000+j]*len(t)
    X, y, h, pic = np.concatenate(X), np.array(y), np.array(h), np.array(pic); p = np.zeros(len(y))
    for f in range(5):
        s = StandardScaler().fit(X[h != f]); p[h == f] = LogisticRegression(C=1e-3, max_iter=300).fit(s.transform(X[h != f]), y[h != f]).decision_function(s.transform(X[h == f]))
    u, k = np.unique(pic, return_inverse=True); return dict(auc_token=float(roc_auc_score(y, p)), auc_picture=float(roc_auc_score(np.bincount(k, y) > 0, np.bincount(k, p)/np.bincount(k))), tokens=len(y), pictures=len(u))


def main_marks(o, R, at, m4, m5, m8, fam, pos):
    """Q1, Q2, Q3, full against border, travel: everything that rests on arm 5."""
    Q = lambda m, a: [r for r in R if r['model'] == m and r['arm'] == a]
    f5 = {f: mean(q, [r['X'] for r in q]) for f in fam for q in [[r for r in m5 if r['family'] == f]]}; x5 = mean(m5, [r['X'] for r in m5]); o['Q1'] = dict(X=x5, family=f5, families_passing=sum(pos(c, .03) for c in f5.values()), n=int(np.isfinite([r['X'] for r in m5]).sum())); o['Q1']['pass'] = pos(x5, .03) and o['Q1']['families_passing'] >= 3
    tri = ['moge2', 'unidepth_v2', 'unik3d']; q = [r for r in m5 if r['n'] == 12 and all(np.isfinite(at.get((m, r['h'], 12, 5, r['k']), {}).get('dG', np.nan)) for m in tri) and np.isfinite(r['step'])]
    if len(q) >= 20:
        E = {m: [at[m, r['h'], 12, 5, r['k']]['dG'] for r in q] for m in tri}; P = [(0, 1), (0, 2), (1, 2)]; al = lambda E: ranks(q, [E[tri[a]] for a, _ in P], [E[tri[b]] for _, b in P]); c, by = al(E); c2, by2 = al({m: unstep(E[m], [r['step'] for r in q]) for m in tri}); u, v = pos(c, .30), pos(c2, .15)
        o['Q2'] = dict(mean_rank_corr=c, family=by, pairs={f'{tri[a]}/{tri[b]}': ranks(q, [E[tri[a]]], [E[tri[b]]], 200)[0] for a, b in P}, after_step_fit=c2, family_after_step_fit=by2, n=len(q), raw_pass=u, after_fit_pass=v, finding='shared failure' if u and v else 'models flatten depth steps' if u else 'no shared failure shown'); o['Q2']['pass'] = u and v
    K = ['step', 'astep', 'n', 'bdepth', 'hdepth', 'row', 'relief', 'fratio', 'yaw', 'gap', 'r90']; q = [dict(r, astep=abs(r['step'])) for r in m5 if np.isfinite(r['dG'])]; X = np.array([[r[k] for k in K] for r in q], float); k = np.isfinite(X).all(1); q, X = [r for r, a in zip(q, k) if a], X[k]; y = np.array([r['dG'] for r in q]); a, b = trees(q, X, y)[0], trees(q, X[:, :1], y)[0]
    o['Q3'] = {'R2_all': a, 'R2_true_step_only': b, 'n': len(q), 'pass': bool(a >= .10 and a-b >= .05)}
    x4 = mean(m4, [r['X'] for r in m4]); o['full_against_border'] = dict(X_arm4=x4, X_arm5=x5, owner_confirmed=bool(x5[0] > 0 and x4[0] <= x5[0]/2))
    o['travel'] = travel(m5); t = o['travel']; t['with_content'] = pos(t['a_A'], .30); t['context_decides'] = bool(t['a_A'][0] <= .10); o['travel_other_arms'] = {a: travel(q) for a, q in ((4, m4), (8, m8)) if len(q) > 20}


def marks(R, C=None):
    """All marks of K1 from the per-picture rows and the match counts. If the validity rule fails, no mark and no verdict is given; the numbers stay. With fewer than 30 pictures in arm 5 its marks are not computed."""
    for r in R:
        r['G'], r['shift'] = r['rin']-r['rband'], r['rout']-r['rout0']; r['Gd'] = r.get('rind', np.nan)-r.get('rbandd', np.nan)
    at = {(r['model'], r['h'], r['n'], r['arm'], r['k']): r for r in R}; Q = lambda m, a: [r for r in R if r['model'] == m and r['arm'] == a]; o = {}; pos = lambda c, lo: bool(c[0] >= lo and c[1] > 0)
    for r in R:
        if r['arm'] in (4, 5):
            s = at.get((r['model'], r['h'], r['n'], 3, r['k'])); r['G3'] = s['G'] if s else np.nan; r['X'] = abs(r['G'])-max(abs(r['G3']), abs(r['Gd'])) if np.isfinite([r['G3'], r['Gd'], r['G']]).all() else np.nan; r['dG'] = r['G']-r['G3']
    md = lambda a: float(np.nanmedian([abs(r['shift']) for r in Q('moge2', a)] or [np.nan])); m5, m3, m4, m7, m8 = (Q('moge2', a) for a in (5, 3, 4, 7, 8)); fam = sorted({r['family'] for r in R})
    g3, g5 = mean(m3, [abs(r['G']) for r in m3]), mean(m5, [abs(r['G']) for r in m5]); two = float(np.mean([c['arms']['5'] == 2 for c in C])) if C else None
    o['valid'] = dict(arm1_shift=md(1), arm2_shift=md(2), two_donors=two, G_arm3=g3, G_arm5=g5, seams_dominate=bool(g3[0] > g5[0])); v = o['valid']
    v['fails'] = [t for t, ok in (('arm 1 moves the host by more than .003', v['arm1_shift'] <= .003), ('arm 2 moves the host by more than .01', v['arm2_shift'] <= .01), ('two arm-5 donors in fewer than 60% (or not counted)', (two or 0) >= .6), ('arm 3 has the larger |G| (or was not measured)', g3[0] <= g5[0]), ('fewer than 30 arm-5 pictures', len(m5) >= 30)) if not ok]; v['pass'] = not v['fails']
    if len(m5) >= 30:
        main_marks(o, R, at, m4, m5, m8, fam, pos)
    if sum(np.isfinite(r.get('Gown', np.nan)) for r in m7) >= 30:
        q = [r for r in m7 if np.isfinite(r.get('Gown', np.nan)) and np.isfinite(r['G'])]; s, w = mean(m7, [float(r['r90'] > .08) for r in m7]), weights(q); hid = 1-(w*[abs(r['Gown']) for r in q]).sum()/(w*[abs(r['G']) for r in q]).sum(); o['measured_against_own'] = dict(share_r90_over_08=s, hidden=float(hid), use_own=bool(s[0] <= .10 and hid <= .20), n=len(q))
    c, by = corr(m8, 'rin', 'rout0'); o['X1.7'] = dict(corr=c, family=by, kill=bool(c[0] < .30)); q1, sc = o.get('Q1', {}).get('pass'), o.get('travel', {}).get('with_content'); no = 'open: arm 5 not measured'
    o['verdict'] = dict(valid=v['pass'], dense_gap_loss=no if q1 is None else 'alive' if q1 else 'killed', scale_only=no if sc is None else 'may run' if sc else 'no support', X1_1=no if q1 is None else 'alive' if q1 or sc else 'killed', X1_2_first_three=no if q1 is None else bool(q1 and o.get('Q2', {}).get('pass') and o['Q3']['pass']),
                        X1_3='open: arm 7 not measured' if 'measured_against_own' not in o else 'alive' if o['measured_against_own']['use_own'] else 'killed', X1_7='open: arm 8 not measured' if not np.isfinite(c[0]) else 'killed' if o['X1.7']['kill'] else 'alive')
    if not v['pass']:
        o['verdict'] = dict(dict.fromkeys(o['verdict'], 'not valid'), valid=False); [q.update(dict.fromkeys(q.keys() & DECIDE)) for k, q in o.items() if k not in ('valid', 'verdict')]
    m9 = [(r, at[k]) for r in Q('moge2', 9) for k in [('moge2', r['h'], r['n'], 5, k) for k in (0, 1)] if k in at and at[k]['d'] == r['d']]
    o['reported'] = dict(abs_G={m: {a: mean(q, [abs(r['G']) for r in q]) for a in range(1, 10) for q in [Q(m, a)] if q} for m in MODELS if any(r['model'] == m for r in R)}, abs_shift={a: mean(q, [abs(r['shift']) for r in q]) for a in range(1, 10) for q in [Q('moge2', a)] if q}, X_by_size={n: mean(q, [r['X'] for r in q]) for n in SIZES for q in [[r for r in m5 if r['n'] == n]] if q}, X_by_model={m: mean(q, [r['X'] for r in q]) for m in MODELS for q in [[r for r in Q(m, 5) if r['n'] == 12]] if q},
                         wrong_size_tile_change=mean([r for r, _ in m9], [r['rin']-s['rin'] for r, s in m9]), wrong_size_expected=-math.log(1.41))
    return o


def check(out, name):
    """Pilot numbers: how often each filter lets a candidate through, and the two validity marks that need no scored arm."""
    o = f'{out}/{name}'; C = rd(f'{o}/counts.jsonl')
    for f in FAM:
        for n in SIZES:
            q = [c for c in C if c['family'] == f and c['n'] == n]
            if q:
                print(f, n, 'hosts', len(q), 'median candidates', {k: int(np.median([c[k] for c in q])) for k in ('valid', 'known', 'matched', 'colour', 'full', 'far', 'donors5')}, 'limit', q[0]['thr'], 'mean pictures per arm', {a: round(float(np.mean([c['arms'][a] for c in q])), 2) for a in q[0]['arms']}, 'two arm-5 donors', round(float(np.mean([c['arms']['5'] == 2 for c in q])), 2))
    print('all: two arm-5 donors', np.mean([c['arms']['5'] == 2 for c in C]).round(3)); p = f'{o}/rows.jsonl'
    if os.path.exists(p):
        R = [r for r in rd(p) if r['arm'] in (1, 2)]
        for m in MODELS:
            for a in (1, 2):
                x = np.array([[abs(r['rout']-r['rout0']), abs(r['rin']-r['rin0'])] for r in R if r['model'] == m and r['arm'] == a])
                if len(x):
                    print(m, 'arm', a, 'n', len(x), 'median |host shift| %.5f' % np.nanmedian(x[:, 0]), '90th %.5f' % np.nanpercentile(x[:, 0], 90), '| median |tile shift| %.5f' % np.nanmedian(x[:, 1]) if a == 1 else '')
    H = rd(f'{o}/hosts.jsonl'); D = rd(f'{out}/donors.jsonl'); E = collections.defaultdict(list); G = collections.defaultdict(list); [G[r['h']].append(r) for r in rd(f'{o}/recipes.jsonl')]
    for i, R in G.items():
        z, P = np.load(f'{o}/h/{i}.npz'), np.load(f'{o}/pics/{i}.npz')
        for j, r in enumerate(R):
            L = r['n']*T; x, y, s = r['c']*T, r['r']*T, L//S; out_same = P['rgb'][j].copy(); out_same[y:y+L, x:x+L] = z['rgb'][y:y+L, x:x+L]; assert (out_same == z['rgb']).all()
            if r['arm'] == 1:
                a, b = P['rgb'][j][y:y+L, x:x+L].astype(np.float32), z['rgb'][y:y+L, x:x+L].astype(np.float32); d = offset(a, b); q = P['tz'][j, :s, :s], z['z'][y//S:(y+L)//S, x//S:(x+L)//S]; k = (q[0] > 0) & (q[1] > 0); E['re-paste: mean colour difference /255'].append(abs(a-b).mean()); E['re-paste: offset in pixels'].append(math.hypot(*d)); E['re-paste: signed x offset'].append(d[0]); E['re-paste: signed y offset'].append(d[1]); E['re-paste: share of pixels with ln depth off by > .001'].append((abs(np.log(q[0][k]/q[1][k])) > .001).mean()); E['re-paste: known depth differs'].append(((q[0] > 0) != (q[1] > 0)).mean())
            elif r['arm'] in (2, 4, 5):          # the depth of the built picture against the matcher's number, by an independent path
                q = P['tz'][j, :s, :s], z['z'][y//S:(y+L)//S, x//S:(x+L)//S]; e = T//S; a, b = q[0][e:-e, e:-e], q[1][e:-e, e:-e]; k = (a > 0) & (b > 0); E[f"arm {r['arm']}: |inside gap in the built truth - in the matcher|"].append(abs(np.median(abs(np.log(a[k]/b[k])))-r['I']))
    for k, v in E.items():
        print(k, 'n', len(v), 'median %.5f' % np.median(v), 'mean %.5f' % np.mean(v), 'worst %.5f' % np.max(np.abs(v)))


def sheet(out, name, path, hosts, sub=''):
    """Per host and size: a row of picture crops (tile plus margin, ticks at the tile's corners) for arms 0 to 9 above the true depth of the same crops."""
    o = f'{out}/{name}'; G = collections.defaultdict(list); [G[r['h']].append(r) for r in rd(f'{o}/recipes.jsonl')]; rows_, C = [], 230
    for i in hosts:
        z, P = np.load(f'{o}/h/{i}.npz'), np.load(f'{o}/{sub}pics/{i}.npz')
        for n in SIZES:
            R = [(j, r) for j, r in enumerate(G[i]) if r['n'] == n]; m, L = {6: 56, 12: 28}[n], n*T; up, dn = [], []
            for j, r in [(None, dict(next(r for _, r in R if r['arm'] == 1), arm=0))]+R:
                x, y = r['c']*T, r['r']*T; im = (z['rgb'] if j is None else P['rgb'][j]).copy(); t = z['z'].copy(); s = L//S
                if j is not None and r['arm'] not in (1, 3):
                    t[y//S:(y+L)//S, x//S:(x+L)//S] = P['tz'][j, :s, :s]
                t = cv2.resize(t, None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST); ref = ln(z['z'][max(0, (y-m)//S):(y+L+m)//S, max(0, (x-m)//S):(x+L+m)//S]); c = np.nanmedian(ref) if np.isfinite(ref).any() else 0; v = np.clip((ln(t)-c+.7)/1.4, 0, 1); dv = cv2.applyColorMap((np.nan_to_num(v)*255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1].copy(); dv[~(t > 0)] = 0; pad = lambda a: cv2.copyMakeBorder(a, m, m, m, m, cv2.BORDER_CONSTANT, value=(90, 90, 90))[y:y+L+2*m, x:x+L+2*m].copy(); a, b = pad(im), pad(dv)
                for q in (a, b):
                    for px in (m, m+L):
                        q[m-10:m-3, px-1:px+1] = q[m+L+3:m+L+10, px-1:px+1] = (255, 0, 255); q[px-1:px+1, m-10:m-3] = q[px-1:px+1, m+L+3:m+L+10] = (255, 0, 255)
                a, b = (cv2.resize(q, (C, C), interpolation=cv2.INTER_AREA if q.shape[0] > C else cv2.INTER_NEAREST) for q in (a, b)); cv2.putText(a, f"{r['arm']}{'ab'[r['k']]}" + (f" y{r['yaw']}{'m' if r['m'] < 0 else ''} I{r.get('I', 0):.2f}" if r['arm'] not in (0, 1, 3) else ''), (4, 16), 0, .45, (255, 255, 0), 1, cv2.LINE_AA); up.append(a); dn.append(b)
            k = 15; f = np.zeros((C, C, 3), np.uint8); up += [f]*(k-len(up)); dn += [f]*(k-len(dn)); cv2.putText(up[-1], f'host {i}', (4, 220), 0, .5, (255, 255, 255), 1) if len(R) < 14 else None; rows_ += [np.concatenate(up[:k], 1), np.concatenate(dn[:k], 1), np.full((8, C*k, 3), 255, np.uint8)]
    cv2.imwrite(path, np.concatenate(rows_)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88]); print(path, flush=True)


# ---------------------------------------------------------------- self test

def scene(g, amp=60):
    """A made-up room: walls and boxes with smooth 3D colour patterns. Returns a renderer (K, camera-to-world Q, size, mirror) -> picture and depth, exact at every pixel."""
    X, far = g.uniform(1.8, 2.4), g.uniform(4.4, 4.6); boxes = [(np.array([-X, -1.3, 0.]), np.array([X, 1.3, far]))]
    for lo, hi in ((.2, .3), (.2, .3), (.42, .55), (.42, .55)):                 # they hang in the air, so that a tile can hold one whole
        c, q = np.array([g.uniform(-1.3, 1.3), g.uniform(-.5, .5), g.uniform(2.6, 3.6)]), np.array([g.uniform(lo, hi), g.uniform(lo, hi), .1]); boxes.append((c-q, c+q))
    ph = g.uniform(0, 6, (5, 3)); fr = g.uniform(3, 14, (5, 3, 3)); tint = g.uniform(110, 145, 3)

    def render(K, Q, hw, m=1, ss=3):
        h, w = hw; x, y = np.meshgrid((np.arange(w*ss)+.5)/ss, (np.arange(h*ss)+.5)/ss); r = np.stack([x, y, 0*x+1], -1) @ np.linalg.inv(K).T; v = r @ Q.T*[m, 1, 1]; v = np.where(abs(v) < 1e-9, 1e-9, v); best = np.full(x.shape, np.inf); im = np.zeros(x.shape+(3,))
        for k, (a, b) in enumerate(boxes):
            t0, t1 = np.minimum(a/v, b/v).max(-1), np.maximum(a/v, b/v).min(-1); t = t1 if k == 0 else np.where((t1 > t0) & (t0 > 0), t0, np.inf); u = t < best; best = np.where(u, t, best); p = v[u]*t[u][:, None]; im[u] = tint*(.9+.05*k)+amp*np.sin(p @ fr[k]+ph[k])
        z = best.reshape(h, ss, w, ss)[:, ss//2, :, ss//2]; return np.clip(im.reshape(h, ss, w, ss, 3).mean((1, 3)), 0, 255).round().astype(np.uint8), z.astype(np.float32)          # r has z = 1, so t is the axial depth
    return render


def offset(a, b):
    """Shift (x, y) of picture a against b in pixels, by least squares on b's gradients."""
    a, b = a.mean(-1), b.mean(-1); gy, gx = np.gradient(b); J, r = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)], 1), (a-b).ravel(); k = abs(r) < 10; return np.linalg.lstsq(J[k], r[k], rcond=None)[0][:2]


def test_geometry():
    """The pasted tile and its true depth against a direct rendering from the turned (and mirrored) camera. The same numbers for three wrong versions show that the test can fail."""
    g = np.random.default_rng(3); E, W = [], []
    for t in range(12):
        R = scene(g); K = np.array([[g.uniform(700, 900), 0, 400+g.uniform(-25, 25)], [0, g.uniform(700, 900), 300+g.uniform(-25, 25)], [0, 0, 1.]]); rgb, d = R(K, np.eye(3), (600, 800)); f = g.uniform(300, 450); Kc = np.array([[f, 0, 280+g.uniform(-4, 4)], [0, f*g.uniform(.99, 1.01), 210], [0, 0, 1.]])
        yaw, m, n = int(g.choice(YAWS)), int(g.choice([1, -1])), int(g.choice(SIZES)); A = hom(K, yaw, m, Kc); L = n*T; C = [(x, y) for x in range(28, 560-L-27, T) for y in range(28, 420-L-27, T) for p, s in [proj(A, five(x, y, L))] if (p > 1).all() and (p < [799, 599]).all() and stretch(A, p, s)[0].min() >= 1]
        if not C:
            continue
        x, y = C[g.integers(len(C))]; want, wz = R(Kc, yawm(yaw), (420, 560), m, 5); b, wz = want[y:y+L, x:x+L].astype(np.float32), wz[y:y+L:S, x:x+L:S]; half = np.array([[1, 0, .5], [0, 1, .5], [0, 0, 1]]); dd = d if t % 2 else d[::2, ::2]
        for o, a, z in ((E, A, 1), (W, A @ half, 1), (W, hom(K, -yaw, m, Kc), 1), (W, A, None)):
            q = warp(rgb, a, x, y, L).astype(np.float32); u = truth(dd, (600, 800), a, x, y, L); u = u if z else u*proj(a, grid(x, y, L, S, .5).reshape(-1, 2))[1].reshape(u.shape); e = abs(np.log(np.maximum(u, 1e-3)/wz)); o.append((abs(q-b).mean(), np.hypot(*offset(q, b)), np.median(e), np.mean(e > .02), abs(yaw)))
    E, W = np.array(E), np.array(W).reshape(-1, 3, 5); p = lambda v: ' '.join('%.4f' % x for x in v); print('geometry, tiles', len(E), '| mean colour difference /255, offset px, median ln depth error, share over .02 (edges): worst', p(E[:, :4].max(0)), 'median', p(np.median(E[:, :4], 0))); y = E[:, 4] >= 10
    print('  wrong on purpose (medians): half a pixel off', p(np.median(W[:, 0], 0)[:4]), '| turned the wrong way', p(np.median(W[y, 1], 0)[:4]), '| depth not corrected for the turn', p(np.median(W[y, 2], 0)[:4])); assert len(E) >= 8 and E[:, 0].max() < 1.5 and np.median(E[:, 1]) < .05 and E[:, 1].max() < .2 and E[:, 2].max() < .003 and E[:, 3].max() < .06 and np.median(W[:, 0, 1]) > .3 and np.median(W[y, 1, 0]) > 5 and np.median(W[y, 2, 2]) > .005
    # worked numbers: the object of rule 2's example keeps its size under rule 1; a half-pixel slip would be seen
    A = hom(np.diag([1600, 1600, 1.]), 0, 1, np.diag([480, 480, 1.])); p, q = proj(A, np.array([[0, 0], [0, 120.]])); assert abs(p[1, 1]-p[0, 1]-400) < 1e-9 and np.allclose(q, 1); a = hom(np.diag([800, 800, 1.]), 10, 1, np.diag([400, 400, 1.])); p, q = proj(a, np.zeros((1, 2))); u = np.array([p[0, 0]/800, 0, 1]); assert abs(1/q[0]-(yawm(10).T @ u)[2]) < 1e-12; print('rule 1 numbers ok: 400 px at focal 1600 become 120 px at focal 480; depth factor equals the turned ray')


def world(d, sites=20, per=3):
    """A made-up training tree with the real layout, eight native target lists included."""
    g = np.random.default_rng(1)
    for k in NATIVE:
        os.makedirs(f'{d}/src/{k}', exist_ok=True); os.makedirs(f'{d}/c1/{k}', exist_ok=True); f = next((f for f, v in FAM.items() if v[0] == k), 'x'+k); I, J = [], []
        for s in range(sites):
            for q in range(per if not f.startswith('x') else 1):
                i = f'{"indoor" if k == "pi" else k}_{s}/{q}'; n = i.replace('/', '__')+'.npz'
                if not f.startswith('x'):
                    fo = g.uniform(560, 640); K = np.array([[fo, 0, 400], [0, fo, 300], [0, 0, 1.]]); rgb, z = scene(g, 15)(K, np.eye(3), (600, 800), 1, 1); z[g.random(z.shape) < .02] = 0; np.savez(f'{d}/src/{k}/{n}', rgb=rgb, depth=z, K=K.astype(np.float32))
                I.append(dict(id=i, family=f, scene=f'{k}_{s}', npz=n)); J += [dict(id=i, v=v, img='none.jpg', hw=[420, 560], family=f, scene=f'{k}_{s}', e=.1, al=.05 if (s, q) != (1, 1) else .5) for v in (0, 1)]
        wr(f'{d}/src/{k}/index.jsonl', I); wr(f'{d}/c1/{k}/index.jsonl', J)


def test_seam(out, G):
    """Arm 3, plain and repaired: arm 5's colours on the tile's outermost pixels, the host's own colours beyond 1.5 tokens."""
    for sub in ('', 'poisson_'):
        E, I = [], []
        for i, q in G.items():
            P, z = np.load(f'{out}/main/{sub}pics/{i}.npz')['rgb'], np.load(f'{out}/main/h/{i}.npz')['rgb']; five_ = {(r['n'], r['k']): j for j, r in enumerate(q) if r['arm'] == 5}
            for j, r in enumerate(q):
                if r['arm'] == 3:
                    L, x, y = r['n']*T, r['c']*T, r['r']*T; a, b, c = (p[y:y+L, x:x+L].astype(int) for p in (P[j], P[five_[r['n'], r['k']]], z)); E.append(abs(a-b)[ring(L)].max()); I.append(abs(a-c)[21:-21, 21:-21].mean())
        print('seam control', sub or 'plain', 'tiles', len(E), '| largest gap to arm 5 on the outermost pixels', max(E), '| change of the inner part /255: median %.2f worst %.2f' % (np.median(I), max(I))); assert E and max(E) <= 1 and max(I) == 0


def test_pipeline(d):
    """Whole path on the made-up tree. The stand-in models know the truth and add errors we choose; the medians must give these errors back."""
    global NDON
    t0 = time.time(); keep, NDON = NDON, 45; world(d); out = f'{d}/out'; pick(d, out, 'main', 0, 6); NDON = keep; D, H = rd(f'{out}/donors.jsonl'), rd(f'{out}/main/hosts.jsonl'); print('made-up tree', round(time.time()-t0), 's')
    R = c1.load(','.join(f'{d}/c1/{k}' for k in NATIVE)); role = {(r['g'], r['scene']): r['role'] for r in R}; assert all(role[c1.fam(r)[0], r['scene']] == 'train' for r in D+H) and not any(r['id'].endswith('_1/1') for r in D+H); eh, ed = {}, {}
    def pred(z, e, u):
        return np.where(z > 0, z, 3)*np.exp(e+.002*np.sin(np.arange(z.size)*.7+u)).reshape(z.shape).astype(np.float32)
    for u, m in enumerate(MODELS):
        for q in (f'{out}/base/{m}', f'{out}/main/base/{m}'):
            os.makedirs(q, exist_ok=True)
        for i, r in enumerate(D):
            ed[m, i] = rng('d', r['id']).normal(0, .10); save(f'{out}/base/{m}/d{i}.npy', pred(np.load(f'{out}/d/{i}.npz')['z'], np.full(1, ed[m, i]), u))
        for i, r in enumerate(H):
            eh[m, i] = rng('h', r['id']).normal(0, .10); save(f'{out}/main/base/{m}/{i}.npy', pred(np.load(f'{out}/main/h/{i}.npz')['z'], np.full(1, eh[m, i]), u))
    match(out, 'main'); build(out, 'main', False); build(out, 'main', True); C = rd(f'{out}/main/recipes.jsonl'); G = collections.defaultdict(list); [G[r['h']].append(r) for r in C]; n5 = collections.Counter(r['arm'] for r in C); print('arms', dict(n5), round(time.time()-t0), 's'); assert min(n5[a] for a in range(1, 10)) >= 5, 'every arm must be found in rooms where objects hang free in front of a wall'
    for r in C:
        assert r['arm'] in (1, 2) or r['dscene'] != r['scene']; assert r['r'] >= 2 and r['c'] >= 2 and r['r']+r['n']+2 <= H[r['h']]['hw'][0]//T and r['c']+r['n']+2 <= H[r['h']]['hw'][1]//T; assert r['arm'] not in (4, 5) or r['gap'] <= COL and r['r90'] <= LOOSE and (r['I'] >= FAR if r['arm'] == 5 else r['I'] <= FULL)
    test_seam(out, G)
    for m in MODELS:
        os.makedirs(f'{out}/main/pred/{m}', exist_ok=True)
        for i, q in G.items():
            z, P = np.load(f'{out}/main/h/{i}.npz')['z'], np.load(f'{out}/main/pics/{i}.npz'); J = [j for j, r in enumerate(q) if m == 'moge2' or r['arm'] in OTHERS and r['n'] == 12]; o = []
            for j in J:
                r = q[j]; y, x, s = r['r']*7, r['c']*7, r['n']*7; t = z.copy(); t[y:y+s, x:x+s] = P['tz'][j, :s, :s]; e = np.full(z.shape, eh[m, i]+.01); e[y:y+s, x:x+s] = .5*ed[m, r['d']]+.3*eh[m, i]+.05 if r['d'] >= 0 and r['arm'] != 3 else eh[m, i]+.01; o.append(pred(t, e.ravel(), 0))
            save(f'{out}/main/pred/{m}/{i}.npz', dict(j=np.array(J), d=np.stack(o), **{f't{j}': np.zeros((ring(q[j]['n']).sum(), 4), np.float16) for j in J}), True)
    rows(out, 'main', ''); R = rd(f'{out}/main/rows.jsonl'); w = 0
    for r in R:
        m, i = r['model'], r['h']; own = r['arm'] in (1, 3); a = eh[m, i]+.01 if own else .5*ed[m, r['d']]+.3*eh[m, i]+.05; w = max(w, abs(r['rin']-a), abs(r['rout']-eh[m, i]-.01), abs(r['rband']-eh[m, i]-.01), abs(r['rout0']-eh[m, i]), abs(r['rind']-ed[m, r['d']]) if 'rind' in r else 0, abs(r['rbandd']-ed[m, r['d']]) if np.isfinite(r.get('rbandd', np.nan)) else 0)
    print('rows', len(R), 'largest gap between the errors put in and read back %.4f' % w); assert w < .003; t = travel([r for r in R if r['model'] == 'moge2' and r['arm'] == 5]); print('travel weights put in .5 and .3, read back', t); assert abs(t['a_A'][0]-.5) < .03 and abs(t['a_B'][0]-.3) < .03
    if not all(np.isfinite(r['I']) for r in R if r['arm'] == 5):
        raise AssertionError('inside gap missing')
    check(out, 'main'); sheet(out, 'main', f'{d}/sheet.jpg', [0, 6, 12]); sheet(out, 'main', f'{d}/sheet_poisson.jpg', [0, 6], 'poisson_'); print('pipeline ok', round(time.time()-t0), 's')


def fake(effect, seed=0, sites=70):
    """Per-picture rows of a made-up experiment. effect: the tile keeps half of the donor error, true steps are flattened by 35%, more at large border depth, and alike in all models. Without: only seam-sized noise. 'flat': every model flattens steps by 20% and adds its own noise of .08, nothing else is shared."""
    g = np.random.default_rng(seed); R = []; flat_ = effect == 'flat'; o = float(effect is True)
    for h in range(5*sites):
        f, s = f'f{h % 5}', f's{h}'; e = g.normal(.05*(h % 5), .12); hd, bd = g.normal(1, .5), g.normal(1, .5)
        for n in SIZES:
            for k in (0, 1):
                step = g.choice([-1, 1])*g.uniform(.15, .6); ed = g.normal(.05*(h % 5), .12); com = o*(-.35*step*(1+1.2*np.tanh(bd-1)))+o*.10*(n == 12)-.2*step*flat_; X = dict(h=h, family=f, scene=s, n=n, k=k, d=h*10+k, yaw=int(g.choice(YAWS)), m=1, r90=g.uniform(.01, .05), gap=g.uniform(0, .1), mr90=.03, mI=.3, look=.1, step=step, bdepth=bd, hdepth=hd, row=g.random(), relief=g.uniform(0, .5), fratio=g.normal(-.6, .1), j=0)
                for m in MODELS:
                    b = dict(X, model=m, rout0=e, rin0=e, rband0=e); N = lambda s=.02: float(g.normal(0, s))
                    if m != 'moge2' and n == 6:
                        continue
                    R.append(dict(b, arm=3, rin=e+N(.03), rband=e+N(.01), rout=e+N(.003))); t = (.5*ed+.5*e if o else e); R.append(dict(b, arm=5, I=abs(step), rband=e, rin=e+com+N(.08 if flat_ else .03 if o else .04)+(t-e)*(m == 'moge2'), rout=e+N(.01), rind=ed+N(.01), rbandd=ed+N(.02)))
                    if m == 'moge2':
                        R.append(dict(b, arm=4, I=.03, step=step*.1, rband=e, rin=e+com*.1+N(.03), rout=e+N(.005), rind=ed, rbandd=ed+N(.03))); G = com+N(.03); R.append(dict(b, arm=7, r90=.04 if g.random() > (.05 if o else .4) else .2, rband=e, rin=e+G, rout=e, rind=ed, rbandd=ed, Gown=G*(.95 if o else .5)))
                    if k == 0:
                        R.append(dict(b, arm=8, rband=e, rin=(.5*ed+.5*e if o else ed)+N(.03), rout=e+N(.02), rind=ed, rbandd=ed)); R.append(dict(b, arm=1, rin=e+N(.001), rband=e, rout=e+N(.001)))
                        if m == 'moge2':
                            R += [dict(b, arm=2, rin=e+N(.01), rband=e, rout=e+N(.004), rind=ed, rbandd=ed), dict(b, arm=9, rband=e, rin=e+com-.2, rout=e)]
    return R


def test_marks():
    C = [dict(arms={'5': 2})]*9+[dict(arms={'5': 1})]; few = [dict(arms={'5': 2})]*4+[dict(arms={'5': 1})]*6
    for eff in (True, False, 'flat'):
        o = marks(fake(eff), C); print('\nmade-up experiment', {True: 'WITH effect', False: 'WITHOUT effect'}.get(eff, 'STEPS FLATTENED ONLY')); [print('  ', k, json.dumps(v)) for k, v in o.items() if k != 'reported']; v = o['verdict']; assert o['valid']['pass']
        if eff == 'flat':
            assert o['Q2']['raw_pass'] and not o['Q2']['after_fit_pass'] and not o['Q2']['pass'] and o['Q2']['finding'] == 'models flatten depth steps' and not v['X1_2_first_three']
        elif eff:
            assert all(o[q]['pass'] for q in ('Q1', 'Q2', 'Q3')) and o['Q2']['finding'] == 'shared failure' and o['full_against_border']['owner_confirmed'] and o['travel']['with_content'] and v['X1_1'] == 'alive' and v['X1_2_first_three'] and v['X1_3'] == 'alive' and v['X1_7'] == 'alive' and abs(o['travel']['a_A'][0]-.5) < .1
        else:
            assert not any(o[q]['pass'] for q in ('Q1', 'Q2', 'Q3')) and v['X1_1'] == 'killed' and not v['X1_2_first_three'] and v['X1_3'] == 'killed' and v['X1_7'] == 'killed' and o['travel']['context_decides']
    moved = lambda e: [dict(r, rout=r['rout']+.02*(r['arm'] == 1)) for r in fake(e, sites=20)]; print()
    for t, R, c in (('two donors in 40% only, effect', fake(True, sites=20), few), ('two donors in 40% only, no effect', fake(False, sites=20), few), ('arm 1 moves the host by .02, effect', moved(True), C), ('arm 1 moves the host by .02, no effect', moved(False), C), ('main arm empty', [r for r in fake(True) if r['arm'] not in (3, 5, 9)], [dict(arms={'5': 0})]*10)):
        o = marks(R, c); print('not valid on purpose:', t, '|', o['valid']['fails'], '|', o['verdict']); v = dict(o['verdict']); assert v.pop('valid') is False and set(v.values()) == {'not valid'} and all(q[k] is None for n, q in o.items() if n not in ('valid', 'verdict') for k in q.keys() & DECIDE) and ('Q1' in o) == (t != 'main arm empty')
    print('marks ok: the effect passes, the empty one is killed, flattening alone does not pass Q2, a test that is not valid gives no verdict')


def selftest(quick):
    import tempfile
    test_geometry()
    if not quick:
        with tempfile.TemporaryDirectory(prefix='x1k1_', ignore_cleanup_errors=True) as d:
            test_pipeline(d); keep = os.environ.get('KEEP')
            if keep:
                [os.replace(f'{d}/{q}', f'{keep}/{q}') if os.stat(d).st_dev == os.stat(keep).st_dev else open(f'{keep}/{q}', 'wb').write(open(f'{d}/{q}', 'rb').read()) for q in ('sheet.jpg', 'sheet_poisson.jpg')]
    try:
        import sklearn                                    # noqa: F401
    except ImportError:
        print('no sklearn here: the test of the marks was NOT run'); return
    test_marks(); print('SELFTEST OK')


def main(argc, *argv):
    mp.set_start_method('fork'); c, a = argv[1], list(argv[2:]); poi = 'poisson' in a; a = [x for x in a if x != 'poisson']; sub = 'poisson_' if poi else ''
    if c == 'pick':
        pick(*a[:3], int(a[3]), int(a[4]))
    elif c == 'base':
        base(*a[:3])
    elif c == 'match':
        match(*a[:2])
    elif c == 'build':
        build(*a[:2], poi)
    elif c == 'run':
        run(*a[:3], sub)
    elif c == 'rows':
        rows(*a[:2], sub)
    elif c == 'score':
        assert a[1] == 'main', 'only the main set is scored'; o = f'{a[0]}/main'; r = marks(rd(f'{o}/{sub}rows.jsonl'), rd(f'{o}/counts.jsonl')); r['seam_probe'] = probe(o, sub) if 'Q1' in r else None; json.dump(r, open(a[2], 'w'), indent=1); print(json.dumps(r, indent=1))
    elif c == 'check':
        check(*a[:2])
    elif c == 'sheet':
        sheet(*a[:3], [int(x) for x in a[3:]], sub)
    elif c == 'selftest':
        selftest('quick' in a)
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
