"""Blind recount of X21, written from SPEC.md sections 2-4 only.
usage: rc.py prep ROOMJSON OUT | rc.py full|stretch|halves|quarters OUT | rc.py gates OUT"""
import sys, os, json, time, re
import numpy as np
from scipy.spatial import cKDTree
T0 = time.time()
# ---------------- settings, fixed before the real room ----------------
F0, CX, CY = 525.0, 319.5, 239.5
NPOS, STEP, OFF = 202, 10, 5           # every 10th pixel, first at 5
DMIN, DMAX, JUMP, JW = .6, 8.0, .03, 3 # 7 x 7 window; an empty pixel in it counts as a jump
MINPIX, MINPIC = 500, 150
GRID, NN, FLAT = .02, 20, .02
STAGES1 = [.30, .20, .12, .07, .04]    # catching distance / Tukey limit at <= 2 m, grows with z/2, never above .30
STAGES2 = [.07, .04]
TOL, NQUIET, MAXIT, MAXLAST = 2e-5, 4, 25, 150
DAMP = 1e-4
KEEP_SHARE, KEEP_DIST, KEEP_MISS = .60, .04, .015
STRETCH = 1.035
ZS = np.array([1.5, 3.0, 4.5])
QUARTER_START = [.04]
# -----------------------------------------------------------------------

def say(*a):
    print('%7.0fs' % (time.time() - T0), *a, flush=True)

def b_of(s, z):
    return s[0] + s[1] * (np.asarray(z) - 2.0)

def read_log(p):
    L = [x for x in open(p).read().splitlines() if x.strip()]
    assert len(L) % 5 == 0
    num, M = [], []
    for i in range(0, len(L), 5):
        num.append(int(L[i].split()[0]))
        M.append([[float(v) for v in L[i + k].split()] for k in range(1, 5)])
    return np.array(num), np.array(M)

def read_ply(p):
    with open(p, 'rb') as f:
        h = b''
        while not h.endswith(b'end_header\n'):
            h += f.readline()
        n = int(re.search(rb'element vertex (\d+)', h).group(1))
        assert b'binary_little_endian' in h and b'property double x' in h
        dt = np.dtype([('p', '<f8', 3), ('c', 'u1', 3)])
        a = np.fromfile(f, dt, n)
    assert len(a) == n
    return a['p']

def grid2cm(P):
    P = P[np.isfinite(P).all(1)]
    lo = P.min(0)
    k = np.floor((P - lo) / GRID).astype(np.int64)
    m = k.max(0) + 1
    key = (k[:, 0] * m[1] + k[:, 1]) * m[2] + k[:, 2]
    o = np.argsort(key, kind='stable'); key = key[o]
    st = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    n = np.diff(np.r_[st, len(key)])
    return np.stack([np.add.reduceat(P[o, i], st) / n for i in range(3)], 1)

def planes(G, tree):
    N, C, fl = np.empty_like(G), np.empty_like(G), np.empty(len(G))
    for a in range(0, len(G), 100000):
        _, j = tree.query(G[a:a + 100000], k=NN)
        q = G[j]; c = q.mean(1); q = q - c[:, None]
        w, v = np.linalg.eigh(np.einsum('nki,nkj->nij', q, q))
        N[a:a + 100000] = v[:, :, 0]; C[a:a + 100000] = c
        fl[a:a + 100000] = w[:, 0] / np.maximum(w.sum(1), 1e-30)
    return N, C, fl

def pixels(path):
    import cv2
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    assert im is not None and im.dtype == np.uint16 and im.shape == (480, 640), path
    d = im.astype(np.float32) / 1000
    K = np.ones((2 * JW + 1, 2 * JW + 1), np.uint8)
    hi = cv2.dilate(d, K); lo = cv2.erode(d, K)
    ok = (d >= DMIN) & (d <= DMAX) & (lo > 0) & (hi - d <= JUMP * d) & (d - lo <= JUMP * d)
    vv, uu = np.mgrid[OFF:480:STEP, OFF:640:STEP]
    g = ok[vv, uu]
    return uu[g].astype(float), vv[g].astype(float), d[vv, uu][g].astype(float)

def prep(cfg, out):
    c = json.load(open(cfg)); os.makedirs(out, exist_ok=True)
    names = sorted(x for x in os.listdir(c['depth']) if x.endswith('.png'))
    assert len({len(x) for x in names}) == 1, 'STOP: names of unequal length'
    num, M = read_log(c['log'])
    assert len(set(num)) == len(num) and num.min() >= 0 and num.max() < len(names), 'STOP: pose numbers'
    where = {n: i for i, n in enumerate(num)}
    pos = np.rint(np.linspace(0, len(names) - 1, NPOS)).astype(int)[1:-1]
    U, V, D, I, R, t, kp = [], [], [], [], [], [], []
    for p in pos:
        if p not in where: continue
        u, v, d = pixels(os.path.join(c['depth'], names[p]))
        if len(d) < MINPIX: continue
        T = M[where[p]]
        U.append(u); V.append(v); D.append(d); I.append(np.full(len(d), len(kp)))
        R.append(T[:3, :3]); t.append(T[:3, 3]); kp.append(p)
    say('pictures with a pose and 500 pixels', len(kp), 'of', len(pos))
    assert len(kp) >= MINPIC, 'STOP: fewer than 150 pictures'
    U, V, D, I = map(np.concatenate, (U, V, D, I)); R = np.array(R); t = np.array(t)
    G = grid2cm(read_ply(c['scan'])); tree = cKDTree(G); say('grid points', len(G))
    N, C, fl = planes(G, tree); say('flat share of grid', round(float((fl < FLAT).mean()), 4))
    A = np.array(json.load(open(c['align']))['transformation'], float).reshape(4, 4).T
    assert np.allclose(A[3], [0, 0, 0, 1])
    x = np.stack([(U - CX) / F0 * D, (V - CY) / F0 * D, D], 1)
    res = {}
    for name, B in (('matrix', A), ('inverse', np.linalg.inv(A))):
        s = np.cbrt(np.linalg.det(B[:3, :3])); Q = B[:3, :3] / s
        assert np.allclose(Q @ Q.T, np.eye(3), atol=1e-6)
        R1 = Q @ R; t1 = t @ B[:3, :3].T + B[:3, 3]
        X = np.einsum('nij,nj->ni', R1[I], x) + t1[I]
        dd, _ = tree.query(X, distance_upper_bound=.30)
        res[name] = (float(np.isfinite(dd).mean()), s, R1, t1)
        say(name, 'share within 30 cm', round(res[name][0], 4), 'scale', round(s, 6))
    w = max(res, key=lambda k: res[k][0]); share, s, R1, t1 = res[w]
    assert share >= .5, 'STOP: under half within 30 cm'
    up = -R1[:, :, 1].mean(0); ax = int(np.argmax(np.abs(up))); hz = [i for i in range(3) if i != ax]
    lo, hi = np.percentile(G, [1, 99], axis=0); mid = (lo + hi) / 2
    say('mean up of cameras', up.round(3), 'vertical axis', ax, 'extent 1-99%', (hi - lo).round(2), 'middle', mid.round(2))
    quart = (G[:, hz[0]] > mid[hz[0]]) * 2 + (G[:, hz[1]] > mid[hz[1]])
    say('grid points per quarter', np.bincount(quart))
    np.savez(out + '/prep.npz', U=U, V=V, D=D, I=I, R=R1, t=t1, pos=np.array(kp), npic=len(names),
             G=G, N=N, C=C, fl=fl, quart=quart)
    json.dump(dict(way=w, near={k: res[k][0] for k in res}, scale={k: res[k][1] for k in res}, used=w,
                   pictures=len(kp), pixels=len(D), vertical=ax, middle=mid.tolist(), cpu=time.process_time(),
                   depth_pct=np.percentile(D, [1, 25, 50, 75, 90, 99]).tolist()), open(out + '/prep.json', 'w'), indent=1)

class Room:
    def __init__(s, out, stretch=1.0):
        z = np.load(out + '/prep.npz')
        for k in z.files: setattr(s, k, z[k])
        s.D = s.D * stretch
        s.flat = s.fl < FLAT; s.tree = cKDTree(s.G)
        s.off = np.einsum('ni,ni->n', s.N, s.C)
        s.np = len(s.pos); s.st = np.r_[np.flatnonzero(np.r_[True, s.I[1:] != s.I[:-1]]), len(s.I)]

def rodr(w):
    a = np.linalg.norm(w)
    if a < 1e-12: return np.eye(3)
    k = w / a; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K

def look(r, sel, R, t, s, lim, noq=None):
    """residuals, weights and slopes of the pixels sel"""
    d = r.D[sel]; i = r.I[sel]
    z = d * np.exp(s[0] + s[1] * (d - 2)); f = F0 * np.exp(s[2])
    x = np.stack([(r.U[sel] - CX) / f * z, (r.V[sel] - CY) / f * z, z], 1)
    a = np.einsum('nij,nj->ni', R[i], x); X = a + t[i]
    c = np.minimum(.30, lim * np.maximum(1, d / 2))
    dist, j = r.tree.query(X, distance_upper_bound=float(c.max()) + GRID)
    hit = np.isfinite(dist); j = np.where(hit, j, 0)
    hit &= dist <= c + GRID
    n = r.N[j]; e = np.einsum('ni,ni->n', n, X) - r.off[j]
    ok = hit & r.flat[j] & (np.abs(e) < c)
    if noq is not None: ok &= r.quart[j] != noq
    w = np.where(ok, (1 - np.minimum(1, (e / c) ** 2)) ** 2 * np.minimum(1, (2 / d) ** 2), 0)
    nr = np.einsum('nij,ni->nj', R[i], n)           # normal in the camera frame
    J = np.empty((len(d), 10))
    J[:, :3] = np.cross(a, n); J[:, 3:6] = n        # turn about the camera, shift
    J[:, 6] = np.einsum('ni,ni->n', nr, x); J[:, 7] = J[:, 6] * (d - 2)
    J[:, 8] = -(nr[:, 0] * x[:, 0] + nr[:, 1] * x[:, 1]); J[:, 9] = e
    near = np.isfinite(dist) & (dist <= KEEP_DIST) & r.flat[j]
    return e, w, J, near

def fit(r, pics, R, t, s, stages, noq=None, tag=''):
    R, t, s = R.copy(), t.copy(), np.array(s, float)
    sel = np.concatenate([np.arange(r.st[p], r.st[p + 1]) for p in pics])
    cut = np.r_[0, np.cumsum([r.st[p + 1] - r.st[p] for p in pics])]
    for k, lim in enumerate(stages):
        last = k == len(stages) - 1; quiet = 0
        for it in range(MAXLAST if last else MAXIT):
            e, w, J, _ = look(r, sel, R, t, s, lim, noq)
            H = np.zeros((3, 3)); g = np.zeros(3); keep = []
            for q, p in enumerate(pics):
                a, b = cut[q], cut[q + 1]; Jw = J[a:b] * w[a:b, None]; A = Jw.T @ J[a:b]
                sw = w[a:b].sum()
                if sw < 1: keep.append(None); continue
                P = A[:6, :6] + np.eye(6) * DAMP * sw
                Y = np.linalg.solve(P, A[:6, 6:])     # columns: 3 shared, residual
                H += A[6:9, 6:9] - A[6:9, :6] @ Y[:, :3]; g += A[6:9, 9] - A[6:9, :6] @ Y[:, 3]
                keep.append(Y)
            ds = -np.linalg.solve(H, g)
            for q, p in enumerate(pics):
                if keep[q] is None: continue
                y = -(keep[q][:, 3] + keep[q][:, :3] @ ds)
                y[:3] *= min(1, .09 / max(np.linalg.norm(y[:3]), 1e-12)); y[3:] *= min(1, .10 / max(np.linalg.norm(y[3:]), 1e-12))
                R[p] = rodr(y[:3]) @ R[p]; t[p] = t[p] + y[3:]
            old = b_of(s, ZS); s = s + ds; ch = np.abs(b_of(s, ZS) - old).max()
            quiet = quiet + 1 if ch < (TOL if last else 10 * TOL) else 0
            if quiet >= (NQUIET if last else 2): break
        say(tag, 'limit', lim, 'rounds', it + 1, 'last step %.1e' % ch, 'b', b_of(s, ZS).round(4), 'focal', round(float(np.exp(s[2])), 5))
    return R, t, s, dict(rounds=it + 1, last_step=float(ch))

def on_scan(r, pics, R, t, s):
    sel = np.concatenate([np.arange(r.st[p], r.st[p + 1]) for p in pics])
    e, w, _, near = look(r, sel, R, t, s, STAGES1[-1])
    i = r.I[sel]; n = np.bincount(i, minlength=r.np)[pics]
    share = np.bincount(i, near, r.np)[pics] / n
    miss = np.sqrt(np.bincount(i, w * e * e, r.np)[pics] / np.maximum(np.bincount(i, w, r.np)[pics], 1e-9))
    return share, miss, (share >= KEEP_SHARE) & (miss <= KEEP_MISS)

def two_rounds(r, pics, tag):
    pics = np.asarray(pics)
    R, t, s, i1 = fit(r, pics, r.R, r.t, np.zeros(3), STAGES1, tag=tag + ' first')
    sh, ms, ok = on_scan(r, pics, R, t, s)
    say(tag, 'kept', int(ok.sum()), 'of', len(pics), 'median share', round(float(np.median(sh)), 3), 'median miss', round(float(np.median(ms)), 4))
    d = dict(first=dict(s=s.tolist(), b=b_of(s, ZS).tolist(), **i1), kept=int(ok.sum()), of=len(pics), kept_pictures=r.pos[pics[ok]].tolist(),
             share_pct=np.percentile(sh, [10, 50, 90]).tolist(), miss_pct=np.percentile(ms, [10, 50, 90]).tolist())
    if ok.sum() < 3: return d, None
    R, t, s, i2 = fit(r, pics[ok], R, t, s, STAGES2, tag=tag + ' second')
    dk = r.D[np.isin(r.I, pics[ok])]
    d['second'] = dict(s=s.tolist(), b=b_of(s, ZS).tolist(), focal=float(np.exp(s[2])), **i2)
    d['depth_pct_kept'] = np.percentile(dk, [1, 50, 90, 99]).tolist()
    return d, (pics[ok], R, t, s)

def main(argc, *argv):
    job, out = argv[1], argv[-1]
    if job == 'prep': prep(argv[2], out); return 0
    if job == 'gates': return gates(out)
    r = Room(out, STRETCH if job == 'stretch' else 1.0); al = np.arange(r.np)
    if job in ('full', 'stretch'):
        d, st = two_rounds(r, al, job)
        if job == 'full' and st: np.savez(out + '/full_state.npz', pics=st[0], R=st[1], t=st[2], s=st[3])
    elif job == 'halves':
        half = r.pos >= r.npic / 2
        d = dict(first_half=two_rounds(r, al[~half], 'half 1')[0], second_half=two_rounds(r, al[half], 'half 2')[0])
    elif job == 'quarters':
        z = np.load(out + '/full_state.npz'); d = {}
        for q in range(4):
            _, _, s, i = fit(r, z['pics'], z['R'], z['t'], z['s'], QUARTER_START, noq=q, tag='without quarter %d' % q)
            d[str(q)] = dict(s=s.tolist(), b=b_of(s, ZS).tolist(), **i)
    d['cpu'] = time.process_time()
    json.dump(d, open(out + '/%s.json' % job, 'w'), indent=1); say(job, 'done, cpu s', round(d['cpu']))
    return 0

def gates(out):
    g = {k: json.load(open(out + '/%s.json' % k)) for k in ('prep', 'full', 'stretch', 'halves', 'quarters')}
    s = np.array(g['full']['second']['s']); ss = np.array(g['stretch']['second']['s']); b = b_of(s, ZS)
    h1, h2 = g['halves']['first_half'], g['halves']['second_half']
    back = (b - b_of(ss, STRETCH * ZS)) / np.log(STRETCH)
    apart = np.abs(np.array(h1['second']['b']) - np.array(h2['second']['b']))
    Q = np.array([g['quarters'][str(q)]['b'] for q in range(4)]); rng = Q.max(0) - Q.min(0)
    k = [g['full']['kept'], h1['kept'], h2['kept']]
    G = dict(gate1=k[0] >= 30 and min(k[1:]) >= 15, gate2=bool((np.abs(b) <= .15).all()), gate3=bool(((back >= .8) & (back <= 1.2)).all()),
             gate4=bool((apart <= .01).all()), gate5=bool((rng <= .01).all()))
    word = 'method works; one room' if all(G.values()) else 'method does not work (gates %s)' % ', '.join(x[-1] for x in G if not G[x])
    o = dict(word=word, gates=G, b=b.tolist(), came_back=back.tolist(), halves_apart=apart.tolist(), b_half1=h1['second']['b'], b_half2=h2['second']['b'],
             b_quarters=Q.tolist(), quarters_range=rng.tolist(), kept=k, focal=float(np.exp(s[2])), prep=g['prep'],
             cpu_hours=sum(g[x]['cpu'] for x in g) / 3600, raw=g)
    json.dump(o, open(out + '/out.json', 'w'), indent=1)
    for x in ('word', 'b', 'came_back', 'halves_apart', 'quarters_range', 'kept', 'focal', 'cpu_hours', 'b_half1', 'b_half2', 'b_quarters'): print(x, np.round(o[x], 4).tolist() if x != 'word' else word)
    return 0

if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
