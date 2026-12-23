"""other-fields-4: size levelling over cross-scene patch links. Stages: graph (no truth used), dev, judge."""
import json, sys, zlib
import numpy as np, cv2
from scipy import sparse
from scipy.sparse.linalg import spsolve
sys.path.insert(0, '..'); import lib
cv2.setNumThreads(1)

SCALES, PATCH, STRIDE, PER_IMAGE, SD = (1.0, 0.707, 0.5), 32, 8, 200, 0.1


def rows():
    return sorted((r for d in lib.VIDEO for r in lib.pack(d, 'all')), key=lambda r: (r['family'], r['scene'], r['id']))


def patches(r):
    """Descriptors (RootSIFT-like 4x4x8 + mean Lab), ln metric patch width from the true-focal ensemble, scale index."""
    z = r.load(); rgb = z['rgb']; H, W = rgb.shape[:2]; f = z['K'][0, 0]*W/z['hw'][1]
    lz = lib.ensemble(z, 'K'); lz = np.where(np.isfinite(lz), lz, np.nan); h, w = lz.shape
    D, C, S, XY = [], [], [], []
    for si, s in enumerate(SCALES):
        im = cv2.resize(rgb, (round(W*s), round(H*s)), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)/255
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
        m, a = cv2.cartToPolar(gx, gy); a = a*8/(2*np.pi); lo = np.floor(a); t = a-lo; lo = lo.astype(int) % 8
        # orientation channels pooled over 8x8 cells, anchored at the cell's top-left pixel
        cells = np.stack([cv2.boxFilter(m*((lo == o)*(1-t)+((lo+1) % 8 == o)*t), -1, (8, 8), anchor=(0, 0)) for o in range(8)], -1)
        col = cv2.boxFilter(cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32)/255, -1, (PATCH, PATCH), anchor=(0, 0))
        mag = cv2.boxFilter(m, -1, (PATCH, PATCH), anchor=(0, 0))
        ys, xs = np.meshgrid(np.arange(0, im.shape[0]-PATCH+1, STRIDE), np.arange(0, im.shape[1]-PATCH+1, STRIDE), indexing='ij')
        ys, xs = ys.ravel(), xs.ravel(); keep = mag[ys, xs] > 0.02; ys, xs = ys[keep], xs[keep]
        d = np.concatenate([cells[ys+8*i, xs+8*j] for i in range(4) for j in range(4)], 1)
        D.append(d); C.append(col[ys, xs]); S += [si]*len(ys)
        XY += [(x/im.shape[1], y/im.shape[0], PATCH/im.shape[1], PATCH/im.shape[0], PATCH/s) for x, y in zip(xs, ys)]
    D, C, S = np.concatenate(D), np.concatenate(C), np.array(S)
    pick = np.random.default_rng(zlib.crc32(f"{r['family']}/{r['id']}".encode())).permutation(len(S))
    out_d, out_g, out_s = [], [], []
    for i in pick:
        x, y, pw, ph, px = XY[i]
        reg = lz[int(y*h):max(int((y+ph)*h), int(y*h)+1), int(x*w):max(int((x+pw)*w), int(x*w)+1)]
        if not np.isfinite(reg).any():
            continue
        d = D[i]/max(D[i].sum(), 1e-9); d = np.sqrt(d)
        c = C[i]-[0.5, 0.5, 0.5]
        v = np.concatenate([d, c*[0.5, 1.0, 1.0]]).astype(np.float32)
        out_d.append(v/np.linalg.norm(v)); out_g.append(np.nanmedian(reg)+np.log(px/f)); out_s.append(S[i])
        if len(out_g) == PER_IMAGE:
            break
    return out_d, out_g, out_s


def graph():
    R = rows(); D, G, S, I = [], [], [], []
    for n, r in enumerate(R):
        d, g, s = patches(r); D += d; G += g; S += s; I += [n]*len(g)
    D = np.array(D, np.float32); G = np.array(G, np.float32); S = np.array(S, np.int8); I = np.array(I, np.int32)
    keys = [(r['family'], r['scene']) for r in R]; sid = {k: j for j, k in enumerate(dict.fromkeys(keys))}
    scene = np.array([sid[k] for k in keys])[I]; assert np.all(np.diff(scene) >= 0)
    N = len(G); print('images', len(R), 'patches', N, flush=True)
    bounds = np.searchsorted(scene, np.arange(len(sid)+1))
    # best cross-scene neighbour: over all scales, and within the same scale
    nn = np.zeros((2, N), np.int64); sim = np.zeros((2, N), np.float32)
    X = [np.flatnonzero(S == k) for k in range(len(SCALES))]
    order = np.concatenate([np.flatnonzero((scene == j) & (S == k)) for k in range(3) for j in range(len(sid))])
    M = D[order]; sc_o = scene[order]; s_o = S[order]
    del D
    pos = np.empty(N, np.int64); pos[order] = np.arange(N)
    blk = 256
    for k in range(3):
        rng_k = np.flatnonzero(s_o == k); k0, k1 = rng_k[0], rng_k[-1]+1
        for a in range(k0, k1, blk):
            b = min(a+blk, k1); P = M[a:b] @ M.T
            for j in np.unique(sc_o[a:b]):
                r0, r1 = np.clip(k0+np.searchsorted(sc_o[k0:k1], [j, j+1])-a, 0, b-a)
                for kk in range(3):
                    c0, c1 = np.searchsorted(s_o, [kk, kk+1])
                    lo, hi = c0+np.searchsorted(sc_o[c0:c1], [j, j+1])
                    P[r0:r1, lo:hi] = -9
            q = order[a:b]; t = P.argmax(1); nn[0, q] = order[t]; sim[0, q] = P[np.arange(b-a), t]
            t = P[:, k0:k1].argmax(1); nn[1, q] = order[k0+t]; sim[1, q] = P[np.arange(b-a), k0+t]
        print('scale', k, 'done', flush=True)
    M2 = M[pos]
    img = np.zeros((len(R), M2.shape[1]), np.float32); np.add.at(img, I, M2); img /= np.linalg.norm(img, axis=1, keepdims=True)
    iscene = np.array([sid[k] for k in keys]); simI = img @ img.T; simI[iscene[:, None] == iscene[None]] = -9
    np.savez('graph.npz', G=G, I=I, S=S, scene=scene, nn=nn, sim=sim, top=np.argsort(-simI, 1)[:, :10])


def links(Z, variant, q):
    """Mutual nearest neighbours, keeping the fraction q with the highest similarity."""
    v = {'cross': 0, 'same': 1}[variant]; nn, sim = Z['nn'][v], Z['sim'][v]; a = np.arange(len(nn))
    m = (nn[nn] == a) & (a < nn); a = a[m]; b = nn[m]; s = sim[a]
    keep = s >= np.quantile(s, 1-q)
    assert np.all(Z['scene'][a[keep]] != Z['scene'][b[keep]])
    return a[keep], b[keep]


def random_links(Z, a, b, seed):
    """Same degree per patch, partners shuffled, same-scene pairs reshuffled."""
    rng = np.random.default_rng(seed); ends = np.concatenate([a, b]); rng.shuffle(ends); a2, b2 = np.split(ends, 2); sc = Z['scene']
    while True:
        bad = np.flatnonzero(sc[a2] == sc[b2])
        if not len(bad):
            return a2, b2
        other = rng.integers(0, len(b2), len(bad)); idx = np.unique(np.concatenate([bad, other])); b2[idx] = b2[rng.permutation(idx)]


def image_links(Z, a, b, seed):
    """Links chosen by image-level similarity only: random patches of one of the 10 most similar images."""
    rng = np.random.default_rng(seed); I = Z['I']; start = np.searchsorted(I, np.arange(len(Z['top'])+1))
    flip = rng.random(len(a)) < 0.5; a = np.where(flip, b, a)
    j = Z['top'][I[a], rng.integers(0, 10, len(a))]
    b2 = start[j]+(rng.random(len(a))*(start[j+1]-start[j])).astype(int)
    assert np.all(Z['scene'][a] != Z['scene'][b2])
    return a, b2


def solve(Z, a, b, n):
    I, G = Z['I'], Z['G'].astype(float); i, j = I[a], I[b]; y = G[a]-G[b]
    sig = 1.4826*np.median(np.abs(y-np.median(y))); m = len(y)
    A = sparse.csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[i, j])), (m, n))
    x = np.zeros(n); w = np.ones(m)
    for _ in range(20):
        N = (A.T @ sparse.diags(w/sig**2) @ A + sparse.identity(n)/SD**2).tocsc()
        x = spsolve(N, A.T @ (w*y/sig**2))
        u = np.abs(y-A @ x)/sig; w = np.minimum(1, 1.345/np.maximum(u, 1e-9))
    return x, sig


def data(half):
    R = rows(); keys = [(r['family'], r['scene'], r['id']) for r in R]
    idx = [n for n, r in enumerate(R) if r['half'] == half]
    e = {}
    for n in idx:
        z = R[n].load(); e[keys[n]] = lib.err(lib.ensemble(z, 'K'), z['truth_uvz'])
    return keys, idx, e


def apply(e, keys, idx, x, k):
    return {keys[n]: e[keys[n]]-k*x[n] for n in idx}


def fit_k(e, keys, idx, x):
    ks = np.round(np.arange(-2, 3.001, 0.02), 2)
    s = [lib.compare(e, apply(e, keys, idx, x, k), draws=1)['macro']['new'] for k in ks]
    return float(ks[int(np.argmin(s))])


def corr(e, keys, idx, x):
    out = {}
    for f in sorted({keys[n][0] for n in idx}):
        m = [n for n in idx if keys[n][0] == f]; eb = np.array([[e[keys[n]], x[n]] for n in m])
        sc = np.array([keys[n][1] for n in m]); w = eb.copy()
        for s in set(sc):
            w[sc == s] -= w[sc == s].mean(0)
        out[f] = dict(r=float(np.corrcoef(eb.T)[0, 1]), r_within_scene=float(np.corrcoef(w.T)[0, 1]), images=len(m))
    return out


def stats(Z, a, b, keys, idx):
    deg = np.bincount(np.r_[Z['I'][a], Z['I'][b]], minlength=len(keys))
    return dict(links=int(len(a)), median_degree=float(np.median(deg[idx])), share_20=float(np.mean(deg[idx] >= 20)))


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'graph':
        graph(); sys.exit()
    Z = dict(np.load('graph.npz')); n = len(rows())
    keys, idx, e = data(stage)
    if stage == 'dev':
        grid = []
        for variant in ('cross', 'same'):
            for q in (1.0, 0.5, 0.25):
                a, b = links(Z, variant, q); x, sig = solve(Z, a, b, n); k = fit_k(e, keys, idx, x)
                r = lib.compare(e, apply(e, keys, idx, x, k))
                grid.append(dict(variant=variant, q=q, k=k, sigma=sig, sd_b=float(x[idx].std()), gain=r['macro'], families={f: v['gain_pct'] for f, v in r['families'].items()}, corr=corr(e, keys, idx, x), **stats(Z, a, b, keys, idx)))
                print(json.dumps(grid[-1]), flush=True)
        best = max(grid, key=lambda g: g['gain']['gain_pct'])
        a, b = links(Z, best['variant'], best['q']); ctl = {}
        for name, fn in (('random', random_links), ('image', image_links)):
            ctl[name] = []
            for seed in range(5 if name == 'random' else 3):
                a2, b2 = fn(Z, a, b, seed); x, _ = solve(Z, a2, b2, n); k = fit_k(e, keys, idx, x)
                r = lib.compare(e, apply(e, keys, idx, x, k))
                ctl[name].append(dict(seed=seed, k=k, gain=r['macro']['gain_pct'], corr=corr(e, keys, idx, x), **stats(Z, a2, b2, keys, idx)))
                print(name, json.dumps(ctl[name][-1]), flush=True)
        json.dump(dict(grid=grid, chosen=best, controls=ctl), open('dev.json', 'w'), indent=1)
    else:
        dev = json.load(open('dev.json')); c = dev['chosen']; out = {}
        a, b = links(Z, c['variant'], c['q'])
        for name, fn in (('main', None), ('random', random_links), ('image', image_links)):
            a2, b2 = (a, b) if fn is None else fn(Z, a, b, 0)
            x, _ = solve(Z, a2, b2, n); k = c['k'] if fn is None else dev['controls'][name][0]['k']
            r = lib.judge('other-fields-4-levelling', e, apply(e, keys, idx, x, k), note='frozen method' if fn is None else f'control: {name} links, k fitted on dev')
            out[name] = dict(k=k, score=r, corr=corr(e, keys, idx, x), **stats(Z, a2, b2, keys, idx))
        json.dump(out, open('judge.json', 'w'), indent=1); print(json.dumps(out, indent=1))
