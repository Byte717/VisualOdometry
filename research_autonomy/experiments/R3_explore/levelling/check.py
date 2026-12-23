"""Independent check of other-fields-4. Own link count, own robust solver (conjugate gradient), own scoring of the dev number, then diagnostics.
Usage: check.py dev [graph.npz] | inject | graph2 (second graph, to scratch) | judge | noise | needed"""
import json, os, sys, collections
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, os.path.dirname(HERE)); import lib

R = sorted((r for d in lib.VIDEO for r in lib.pack(d, 'all')), key=lambda r: (r['family'], r['scene'], r['id']))
KEY = [(r['family'], r['scene'], r['id']) for r in R]; n = len(R)
FAM = np.array([k[0] for k in KEY]); SC = np.array(['/'.join(k[:2]) for k in KEY]); HALF = np.array([r['half'] for r in R])
OUT = np.isin(FAM, ['Argoverse2', 'ETH3D-outdoor'])


def errors():
    """own e: median over truth samples of ln(prediction) - ln(truth), equal log average of the four true-focal maps"""
    e = np.zeros(n)
    for i, r in enumerate(R):
        z = r.load(); u, v, d = z['truth_uvz'].T; s = []
        for m in lib.ENS:
            p = z[f'{m}_K']; h, w = p.shape; s.append(np.log(p[np.minimum((v*h).astype(int), h-1), np.minimum((u*w).astype(int), w-1)].astype(float)))
        e[i] = np.nanmedian(np.mean(s, 0)-np.log(d))
    return e


def solve(i, j, y, sd=.1, sig=None, iters=30):
    """min sum huber((y - (b_i - b_j))/sig) + sum (b/sd)^2 / 2"""
    sig = sig or 1.4826*np.median(np.abs(y-np.median(y))); b = np.zeros(n)
    for _ in range(iters):
        r = np.abs(y-b[i]+b[j])/sig; w = np.where(r > 1.345, 1.345/np.maximum(r, 1e-9), 1)/sig**2
        L = sparse.coo_matrix((np.r_[w, w, -w, -w], (np.r_[i, j, i, j], np.r_[i, j, j, i])), (n, n)).tocsr()+sparse.identity(n)/sd**2
        b, info = cg(L, np.bincount(i, w*y, n)-np.bincount(j, w*y, n), x0=b, rtol=1e-8, maxiter=2000); assert info == 0
    return b


def score(e, new, m):
    """macro mean |e|, families and gain, written from scratch"""
    f = {}
    for F in map(str, sorted(set(FAM[m]))):
        S = sorted(set(SC[m & (FAM == F)])); f[F] = np.mean([[np.abs(x[m & (SC == s)]).mean() for x in (e, new)] for s in S], 0)
    a = np.mean(list(f.values()), 0); return a, 100*(1-a[1]/a[0]), {F: round(float(100*(1-v[1]/v[0])), 1) for F, v in f.items()}


def fit(e, b, m, ks=np.round(np.arange(-2, 3.001, .02), 2)):
    return float(ks[int(np.argmin([score(e, e-k*b, m)[0][1] for k in ks]))])


def corr(a, b, m):
    return {F: round(float(np.corrcoef(a[m & (FAM == F)], b[m & (FAM == F)])[0, 1]), 2) for F in map(str, sorted(set(FAM[m])))}


def report(name, e, b, m, deg=None):
    k = fit(e, b, m); a, g, f = score(e, e-k*b, m); kp = fit(e, b, m, np.round(np.arange(0, 3.001, .02), 2)); gp = score(e, e-kp*b, m)[1]
    print(f'{name:34s} k {k:+.2f} base {a[0]:.4f} new {a[1]:.4f} gain {g:5.1f} | k>=0 only: k {kp:.2f} gain {gp:4.1f} | sd_b {b[m].std():.3f} corr {corr(e, b, m)} fam {f}'+(f' deg>=20 {np.mean(deg[m] >= 20):.2f}' if deg is not None else ''), flush=True)
    return k


def graph(path='graph.npz', v=0):
    Z = np.load(path); I, G, sc = Z['I'], Z['G'].astype(float), Z['scene']; nn = Z['nn'][v]; sim = Z['sim'][v]
    a = np.flatnonzero((nn[nn] == np.arange(len(nn))) & (np.arange(len(nn)) < nn)); b = nn[a]; assert (SC[I[a]] != SC[I[b]]).all()
    return I, G, a, b, sim[a]


def dev(path='graph.npz'):
    e = errors(); np.save('/private/tmp/claude-501/s/926784174036/scratchpad/lev_e.npy', e); m = HALF == 'dev'
    print('max diff to lib.err on 40 images', max(abs(e[i]-lib.err(lib.ensemble(R[i].load(), 'K'), R[i].load()['truth_uvz'])) for i in range(0, n, 50)))
    I, G, a, b, sim = graph(path); i, j, y = I[a], I[b], G[a]-G[b]; dg = lambda i, j: np.bincount(np.r_[i, j], minlength=n)
    sig = 1.4826*np.median(np.abs(y-np.median(y))); print('links', len(a), 'sigma', round(sig, 3), 'median degree', np.median(dg(i, j)[m]), 'same domain share', round(float(np.mean(OUT[i] == OUT[j])), 2), 'same family share', round(float(np.mean(FAM[i] == FAM[j])), 2))
    x = solve(i, j, y); report('main', e, x, m, dg(i, j))
    print('mean b by family', {F: round(float(x[FAM == F].mean()), 3) for F in map(str, sorted(set(FAM)))}, 'mean e dev', {F: round(float(e[m & (FAM == F)].mean()), 3) for F in map(str, sorted(set(FAM)))})
    # diagnostics that use truth: what is b if the scale error is removed from every image, and how much of b is the error
    x0 = solve(i, j, y-(e[i]-e[j]), sig=sig); d = x-x0
    print('b with every image error removed: sd', round(float(x0[m].std()), 3), 'corr with b', round(float(np.corrcoef(x0[m], x[m])[0, 1]), 3), '| part of b due to the error: sd', round(float(d[m].std()), 3), 'corr with e', corr(e, d, m), 'slope', round(float(np.polyfit(e[m], d[m], 1)[0]), 3), '| corr(b0, e)', corr(e, x0, m))
    # power: same links, true error differences, residuals shuffled between links (noise independent of the image), and scaled down
    rng = np.random.default_rng(0); res = y-(e[i]-e[j])
    for s in (1, .5, .25, .1, 0.02):
        t = solve(i, j, e[i]-e[j]+s*rng.permutation(res)*rng.choice([-1, 1], len(res))); report(f'POWER independent noise x{s}', e, t, m)
    # rescues, RGB-only, all tuned on dev
    for name, q in (('same domain (in/outdoor)', OUT[i] == OUT[j]), ('same family', FAM[i] == FAM[j]), ('different family', FAM[i] != FAM[j])):
        report(name, e, solve(i[q], j[q], y[q]), m, dg(i[q], j[q]))
        for t in (.5, .25):
            p = q & (sim >= np.quantile(sim[q], 1-t)); report(f'{name}, top {t}', e, solve(i[p], j[p], y[p]), m, dg(i[p], j[p]))
    for sd in (.03, .3, 1.):
        report(f'main, prior sd {sd}', e, solve(i, j, y, sd=sd), m)
    # one offset per scene instead of per image
    u = {s: np.mean(x[SC == s]) for s in set(SC)}; report('main, b averaged per scene', e, np.array([u[s] for s in SC]), m)
    u = {F: np.mean(x[FAM == F]) for F in set(FAM)}; report('main, b minus family mean', e, x-np.array([u[F] for F in FAM]), m)
    # trivial reading: b is a copy of the image's own mean ln patch width
    gm = np.bincount(I, G, n)/np.maximum(np.bincount(I, minlength=n), 1); print('corr(b, mean ln g of the image)', corr(x, gm, m)); gm -= gm.mean(); report('control: own mean ln g, no links', e, gm*.1, m)


def inject(path='graph.npz'):
    """The tester reported corr .91 for x(with offsets) - x(without). The usable number is corr of x(with offsets) itself."""
    I, G, a, b, _ = graph(path); i, j, y = I[a], I[b], G[a]-G[b]; off = np.random.default_rng(1).normal(0, .1, n); x, t = solve(i, j, y), solve(i, j, y+off[i]-off[j])
    print('corr(difference, offset)', round(float(np.corrcoef(t-x, off)[0, 1]), 2), 'corr(b itself, offset)', round(float(np.corrcoef(t, off)[0, 1]), 2))


def graph2(win=64, per=100):
    """Second graph, own code: 64 px windows (twice the context), 8x8 Lab thumbnail plus gradient size, contrast normalised, different patches. RGB only."""
    import cv2; cv2.setNumThreads(1); D, G, S, I = [], [], [], []
    for a, r in enumerate(R):
        z = r.load(); rgb = z['rgb']; H, W = rgb.shape[:2]; f = float(z['K'][0, 0])*W/float(z['hw'][1]); lz = np.mean([np.log(z[f'{m}_K'].astype(np.float32)) for m in lib.ENS], 0); h, w = lz.shape
        rng = np.random.default_rng(a+7); got = 0
        ims = [cv2.cvtColor(cv2.resize(rgb, (round(W*s), round(H*s)), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).astype(np.float32)/255 for s in (1, .707, .5)]
        for t in range(6*per):
            k = t % 3; im = ims[k]; hh, ww = im.shape[:2]; y0, x0 = rng.integers(0, hh-win+1), rng.integers(0, ww-win+1); p = im[y0:y0+win, x0:x0+win]
            c = p.mean((0, 1)); sd = p[..., 0].std()
            if sd < .04: continue
            q = lz[int(y0/hh*h):int(np.ceil((y0+win)/hh*h)), int(x0/ww*w):int(np.ceil((x0+win)/ww*w))]
            if not np.isfinite(q).any(): continue
            th = cv2.resize(p, (8, 8), interpolation=cv2.INTER_AREA); L = p[..., 0]; g = np.hypot(np.diff(L, axis=1)[:-1], np.diff(L, axis=0)[:, :-1]); g = cv2.resize(g, (4, 4), interpolation=cv2.INTER_AREA)
            v = np.concatenate([((th-c)/sd*[1, 2, 2]).ravel()/8, (g/g.mean()).ravel()/8, (c-.5)*[1, 4, 4], [np.log(g.mean()/sd)/2]]).astype(np.float32)
            D.append(v/np.linalg.norm(v)); G.append(float(np.nanmedian(q[np.isfinite(q)]))+np.log(win/(ww/W)/f)); S.append(k); I.append(a); got += 1
            if got == per: break
    D, G, I = np.array(D, np.float32), np.array(G), np.array(I); sid = np.unique(SC, return_inverse=True)[1]; sc = sid[I]; N = len(G); nn = np.zeros(N, np.int64); sim = np.zeros(N, np.float32); print('patches', N, flush=True)
    for a in range(0, N, 256):
        P = D[a:a+256] @ D.T
        for s in np.unique(sc[a:a+256]):
            P[np.ix_(sc[a:a+256] == s, sc == s)] = -9
        nn[a:a+256] = P.argmax(1); sim[a:a+256] = P.max(1)
    np.savez('/private/tmp/claude-501/s/926784174036/scratchpad/lev_graph2.npz', G=G, I=I, scene=sc, nn=nn[None], sim=sim[None], S=np.array(S))


def judge():
    """One look with the tester's frozen dev choices: chosen links k -.10, random links k -.30, image-similarity links k -.50 (seed 0 each)."""
    import test; e = errors(); m = HALF == 'judge'; Z = dict(np.load('graph.npz')); a, b = test.links(Z, 'cross', 1.0); I, G = Z['I'], Z['G'].astype(float)
    for name, k, (p, q) in (('main', -.10, (a, b)), ('random', -.30, test.random_links(Z, a, b, 0)), ('image', -.50, test.image_links(Z, a, b, 0))):
        x = solve(I[p], I[q], G[p]-G[q]); new = e-k*x; mine = score(e, new, m)
        r = lib.judge('other-fields-4', {KEY[i]: e[i] for i in np.flatnonzero(m)}, {KEY[i]: new[i] for i in np.flatnonzero(m)}, note=f'check: {name} links, k {k} frozen on dev')
        print(name, 'k', k, r['macro'], 'own gain', round(float(mine[1]), 2), {f: round(v['gain_pct'], 1) for f, v in r['families'].items()}, 'corr', corr(e, x, m), 'degree>=20', round(float(np.mean(np.bincount(np.r_[I[p], I[q]], minlength=n)[m] >= 20)), 2), flush=True)


def noise():
    """How large b would be if link residuals were independent of the image: image-level size differences are what is left."""
    I, G, a, b, _ = graph(); i, j = I[a], I[b]; e = errors(); res = G[a]-G[b]-(e[i]-e[j]); rng = np.random.default_rng(0)
    print('sd of b0 (errors removed)', round(float(solve(i, j, res).std()), 3), 'sd with the same residuals shuffled between links', round(float(solve(i, j, rng.permutation(res)*rng.choice([-1, 1], len(res))).std()), 3))


def needed():
    """How much smaller the real link residuals (image structure kept) must be before the idea works. Dev half, k fitted on dev, truth used only to separate error from residual."""
    I, G, a, b, _ = graph(); i, j = I[a], I[b]; e = errors(); m = HALF == 'dev'; res = G[a]-G[b]-(e[i]-e[j]); sd = 1.4826*np.median(np.abs(res-np.median(res)))
    for s in (1, .7, .5, .35, .25, .15, .1):
        report(f'real residuals x{s} (link sd {s*sd:.2f})', e, solve(i, j, e[i]-e[j]+s*res), m)


if __name__ == '__main__':
    {'dev': dev, 'inject': inject, 'graph2': graph2, 'judge': judge, 'noise': noise, 'needed': needed}[sys.argv[1]](*sys.argv[2:])
