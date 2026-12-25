"""Point 1: which sideways misfit moves the median truth of a photo by the size that matters? Uses depth maps of photos that the sample leaves out; opens no photo's colours, runs no model.
usage: python size.py <data dir> <out json> [set ...]
       python size.py along <data dir> <out json> [set ...]
       python size.py units <size json> <along json> <units json> <data dir>
The filed depth points are moved over the photo by a known amount; at the place where a point lands, the unmoved map says what is right there. d = ln(moved / right).
turn:  every point moves by the same number of pixels (a camera turned by a little).
shift: near points move more, px = f * t / depth (a camera that stands a little beside its filed place); its size is told as the px at the photo's median depth.
Push = move of a photo's median ln(model / truth) if a model scatters by 10% inside the photo: the m with mean of Phi((m - d) / .1) = 1/2. 'clean' = median of d, a model without scatter.
The reading of the unmoved points is taken off. Scatter = standard deviation of the push over photos and eight directions: what the misfit does to the truth from place to place if every place has it in a direction of its own. same = the scatter if every place has the same misfit, up or down.
along: a camera that stands T metres behind (+) or before (-) its filed place, along the view, as a photo taken late while driving straight: things spread from or draw towards the picture centre, and the depth itself is off by T. Told as T and as the px by which the outlines move."""
import json
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from scipy.stats import norm

import geo
import sample

# scatter of the truth from place to place that alone gives the whole place part: experiments/X6_claim1/after_misfit/review_fairness.md, section 5
MATTERS = {'DDAD': .034, 'RELLIS-3D': .039, 'ETH3D': .041, 'KITTI': .046, 'DIODE': .047, 'NYUv2': .053, 'FIORD': .076, 'iBims-1': .13, 'HAMMER': .15, 'ZEDD': .29}
SPARSE = {'DDAD', 'KITTI', 'RELLIS-3D'}; PX = 1, 2, 4, 8, 16, 32, 64, 96; PHOTOS = 24; N = 20000; SCATTER = .1; CAP = .015
FAR = .0025, .005, .01, .02, .03, .04, .06, .08, .12, .16, .25, .35          # T as a share of the set's median depth
LIMIT = .03/9                   # READER.txt: below 3% of the width of an enlarged box (a ninth of the photo's width) a misfit is called right


def reader(d, sparse):
    """-> function (points q (n, 2)) -> right depth there, nan where the map has none."""
    v, u = np.nonzero(d > 0); z = d[v, u]; h, w = d.shape
    if not sparse:
        def f(q):
            x, y = np.rint(q[:, 0]).astype(int), np.rint(q[:, 1]).astype(int); ok = (x >= 0) & (x < w) & (y >= 0) & (y < h); o = np.full(len(q), np.nan); o[ok] = d[y[ok], x[ok]]; o[o == 0] = np.nan; return o
        return f
    X = np.stack([u, v], 1).astype(float); T = cKDTree(X); gap = np.median(T.query(X[::7], 9)[0][:, -1])

    def g(q):
        r, j = T.query(q, 9); own = r < 1e-6; W = 1/z[j]; s = (~own & (abs(W/np.median(W, 1)[:, None]-1) < .2)).astype(float)[..., None]           # a plane in 1/depth through the neighbours of about the same depth, the point itself left out
        A = np.concatenate([(X[j]-q[:, None])/gap, np.ones(j.shape+(1,))], -1)*s; M = np.linalg.inv(np.einsum('nki,nkj->nij', A, A)+1e-6*np.eye(3)); w0 = np.einsum('ni,nki,nk->n', M[:, 2], A, W)
        ok = (s.sum((1, 2)) >= 5) & (r[:, -1] < 3*gap) & (w0 > 0) & (M[:, 2, 2] < 1); return np.where(ok, 1/np.where(ok, w0, 1), np.nan)
    return g


def move(u, v, z, f, kind, px, deg, zm):
    """New pixels of the points. px at the median depth zm for a shift."""
    k = px*(np.ones_like(z) if kind == 'turn' else zm/z); a = np.deg2rad(deg); return np.stack([u+k*np.cos(a), v+k*np.sin(a)], 1)


def nearest_wins(q, z, cell):
    """Where several moved points land in one cell, only the nearest is seen."""
    c = np.floor(q/cell).astype(np.int64); key = c[:, 0]*1000003+c[:, 1]; o = np.lexsort((z, key)); k = key[o]; first = np.r_[True, k[1:] != k[:-1]]; low = z[o][first][np.cumsum(first)-1]; keep = np.zeros(len(z), bool); keep[o] = z[o] <= low*1.1; return keep


def push(d):
    d = d[np.isfinite(d)]
    if len(d) < 200:
        return np.nan, np.nan
    d = d if len(d) < 4000 else d[::len(d)//4000]; g = lambda m: norm.cdf((m-d)/SCATTER).mean()-.5; return brentq(g, d.min()-1, d.max()+1, xtol=1e-5), float(np.median(d))


def one(a):
    data, s, row = a; z = np.load(f"{data}/{sample.DIRS[s]}/{row['npz']}"); d, K = z['depth'].astype(float), z['K']; v, u = np.nonzero(d > 0); D = d[v, u]; zm = float(np.median(D)); f = float(K[0, 0]); R = reader(d, s in SPARSE)
    i = np.random.default_rng(0).permutation(len(D))[:N]; o = {}; o['zero'] = push(np.log(D[i]/R(np.stack([u[i]+.01, v[i]], 1).astype(float))))           # reading of the unmoved points: nought but for plants and fences
    for kind in ('turn', 'shift'):
        for px in PX:
            for deg in range(0, 360, 45):
                if kind == 'shift' and s not in SPARSE:           # dense maps: near points may land on far ones, only the nearest is seen
                    q = move(u, v, D, f, kind, px, deg, zm); k = nearest_wins(q, D, 1.); q, e = q[k], D[k]; j = np.random.default_rng(1).permutation(len(e))[:N]; q, e = q[j], e[j]
                else:
                    q, e = move(u[i], v[i], D[i], f, kind, px, deg, zm), D[i]
                o[f'{kind} {px} {deg}'] = tuple(a-b for a, b in zip(push(np.log(e/R(q))), o['zero']))
    return dict(id=row['id'], median=zm, near=float(np.quantile(D, .25)), push=o)


def one_along(a):
    data, s, row, TT = a; z = np.load(f"{data}/{sample.DIRS[s]}/{row['npz']}"); d, K = z['depth'].astype(float), z['K']; v, u = np.nonzero(d > 0); D = d[v, u]; p = np.stack([u, v], 1).astype(float); c = K[:2, 2].astype(float); R = reader(d, s in SPARSE); y, m = [], []; Q, _, near, _ = geo.outline(d, s in SPARSE)
    for T in TT:
        for t in (T, -T):
            k = D+t > .3*D; q, e = c+(p[k]-c)*(D[k]/(D[k]+t))[:, None], D[k]+t
            if s not in SPARSE and len(e):
                k = nearest_wins(q, e, 1.); q, e = q[k], e[k]
            j = np.random.default_rng(1).permutation(len(e))[:N]; y.append(push(np.log(e[j]/R(q[j])))[0] if len(j) else np.nan)
        m.append(float(np.median(np.linalg.norm((Q-c)*(near/(near+T)-1)[:, None], axis=1))) if len(near) > 30 else np.nan)
    return float(np.median(D)), y, m


def left(data, s):
    Q = sample.left_out(data, s, True)[:PHOTOS]; have = {r['id'] for r in Q}; Q += [r for r in sample.left_out(data, s) if r['id'] not in have][:PHOTOS-len(Q)]; assert not {r['id'] for r in Q} & {r['id'] for r, _, _ in sample.choose(sample.index(data, s), s)}; return Q


def along(data, out, sets):
    O = []
    with Pool(8) as P:
        for s in sets:
            Q = left(data, s); zm = float(np.median([x[0] for x in P.map(one_along, [(data, s, r, ()) for r in Q], 1)])); TT = [f*zm for f in FAR]; A = P.map(one_along, [(data, s, r, TT) for r in Q], 1); y = [float(x) for x in np.nanstd(np.array([a[1] for a in A]).reshape(len(Q), len(TT), 2), (0, 2))]; m = [float(x) for x in np.nanmedian([a[2] for a in A], 0)]; T = cross(TT, y, MATTERS[s]); O.append(dict(set=s, photos=len(Q), matters=MATTERS[s], median=zm, metres=TT, scatter=y, px=m, needed=T, needed_px=cross(m, y, MATTERS[s]))); json.dump(O, open(out, 'w'), indent=1); print(s, 'S', MATTERS[s], 'median depth', round(zm, 2), 'S at', T and round(T, 2), 'm, outlines then move', O[-1]['needed_px'], 'px | scatter', np.round(y, 3).tolist(), 'px', np.round(m, 1).tolist(), flush=True)
    return 0


def cross(px, y, want):
    """Smallest px at which y reaches want, straight line in log px; None = never up to the largest."""
    for k in range(len(px)):
        if y[k] >= want:
            return float(px[k]) if k == 0 else float(np.exp(np.interp(want, [y[k-1], y[k]], np.log([px[k-1], px[k]]))))


def table(s, Q):
    o = dict(set=s, photos=len(Q), matters=MATTERS[s], zero=float(np.nanstd([q['push']['zero'][0] for q in Q])))
    for kind in ('turn', 'shift'):
        for n, c in (('push', 0), ('clean', 1)):
            A = np.array([[[q['push'][f'{kind} {p} {g}'][c] for g in range(0, 360, 45)] for q in Q] for p in PX]); y = [float(np.nanstd(a)) for a in A]; o[f'{kind} {n}'] = dict(scatter=y, up_down=[float(np.nanstd(a[:, [2, 6]])) for a in A], left_right=[float(np.nanstd(a[:, [0, 4]])) for a in A], same=[float(np.nanstd(a, 0)[[2, 6]].mean()) for a in A], lost=[float(np.isnan(a).mean()) for a in A], px=cross(PX, y, MATTERS[s]))
    o['near_over_median'] = float(np.median([q['median']/q['near'] for q in Q])); return o


def units(src, src_along, out, data):
    """Also, for the words of SPEC.md: limit = px that a reader calls right, and what share of the place part they could give; common = share if all places had one misfit of size 1; quarter = up-down px that give a quarter; along = metres and px along the view that give all.
    Size 1 of the planted faults, in px: the up-down misfit that matters, but never more than 1.5% of the photo's width (a larger one nobody can miss). turn: px of every point; shift: px at the depth of the near quarter."""
    O = []; B = {t['set']: t for t in json.load(open(src_along))}
    for t in json.load(open(src)):
        r = sample.left_out(data, t['set'])[0]; w = int(np.load(f"{data}/{sample.DIRS[t['set']]}/{r['npz']}")['depth'].shape[1]); o = dict(set=t['set'], width=w, matters=t['matters'], unit={}, needed={}, scatter={}, share={}); cap = CAP*w
        for kind, k in (('turn', 1.), ('shift', t['near_over_median'])):
            y = t[f'{kind} push']['up_down']; px = [k*p for p in PX]; need = cross(px, y, t['matters']); u = min(cap, need or cap); s = float(np.interp(np.log(u), np.log(px), y)); o['unit'][kind] = round(u, 1); o['needed'][kind] = need and round(need, 1); o['scatter'][kind] = round(s, 4); o['share'][kind] = round((s/t['matters'])**2, 3); o.setdefault('same', {})[kind] = round(float(np.interp(np.log(u), np.log(px), t[f'{kind} push']['same'])), 4)
        y = t['turn push']['up_down']; o['limit'] = dict(px=round(LIMIT*w, 1), share=round(float(np.interp(np.log(LIMIT*w), np.log(PX), y)/t['matters'])**2, 3)); o['common'] = round((o['same']['turn']/t['matters'])**2, 3); q = cross(PX, y, t['matters']/2); o['quarter'] = q and round(q, 1); a = B[t['set']]; o['along'] = dict(metres=a['needed'] and round(a['needed'], 2), px=a['needed_px'] and round(a['needed_px'], 1)); O.append(o); print(o)
    json.dump(O, open(out, 'w'), indent=1); return 0


def main(argc, *argv):
    if argv[1] == 'units':
        return units(*argv[2:6])
    if argv[1] == 'along':
        return along(argv[2], argv[3], argv[4:] or list(sample.DIRS))
    data, out = argv[1:3]; sets = argv[3:] or list(sample.DIRS); O = []
    with Pool(8) as P:
        for s in sets:
            Q = left(data, s); t = table(s, P.map(one, [(data, s, r) for r in Q], 1)); O.append(t); json.dump(O, open(out, 'w'), indent=1)
            for kind in ('turn', 'shift'):
                print(f"{s:10s} {kind:5s} matters {t['matters']:.3f} | zero {t['zero']:.3f} | scatter at px {PX}: "+' '.join(f'{x:.3f}' for x in t[f'{kind} push']['scatter'])+f" | reached at {t[f'{kind} push']['px']} px, model without scatter {t[f'{kind} clean']['px']} | up-down "+' '.join(f'{x:.3f}' for x in t[f'{kind} push']['up_down'])+' | the same up or down everywhere '+' '.join(f'{x:.3f}' for x in t[f'{kind} push']['same'])+' | left-right '+' '.join(f'{x:.3f}' for x in t[f'{kind} push']['left_right']), flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
