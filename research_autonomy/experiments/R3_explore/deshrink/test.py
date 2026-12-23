"""Four de-shrinking ideas. `python test.py dev` (tune), `python test.py judge` (frozen, once). Corrections delta add to ln depth: e_new = e + delta."""
import collections, json, os, pickle, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, minimize
from scipy import sparse
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lib

ROWS = pickle.load(open(HERE/'table.pkl', 'rb'))
# Pack rows: p, v (and u for driver-16) over the truth pixel locations (sky excluded), matching how the public sets are reconstructed.
# FULLMAP=1 reproduces the first dev run (whole map, sky included). weak-supervision-3 always uses the whole-map u, as its text says.
for _r in ROWS:
    _r['u_full'] = _r['u']
    if 'p_t' in _r and not os.environ.get('FULLMAP'):
        _r['p'], _r['v'], _r['u'] = _r['p_t'], _r['v_t'], _r['u_t']
FAMS = ['ETH3D', 'ARKit', 'AV2', 'NYUv2', 'KITTI', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
PACKF = ['ETH3D', 'ARKit', 'AV2']


def kind(r):
    if r['sub'] in ('ETH3D-indoor', 'ARKitScenes-video', 'NYUv2', 'iBims-1', 'HAMMER'):
        return 'in'
    if r['sub'] == 'DIODE':
        return 'in' if 'indoor' in r['scene'] else 'out'
    return 'out'


def col(R, k):
    return np.array([r[k] for r in R], float)


def weights(R, by_family=True):
    """Equal weight per family (optional), per scene within it, images share their scene's weight."""
    n = collections.Counter((r['fam'], r['scene']) for r in R); s = collections.Counter(f for f, _ in n)
    w = np.array([1/n[r['fam'], r['scene']]/(s[r['fam']] if by_family else 1) for r in R])
    return w/w.sum()


def lad(X, y, w):
    """argmin sum w |y - X b| (LP, exact)."""
    n, q = X.shape; I = sparse.identity(n)
    A = sparse.vstack([sparse.hstack([sparse.csr_matrix(X), -I]), sparse.hstack([sparse.csr_matrix(-X), -I])]).tocsr()
    res = linprog(np.r_[np.zeros(q), w], A_ub=A, b_ub=np.r_[y, -y], bounds=[(None, None)]*q+[(0, None)]*n, method='highs')
    assert res.status == 0, res.message
    return res.x[:q]


def fit_const(R, **kw):
    R = [r for r in R if np.isfinite(r['p'])]; c = lad(np.ones((len(R), 1)), -col(R, 'e'), weights(R, **kw))[0]
    return lambda T: np.full(len(T), c), dict(c=float(c))


def fit_lin(R, key='p', **kw):
    R = [r for r in R if np.isfinite(r[key])]; p = col(R, key); b = lad(np.c_[np.ones(len(R)), p], -col(R, 'e'), weights(R, **kw))
    return lambda T: b[0]+b[1]*col(T, key), dict(c=float(b[1]), mu0_m=float(np.exp(-b[0]/b[1])) if abs(b[1]) > 1e-6 else None, c0=float(b[0]))


def fit_dis(R, clip, vkey='v'):
    """delta = clip(k v (p - mu0)); k, mu0 by grid then Nelder-Mead on the weighted L1."""
    p, v, e, w = col(R, 'p'), col(R, vkey), col(R, 'e'), weights(R)
    loss = lambda k, mu: float(w@np.abs(e+np.clip(k*v*(p-mu), -clip, clip)))
    ks = np.r_[-np.geomspace(.1, 1000, 80)[::-1], 0, np.geomspace(.1, 1000, 80)]; mus = np.linspace(np.log(.3), np.log(100), 120)
    G = np.array([np.abs(e[None]+np.clip(ks[:, None]*(v*(p-mu))[None], -clip, clip))@w for mu in mus])
    i, j = np.unravel_index(np.argmin(G), G.shape)
    res = minimize(lambda x: loss(*x), [ks[j], mus[i]], method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-9, maxiter=2000))
    k, mu = res.x if res.fun <= G[i, j] else (ks[j], mus[i])
    return lambda T: np.clip(k*col(T, vkey)*(col(T, 'p')-mu), -clip, clip), dict(k=float(k), mu0_m=float(np.exp(mu)))


def shuffled(seed):
    """v permuted among the images of a family (within a half)."""
    rng = np.random.default_rng(seed); G = collections.defaultdict(list)
    for r in ROWS:
        G[r['fam'], r['half']].append(r)
    for R in G.values():
        for r, v in zip(R, rng.permutation([r['v'] for r in R])):
            r['vs'] = float(v)


def lofo(fit, half, fams=FAMS, rows=ROWS, by_type=False):
    """Fit on the dev half of the other families, predict `half` of the held-out family."""
    base, new, par = {}, {}, {}
    for f in fams:
        for t in (('in', 'out') if by_type else (None,)):
            tr = [r for r in rows if r['half'] == 'dev' and r['fam'] != f and r['fam'] in fams and (t is None or kind(r) == t)]
            te = [r for r in rows if r['half'] == half and r['fam'] == f and (t is None or kind(r) == t)]
            if not te:
                continue
            g, par[f if t is None else f'{f}/{t}'] = fit(tr)
            for r, d in zip(te, g(te)):
                k = (f, r['scene'], r['image'])
                base[k] = r['e']; new[k] = r['e']+d if np.isfinite(d) else np.nan
    return base, new, par


def keyed(E):
    """compare/judge use k[:2] for the half check: the pack ETH3D family is already named ETH3D there; rename the short names back."""
    n = {'ARKit': 'ARKitScenes-video', 'AV2': 'Argoverse2'}
    return {(n.get(k[0], k[0]), k[1], k[2]): v for k, v in E.items()}


def show(tag, r):
    m = r['macro']
    print(f"{tag:22s} base {m['base']:.4f} new {m['new']:.4f} gain {m['gain_pct']:+.1f} [{m['ci'][0]:+.1f}, {m['ci'][1]:+.1f}] scenes {m['scenes']} fail {r['failures']}")
    print('    '+'  '.join(f"{f} {v['gain_pct']:+.1f} ({v['base']:.3f}>{v['new']:.3f}, {v['scenes']})" for f, v in r['families'].items()))


def slope(R, xk, yf, fe=True, draws=2000, seed=0):
    """Weighted OLS slope of yf(row) on row[xk], scene bootstrap; fe removes each family's mean."""
    R = [r for r in R if np.isfinite(r[xk])]
    S = collections.defaultdict(list)
    for r in R:
        S[r['fam'], r['scene']].append((r[xk], yf(r)))
    fams = sorted({f for f, _ in S})
    A = {f: np.array([np.mean([(1, x, y, x*x, x*y) for x, y in v], 0) for (g, _), v in S.items() if g == f]) for f in fams}

    def fit(M):   # M: (F, ..., 5) family mean moments
        if not fe:
            M = M.mean(0, keepdims=True)
        sxx = (M[..., 3]-M[..., 1]**2).sum(0); sxy = (M[..., 4]-M[..., 1]*M[..., 2]).sum(0)
        return sxy/sxx
    rng = np.random.default_rng(seed)
    point = fit(np.array([a.mean(0) for a in A.values()]))
    boot = fit(np.array([a[rng.integers(0, len(a), (draws, len(a)))].mean(1) for a in A.values()]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(slope=float(point), ci=[float(lo), float(hi)], scenes=sum(map(len, A.values())), images=len(R))


def slopes(half):
    R = [r for r in ROWS if r['half'] == half]; out = {}
    print(f'-- {half}: step 1 of error-model-2, ln median truth on p')
    for name, sel in [(f, [r for r in R if r['fam'] == f]) for f in PACKF]+[('pooled', [r for r in R if r['fam'] in PACKF])]:
        out['em2 '+name] = slope(sel, 'p', lambda r: r['lt'])
        out['em2 sens(p-e) '+name] = slope(sel, 'p', lambda r: r['p']-r['e'])
    print(f'-- {half}: driver-16, truth-equivalent (u - e) on u within scene type')
    for t in ('in', 'out'):
        sel = [r for r in R if kind(r) == t]
        out[f'd16 {t} literal'] = slope(sel, 'u', lambda r: r['u']-r['e'], fe=False)
        out[f'd16 {t} familyFE'] = slope(sel, 'u', lambda r: r['u']-r['e'])
    for k, v in out.items():
        print(f"  {k:28s} {v['slope']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] scenes {v['scenes']}")
    return out


# ---- weak-supervision-3: g(u) = a w softplus((u0-u)/w), subtracted ----
def g_curve(u, a, u0, w):
    return a*w*np.logaddexp(0, (u0-u)/w)


def fit_curve(R, key_e='e'):
    u, e, W = col(R, 'u'), col(R, key_e), weights(R, by_family=False)
    loss = lambda x: float(W@np.abs(e-g_curve(u, x[0], x[1], x[2]))) if (np.log(.2) <= x[1] <= np.log(50) and .05 <= x[2] <= 2 and abs(x[0]) <= 1) else 9.
    starts = [(a, u0, w) for a in (-.2, -.05, .05, .2, .5) for u0 in np.log([.7, 1.5, 3, 6, 15]) for w in (.1, .4, 1)]
    best = sorted(starts, key=loss)[:8]
    res = min((minimize(loss, s, method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-10, maxiter=4000)) for s in best), key=lambda r: r.fun)
    a, u0, w = res.x
    return lambda T: -g_curve(col(T, 'u'), a, u0, w), dict(a=float(a), onset_m=float(np.exp(u0)), w=float(w))


def ws3(half, mode):
    """Leave one of the four pack families out (ETH3D indoor and outdoor are held out together)."""
    R = [dict(r, fam=r['sub'], u=r['u_full']) for r in ROWS if r['fam'] in PACKF]
    folds = {'ARKitScenes-video': ('ARKitScenes-video',), 'ETH3D-indoor': ('ETH3D-indoor', 'ETH3D-outdoor'), 'ETH3D-outdoor': ('ETH3D-indoor', 'ETH3D-outdoor'), 'Argoverse2': ('Argoverse2',)}
    base, new, par = {}, {}, {}
    for f, held in folds.items():
        tr = [r for r in R if r['half'] == 'dev' and r['fam'] not in held]
        if mode == 'focus':   # fitting truth replaced by one central distance with 10% noise
            rng = np.random.default_rng(0)
            tr = [dict(r, e=r['ce']-rng.normal(0, .1)) for r in tr]
        fit = {'curve': fit_curve, 'focus': fit_curve, 'const': lambda x: fit_const(x, by_family=False), 'linear': lambda x: fit_lin(x, key='u', by_family=False)}[mode]
        g, par[f] = fit(tr)
        te = [r for r in R if r['half'] == half and r['fam'] == f]
        for r, d in zip(te, g(te)):
            k = (f, r['scene'], r['image']); base[k] = r['e']; new[k] = r['e']+d
    return base, new, par


METHODS = {
    'em2 disagreement': (lambda R: fit_dis(R, .15), {}),
    'c1 disagreement': (lambda R: fit_dis(R, .4), {}),
    'constant': (fit_const, {}),
    'stretch (no s2)': (fit_lin, {}),
    'c1 shuffled v': (lambda R: fit_dis(R, .4, 'vs'), {}),
    'em2 shuffled v': (lambda R: fit_dis(R, .15, 'vs'), {}),
    'd16 stretch by type': (lambda R: fit_lin(R, key='u'), dict(by_type=True)),
    'd16 const by type': (fit_const, dict(by_type=True)),
}


def main(half):
    out = {'slopes': slopes(half)}
    shuffled(0)
    for name, (fit, kw) in METHODS.items():
        base, new, par = lofo(fit, half, **kw)
        base, new = keyed(base), keyed(new)
        out[name] = dict(params=par, base=base, new=new)
    for f in ('curve', 'constant', 'linear', 'focus'):
        base, new, par = ws3(half, 'const' if f == 'constant' else f)
        out['ws3 '+f] = dict(params=par, base=base, new=new)
    return out
