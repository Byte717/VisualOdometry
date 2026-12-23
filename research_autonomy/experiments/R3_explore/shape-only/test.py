"""physics-1 step 0: metric scale from plane heights (closed form). usage: test.py dev | judge"""
import collections, json, pickle, sys, zlib
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lib

CACHE = lib.SCRATCH/'shape-only/features.pkl'
KINDS = ['cam', 'plane', 'ceil']
N_PTS, ITERS, TAU, MIN_FRAC, MAX_PLANES = 4000, 300, .02, .05, 8
UP_DEG, PAR_DEG, MIN_REL = 45., 12., .15
BW_MIN, FLOOR = .08, 1e-3
GRID = np.arange(-1.0, 1.0001, .002)
KS = [.25, 1., 4., 16., 64.]


def planes(P, rng):
    """Sequential RANSAC in inverse depth, 1/Z = a*x + b*y + c. P is Nx3 in camera coords. -> [(normal to camera, distance, centroid, fraction)]"""
    N = len(P); rest = np.arange(N); out = []
    A = P/P[:, 2:3]; A[:, 2] = 1; inv = 1/P[:, 2]
    while len(rest) >= max(3, MIN_FRAC*N) and len(out) < MAX_PLANES:
        S = rest[rng.integers(0, len(rest), (ITERS, 3))]
        M = A[S]; ok = np.abs(np.linalg.det(M)) > 1e-9
        if not ok.any():
            break
        abc = np.linalg.solve(M[ok], inv[S[ok]][..., None])[..., 0]
        inl = np.abs((A[rest]@abc.T)*P[rest, 2:3]-1) < TAU
        best = inl[:, inl.sum(0).argmax()]
        for _ in range(2):
            if best.sum() < 3:
                break
            idx = rest[best]; w = P[idx, 2]
            c = np.linalg.lstsq(A[idx]*w[:, None], np.ones(len(idx)), rcond=None)[0]
            best = np.abs((A[rest]@c)*P[rest, 2]-1) < TAU
        if best.sum() < MIN_FRAC*N:
            break
        n = np.linalg.norm(c)
        out.append((-c/n, 1/n, P[rest[best]].mean(0), best.sum()/N)); rest = rest[~best]
    return out


def heights(P, seed):
    """-> {kind: [ln height]}; empty if no support plane."""
    pl = planes(P, np.random.default_rng(seed)); imup = np.array([0., -1., 0.])
    sup = [p for p in pl if p[0]@imup > np.cos(np.radians(UP_DEG))]
    if not sup:
        return {}
    s = max(sup, key=lambda p: p[1]); up = s[0]; hcam = s[1]
    H = {'cam': [float(np.log(hcam))]}
    for p in pl:
        if p is s or abs(p[0]@up) < np.cos(np.radians(PAR_DEG)):
            continue
        h = up@p[2]+hcam  # height of the plane centroid above the support
        if h < MIN_REL*hcam:
            continue
        above_cam = up@p[2] > 0
        if above_cam and p[0]@up > 0:
            continue
        H.setdefault('ceil' if above_cam else 'plane', []).append(float(np.log(h)))
    return H


def backproject(u, v, z, fx, fy, cx, cy):
    return np.stack([(u-cx)/fx*z, (v-cy)/fy*z, z], 1)


def features():
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    out = []
    for d in lib.VIDEO:
        recs = lib.records(d)
        for r in lib.pack(d, 'all'):
            z = r.load(); seed = zlib.crc32(r['id'].encode()); uvz = z['truth_uvz'].astype(float); K = z['K']; H0, W0 = z['hw']
            # truth geometry, true K
            t = uvz[np.isfinite(uvz[:, 2]) & (uvz[:, 2] > 0)]
            Pt = backproject(t[:, 0]*W0, t[:, 1]*H0, t[:, 2], K[0, 0], K[1, 1], K[0, 2], K[1, 2])
            # ensemble no-focal depth with the members' own (geometric mean) focal, centred principal point
            L = lib.ensemble(z, 'U'); h, w = L.shape
            fovs = [recs[m][r['id'], 'U']['fov'] for m in lib.ENS]
            f = float(np.exp(np.mean([np.log(w/2/np.tan(np.radians(x)/2)) for x in fovs])))
            v, u = np.mgrid[0:h, 0:w]; u = u.ravel()+.5; v = v.ravel()+.5; Z = np.exp(L.astype(float)).ravel()
            idx = np.flatnonzero(np.isfinite(Z) & (Z > 0))
            idx = np.random.default_rng(seed).choice(idx, min(N_PTS, len(idx)), replace=False)
            Pp = backproject(u[idx], v[idx], Z[idx], f, f, w/2, h/2)
            out.append(dict(key=(r['family'], r['scene'], r['id']), half=r['half'],
                            e=lib.err(L, uvz),
                            var=float(np.var([np.nanmedian(np.log(z[f'{m}_U'].astype(np.float32))) for m in lib.ENS], ddof=1)),
                            lnmed_pred=float(np.nanmedian(L)), lnmed_truth=float(np.log(np.median(t[:, 2]))),
                            truth=heights(Pt, seed), pred=heights(Pp, seed)))
        print('features done', d, flush=True)
    CACHE.parent.mkdir(exist_ok=True); CACHE.write_bytes(pickle.dumps(out))
    return out


class Priors:
    """Scene-equal KDEs from TRUTH (and signed ensemble e) of the other scenes. mode: loso or lofo."""
    def __init__(self, F, mode):
        self.F, self.mode, self.memo = F, mode, {}

    def __call__(self, key):
        g = key[:2] if self.mode == 'loso' else key[:1]
        if g in self.memo:
            return self.memo[g]
        O = [x for x in self.F if x['key'][:len(g)] != g]
        out = {}
        for k in KINDS+['lnmed']:
            vals = [(x['key'][:2], [x['lnmed_truth']] if k == 'lnmed' else x['truth'].get(k, [])) for x in O]
            n = collections.Counter(s for s, v in vals for _ in v)
            x = np.array([a for _, v in vals for a in v]); w = np.array([1/n[s] for s, v in vals for _ in v]); w /= w.sum()
            sd = np.sqrt(w@(x-w@x)**2); bw = max(BW_MIN, 1.06*sd*(1/(w**2).sum())**-.2)
            grid = np.arange(x.min()-1, x.max()+1, .01)
            dens = sum(wi*np.exp(-.5*((grid-xi)/bw)**2) for xi, wi in zip(x, w))/(bw*np.sqrt(2*np.pi))
            out[k] = (grid, dens)
        # constant for the shape-free control: median predicted ln height per kind over the other scenes
        out['const'] = {k: float(np.median([a for x in O for a in x['pred'].get(k, [])])) for k in KINDS}
        sc = collections.defaultdict(list)
        for x in O:
            sc[x['key'][:2]].append(x['e'])
        fam = collections.defaultdict(list)
        for s, v in sc.items():
            fam[s[0]].append(np.mean(v))
        out['offset'] = float(np.mean([np.mean(v) for v in fam.values()]))
        self.memo[g] = out
        return out


def loglik(P, H):
    ll = np.zeros(len(GRID))
    for k, v in H.items():
        grid, dens = P[k]
        for a in v:
            ll += np.log(np.interp(a-GRID, grid, dens, left=0, right=0)+FLOOR)
    return ll


def estimate(F, mode, method, k=None):
    """d per image (0 = abstain). method: heights, const, lnmed, offset, flat (height only, no d prior)."""
    pri = Priors(F, mode)
    def one(x):
        P = pri(x['key'])
        if method == 'offset':
            return P['offset']
        H = {'lnmed': [x['lnmed_pred']]} if method == 'lnmed' else x['pred']
        if method == 'const':
            H = {kd: [P['const'][kd]]*len(v) for kd, v in H.items()}
        if not H:
            return 0.
        ll = loglik(P, H)
        if method != 'flat':
            ll = ll-GRID**2/(2*max(k*x['var'], 1e-6))
        return float(GRID[ll.argmax()])
    return one


def apply(F, sub, mode, method, k=None):
    one = estimate(F, mode, method, k)
    return {x['key']: x['e']-one(x) for x in sub}


def base_of(sub):
    return {x['key']: x['e'] for x in sub}


def show(name, r):
    f = lambda a: f"{a['base']:.4f}->{a['new']:.4f} {a['gain_pct']:+.1f}% [{a['ci'][0]:+.1f},{a['ci'][1]:+.1f}] n={a['scenes']}"
    print(f'{name:14s} macro {f(r["macro"])}')
    for k, v in r['families'].items():
        print(f'{"":14s} {k:18s} {f(v)}')


def corr(sub, flat):
    out = {}
    for fam in [None]+sorted({x['key'][0] for x in sub}):
        S = [x for x in sub if x['pred'] and fam in (None, x['key'][0])]
        e = np.array([x['e'] for x in S]); w = np.array([flat[x['key']] for x in S])
        out[fam or 'pooled'] = dict(n=len(S), r=float(np.corrcoef(e, w)[0, 1]), sd_witness=float(w.std()), sd_e=float(e.std()), mean_abs_witness=float(np.abs(w).mean()))
    return out


def spread(sub):
    out = {}
    for fam in sorted({x['key'][0] for x in sub}):
        S = [x for x in sub if x['key'][0] == fam]
        o = dict(images=len(S), scenes=len({x['key'][1] for x in S}), truth_support=sum(bool(x['truth']) for x in S), pred_support=sum(bool(x['pred']) for x in S))
        for k in KINDS:
            v = np.array([a for x in S for a in x['truth'].get(k, [])])
            if len(v) > 2:
                o[k] = dict(n=len(v), median_m=float(np.exp(np.median(v))), sd_ln=float(v.std()))
        v = np.array([x['lnmed_truth'] for x in S]); o['lnmed'] = dict(sd_ln=float(v.std()))
        # error of predicted camera height against true, both support found
        d = np.array([x['pred']['cam'][0]-x['truth']['cam'][0] for x in S if x['pred'] and x['truth']])
        e = np.array([x['e'] for x in S if x['pred'] and x['truth']])
        if len(d) > 2:
            o['cam_height_logerr'] = dict(n=len(d), median=float(np.median(d)), median_abs=float(np.median(np.abs(d))), corr_with_e=float(np.corrcoef(d, e)[0, 1]))
        out[fam] = o
    return out


def main():
    half = sys.argv[1]; F = features(); sub = [x for x in F if x['half'] == half]; base = base_of(sub)
    res = dict(half=half, spread=spread(sub))
    if half == 'dev':
        score = lambda m, mode='loso': {k: lib.compare(base, apply(F, sub, mode, m, k)) for k in KS}
        tune = {m: score(m) for m in ['heights', 'lnmed']}
        best = {m: min(KS, key=lambda k: tune[m][k]['macro']['new']) for m in tune}
        for m in tune:
            print(m, {k: round(v['macro']['new'], 4) for k, v in tune[m].items()}, 'best', best[m])
        (Path(__file__).parent/'frozen_k.json').write_text(json.dumps(best))
    else:
        best = json.loads((Path(__file__).parent/'frozen_k.json').read_text())
    runs = [('heights', 'loso', 'heights', best['heights'], 'main: heights, LOSO'),
            ('const_shape', 'loso', 'const', best['heights'], 'control: same formula fed constant heights'),
            ('offset', 'loso', 'offset', None, 'control: constant offset from other scenes'),
            ('lnmed_shrink', 'loso', 'lnmed', best['lnmed'], 'control: shrinkage on ln median depth'),
            ('heights_lofo', 'lofo', 'heights', best['heights'], 'secondary: heights, leave one family out')]
    new = {}
    for name, mode, m, k, note in runs:
        new[name] = apply(F, sub, mode, m, k)
        res[name] = lib.judge('physics-1', base, new[name], note) if half == 'judge' else lib.compare(base, new[name])
        show(name, res[name])
    res['heights_vs_control'] = {c: lib.compare(new[c], new['heights']) for c in ['const_shape', 'offset', 'lnmed_shrink']}
    for c, v in res['heights_vs_control'].items():
        show('vs '+c, v)
    flat = apply(F, sub, 'loso', 'flat')
    res['corr_height_only_error_vs_e'] = corr(sub, flat)
    res['height_only'] = lib.compare(base, flat); show('height_only', res['height_only'])
    res['k'] = best
    print(json.dumps(res['spread'], indent=1)); print(json.dumps(res['corr_height_only_error_vs_e'], indent=1))
    (Path(__file__).parent/f'result_{half}.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
