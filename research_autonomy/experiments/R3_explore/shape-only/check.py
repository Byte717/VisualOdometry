"""Second-agent check of physics-1 step 0. Own plane finder, own prior, own fusion; scoring through lib. usage: check.py dev | judge
Support rules: 'far' = tester (farthest plane within 45 deg of image-up); 'low' = corrected (gravity = largest up-facing plane, support = lowest plane parallel to it)."""
import collections, json, pickle, sys, zlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lib

CACHE = lib.SCRATCH/'shape-only-check/planes.pkl'
D = np.arange(-1, 1.0001, .005)
KS = [.01, .03, .1, .25, 1., 4.]
cosd = lambda a: np.cos(np.radians(a))


def find_planes(P, rng, iters=250, tau=.02, frac=.05, most=8):
    """Planes n.X = q through 3 random points; inlier if the ray hits the plane within 2% of the point's depth."""
    N, left, out = len(P), P, []
    while len(left) >= frac*N and len(out) < most:
        a, b, c = (left[rng.integers(0, len(left), iters)] for _ in range(3))
        n = np.cross(b-a, c-a); q = (n*a).sum(1); ok = np.abs(q) > 1e-9
        if not ok.any():
            break
        m = n[ok]/q[ok][:, None]                       # m.X = 1, so predicted/true depth = 1/(m.X)
        good = np.abs(left@m.T-1) < tau; best = good[:, good.sum(0).argmax()]
        for _ in range(2):
            if best.sum() < 3:
                break
            fit = np.linalg.lstsq(left[best], np.ones(best.sum()), rcond=None)[0]; best = np.abs(left@fit-1) < tau
        if best.sum() < frac*N:
            break
        s = np.linalg.norm(fit); out.append((-fit/s, 1/s, left[best].mean(0), best.sum()/N)); left = left[~best]
    return out


def build():
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    F = []
    for d in lib.VIDEO:
        rec = lib.records(d)
        for r in lib.pack(d, 'all'):
            z = r.load(); rng = np.random.default_rng(zlib.crc32(('check'+r['id']).encode())); t = z['truth_uvz'].astype(float); t = t[t[:, 2] > 0]; H, W = z['hw']
            true = (np.c_[t[:, 0]*W, t[:, 1]*H, np.ones(len(t))]@np.linalg.inv(z['K'].astype(float)).T)*t[:, 2:]
            L = lib.ensemble(z, 'U').astype(float); h, w = L.shape
            foc = np.exp(np.mean([np.log(.5/np.tan(np.radians(rec[m][r['id'], 'U']['fov']/2))) for m in lib.ENS]))*w
            v, u = np.nonzero(np.isfinite(L)); i = rng.permutation(len(u))[:4000]; u, v = u[i], v[i]
            pred = np.stack([(u+.5-w/2)/foc, (v+.5-h/2)/foc, np.ones(len(u))], 1)*np.exp(L[v, u])[:, None]
            F.append(dict(key=(r['family'], r['scene'], r['id']), half=r['half'], m=float(np.nanmedian(L)), e=lib.err(L, z['truth_uvz'].astype(float)),
                          s2=float(np.var([np.nanmedian(np.log(z[m+'_U'].astype(np.float32))) for m in lib.ENS], ddof=1)), T=find_planes(true, rng), P=find_planes(pred, rng)))
        print('planes', d, flush=True)
    CACHE.parent.mkdir(exist_ok=True); CACHE.write_bytes(pickle.dumps(F)); return F


def heights(pl, rule):
    up = [p for p in pl if -p[0][1] > cosd(45)]
    if not up:
        return {}
    if rule == 'far':
        s = max(up, key=lambda p: p[1])
    else:
        g = max(up, key=lambda p: p[3])[0]; s = max((p for p in up if p[0]@g > cosd(12)), key=lambda p: -(g@p[2]))
    n, hc = s[0], s[1]; out = {'cam': [np.log(hc)]}
    for p in pl:
        if p is s or abs(p[0]@n) < cosd(12):
            continue
        y = n@p[2]
        if y+hc > .15*hc and not (y > 0 and p[0]@n > 0):
            out.setdefault('ceil' if y > 0 else 'plane', []).append(np.log(y+hc))
    return out


def kde(x, w, robust):
    x, w = np.array(x), np.array(w)/np.sum(w); sd = np.sqrt(w@(x-w@x)**2)
    if robust:
        o = np.argsort(x); c = np.cumsum(w[o]); q = [x[o][min(np.searchsorted(c, a), len(x)-1)] for a in (.25, .75)]; sd = min(sd, max((q[1]-q[0])/1.349, .02))
    bw = max(.03 if robust else .08, 1.06*sd*(w@w)**.2)
    return lambda t: (w*np.exp(-.5*((np.asarray(t)[..., None]-x)/bw)**2)).sum(-1)/bw/np.sqrt(2*np.pi)


def prior(O, rule, robust):
    out = {}
    for k in ['cam', 'plane', 'ceil']:
        V = [(x['key'][:2], a) for x in O for a in x['HT'][rule].get(k, [])]
        if len(V) > 5:
            c = collections.Counter(s for s, _ in V); out[k] = kde([a for _, a in V], [1/c[s] for s, _ in V], robust)
    return out


def others(F, x, pool):
    fam, sc = x['key'][:2]; return [y for y in F if y['key'][:2] != (fam, sc) and (pool == 'all' or (y['key'][0] == fam) == (pool == 'family'))]


def loglik(F, sub, rule, robust, pool, src='HP'):
    """{key: log-likelihood over D, or None}. pool: all other scenes, same family only, or other families only. src HT adds e to true heights = perfect plane measurement."""
    memo, out = {}, {}
    for x in sub:
        g = x['key'][:2]
        if g not in memo:
            memo[g] = prior(others(F, x, pool), rule, robust)
        H = x[src][rule]; ll = np.zeros(len(D)); hit = False
        for k, v in H.items():
            for a in v:
                if k in memo[g]:
                    ll += np.log(memo[g][k](a+(x['e'] if src == 'HT' else 0)-D)+1e-3); hit = True
        out[x['key']] = ll if hit else None
    return out


def apply(sub, LL, k, mu=None):
    """MAP correction. mu: per-image prior mean on d (0 if None). k None = no prior on d."""
    new = {}
    for x in sub:
        m = mu[x['key']] if mu else 0.; ll = LL[x['key']]
        new[x['key']] = x['e']-(m if ll is None else D[(ll-(0 if k is None else (D-m)**2/(2*max(k*x['s2'], 1e-6)))).argmax()])
    return new


def offsets(F, sub, pool):
    """Constant offset from the other scenes, scene-equal then family-equal."""
    memo, out = {}, {}
    for x in sub:
        g = x['key'][:2]
        if g not in memo:
            S = collections.defaultdict(lambda: collections.defaultdict(list))
            for y in others(F, x, pool):
                S[y['key'][0]][y['key'][1]].append(y['e'])
            memo[g] = float(np.mean([np.mean([np.mean(v) for v in f.values()]) for f in S.values()]))
        out[x['key']] = memo[g]
    return out


def regress(F, sub, W, pool, cols, coef=None):
    """Best linear use of a witness: fit e over the other scenes on [1, no-support flag] plus cols ('d' height-only offset, 'm' ln median predicted depth). coef collects the fitted slopes."""
    memo, out = {}, {}
    X = lambda x: [1., float(W.get(x['key']) is None)]+[(W.get(x['key']) or 0.) if c == 'd' else x['m'] for c in cols]
    for x in sub:
        g = x['key'][:2]
        if g not in memo:
            O = others(F, x, pool); n = collections.Counter(y['key'][:2] for y in O); w = np.sqrt([1/n[y['key'][:2]] for y in O])
            memo[g] = np.linalg.lstsq(np.array([X(y) for y in O])*w[:, None], np.array([y['e'] for y in O])*w, rcond=None)[0]
        out[x['key']] = x['e']-float(memo[g]@X(x))
    if coef is not None:
        coef.update({c: round(float(np.mean([b[2+i] for b in memo.values()])), 3) for i, c in enumerate(cols)})
    return out


def line(name, r):
    s = ' '.join(f"{f.replace('ScenesVideo', '')[:13]} {v['base']:.4f}->{v['new']:.4f} ({v['gain_pct']:+.1f}%)" for f, v in sorted(r['families'].items()))
    print(f"{name:44s} {r['macro']['base']:.4f}->{r['macro']['new']:.4f} {r['macro']['gain_pct']:+.1f}% [{r['macro']['ci'][0]:+.1f},{r['macro']['ci'][1]:+.1f}] | {s}", flush=True)


def main():
    half = sys.argv[1]; F = build()
    for x in F:
        x['HT'] = {r: heights(x['T'], r) for r in ('far', 'low')}; x['HP'] = {r: heights(x['P'], r) for r in ('far', 'low')}
    sub = [x for x in F if x['half'] == half]; base = {x['key']: x['e'] for x in sub}; fams = sorted({x['key'][0] for x in sub})
    if half == 'judge':
        # arms fixed before any judge look: tester's frozen method; same k with the corrected support rule and bandwidth; offset control; the most favourable ARKit arm on dev
        import test as T
        TF = T.features(); ts = [x for x in TF if x['half'] == 'judge']; k = json.loads((HERE/'frozen_k.json').read_text())['heights']
        off = offsets(F, sub, 'all'); o = {q: e-off[q] for q, e in base.items()}; LA = loglik(F, F, 'low', True, 'all'); W = {q: None if l is None else float(D[l.argmax()]) for q, l in LA.items()}
        for note, b, n in [("check: tester's frozen heights method, k=.25", T.base_of(ts), T.apply(TF, ts, 'loso', 'heights', k)),
                           ('check: corrected support rule and bandwidth, k=.25', base, apply(sub, LA, k)),
                           ('check: control, constant offset from other scenes', base, o),
                           ('check: regression on height witness vs constant offset', o, regress(F, sub, W, 'all', 'd')),
                           ('check: control, regression on ln median depth vs constant offset', o, regress(F, sub, W, 'all', 'm'))]:
            line(note, lib.judge('physics-1', b, n, note))
        return
    for r in ('far', 'low'):
        for f in fams:
            S = [x for x in sub if x['key'][0] == f]; t = np.array([x['HT'][r]['cam'][0] for x in S if x['HT'][r]])
            B = [(x['HP'][r]['cam'][0]-x['HT'][r]['cam'][0], x['e'], x['HT'][r]['cam'][0]) for x in S if x['HT'][r] and x['HP'][r]]; B = np.array(B)
            print(f"{r} {f:18s} support true {len(t)}/{len(S)} pred {sum(bool(x['HP'][r]) for x in S)}  true cam height median {np.exp(np.median(t)):.2f} max {np.exp(t.max()):.1f} sd ln {t.std():.2f} robust sd {1.4826*np.median(abs(t-np.median(t))):.2f}"
                  f" | |height err| med {np.median(abs(B[:, 0])):.3f} corr(height err, e) {np.corrcoef(B[:, 0], B[:, 1])[0, 1]:+.2f} corr(true ln h, e) {np.corrcoef(B[:, 2], B[:, 1])[0, 1]:+.2f}")
    for rule, rob, pool in [('far', False, 'all'), ('low', False, 'all'), ('low', True, 'all'), ('low', True, 'family'), ('low', True, 'other')]:
        LL = loglik(F, sub, rule, rob, pool); R = {k: lib.compare(base, apply(sub, LL, k)) for k in KS}; k = max(KS, key=lambda k: R[k]['macro']['gain_pct'])
        print(rule, 'robust' if rob else 'plain', pool, {q: round(v['macro']['gain_pct'], 1) for q, v in R.items()}); line(f'  MAP {rule} prior={pool} k={k}', R[k])
        line('  at k=.25', R[.25]); flat = apply(sub, LL, None); line('  height only', lib.compare(base, flat))
        for f in ['pooled']+fams:
            q = [x['key'] for x in sub if LL[x['key']] is not None and f in ('pooled', x['key'][0])]; print(f"     corr(height-only error, e) {f} n={len(q)} {np.corrcoef([flat[a] for a in q], [base[a] for a in q])[0, 1]:+.2f}", end='')
        print()
    for pool in ('all', 'family'):
        off = offsets(F, sub, pool); o = {q: e-off[q] for q, e in base.items()}; line(f'control offset, {pool}', lib.compare(base, o))
        for src, nm in [('HP', 'predicted planes'), ('HT', 'ORACLE perfect planes')]:
            LL = loglik(F, sub, 'low', True, pool, src); R = {k: lib.compare(base, apply(sub, LL, k)) for k in KS}; k = max(KS, key=lambda k: R[k]['macro']['gain_pct']); line(f'  {nm}, MAP around 0, best k={k}', R[k])
            R = {k: lib.compare(o, apply(sub, LL, k, off)) for k in KS}; k = max(KS, key=lambda k: R[k]['macro']['gain_pct']); line(f'  {nm}, MAP around offset vs offset, best k={k}', R[k])
            LA = loglik(F, F, 'low', True, pool, src); W = {q: None if l is None else float(D[l.argmax()]) for q, l in LA.items()}
            for cols in ('d', 'm', 'dm'):
                c = {}; n = regress(F, sub, W, pool, cols, c); line(f'  {nm}, regression {cols} vs offset {c}', lib.compare(o, n))
    LL = loglik(F, sub, 'low', True, 'all'); print('ARKit gain by k, corrected:', {k: round(lib.compare(base, apply(sub, LL, k))['families']['ARKitScenes-video']['gain_pct'], 1) for k in KS+[16., 64.]})


if __name__ == '__main__':
    main()
