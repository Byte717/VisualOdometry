"""Second agent's check of architecture-2 (focal error from MoGe-2's normal head). Own code; test.py is not imported.
Notation: q = image position relative to the centre in units of image width, f = focal in image widths, d = 1/Z.
A plane is d = A qx + B qy + C, with normal (A f, B f, C) up to sign. tan(angle to axis) = f |(A, B)| / |C|.

  python check.py readings eth3d|arkv|av2 <part> <parts>     per-image readings, all variants and the truth-based split -> scratch cache
  python check.py synth eth3d|arkv            tilted planes with a known focal error
  python check.py score                       rank correlations and dev scores only
  python check.py score judge                 also the judge half -> check_result.json
  python check.py extra                       follow-up questions, added to check_result.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); import lib

NORM, CACHE = lib.SCRATCH/'r3/normals', lib.SCRATCH/'r3_check_normal'
FAM = lambda f: 'ETH3D' if f.startswith('ETH3D') else f
F3 = ['ETH3D', 'ARKitScenes-video', 'Argoverse2']


def wmedian(v, w):
    i = np.argsort(v); c = np.cumsum(w[i]); return float(v[i][np.searchsorted(c, c[-1]/2)])


def cross_normals(P, s=2):
    """The plan's point-map normals: cross product of differences s pixels each side, 5% depth step rule."""
    n = np.full_like(P, np.nan); a = P[s:-s, 2*s:]-P[s:-s, :-2*s]; b = P[2*s:, s:-s]-P[:-2*s, s:-s]; c = np.cross(a, b); z = P[s:-s, s:-s, 2]
    c = np.where(((abs(a[..., 2]) < .05*z) & (abs(b[..., 2]) < .05*z))[..., None], c/np.linalg.norm(c, axis=-1, keepdims=True), np.nan); n[s:-s, s:-s] = c; return n


def inv_normals(d, q, f, s=2, sigma=0., rule='step'):
    """Normals from inverse depth, exact on planes even after smoothing. rule: 'step' = 5% depth step, 'curve' = 1% departure from a plane."""
    if sigma:
        ok = np.isfinite(d); w = gaussian_filter(ok.astype(float), sigma); d = np.where(ok & (w > .5), gaussian_filter(np.where(ok, d, 0), sigma)/np.maximum(w, 1e-9), np.nan)
    n = np.full(d.shape+(3,), np.nan); c = d[s:-s, s:-s]; l, r, t, b = d[s:-s, :-2*s], d[s:-s, 2*s:], d[:-2*s, s:-s], d[2*s:, s:-s]; A, B = (r-l)/(q[s:-s, 2*s:, 0]-q[s:-s, :-2*s, 0]), (b-t)/(q[2*s:, s:-s, 1]-q[:-2*s, s:-s, 1])
    C = c-A*q[s:-s, s:-s, 0]-B*q[s:-s, s:-s, 1]; v = np.stack([A*f, B*f, C], -1)
    ok = (abs(1/r-1/l)*c < .05) & (abs(1/b-1/t)*c < .05) if rule == 'step' else (abs(l+r-2*c) < .01*c) & (abs(t+b-2*c) < .01*c) & (abs(r-l) < .5*c) & (abs(b-t) < .5*c)
    n[s:-s, s:-s] = np.where(ok[..., None], v/np.linalg.norm(v, axis=-1, keepdims=True), np.nan); return n


def logtan(n):
    with np.errstate(all='ignore'):
        return np.log(np.hypot(n[..., 0], n[..., 1])/abs(n[..., 2]))


def face(n):
    """Flip so that nz < 0."""
    return n*np.where(n[..., 2:] > 0, -1., 1.)


def pairs(m, n, gate=15., weight='n'):
    """r = ln tan m - ln tan n per pixel, weight, and which pixels count."""
    m, n = face(m), face(n)
    with np.errstate(all='ignore'):
        tm, tn = logtan(m), logtan(n); r = tm-tn; c = (m[..., 0]*n[..., 0]+m[..., 1]*n[..., 1])/(np.hypot(m[..., 0], m[..., 1])*np.hypot(n[..., 0], n[..., 1])); s = lambda t: np.sin(2*np.arctan(np.exp(t)))
        w = s(tn)**2 if weight == 'n' else s(tm)*s(tn); ok = np.isfinite(r) & (c > np.cos(np.radians(gate))) & (w > 1e-3)
    return r, np.where(ok, w, 0.), ok


def reading(m, n, gate=15., weight='n', se=False):
    r, w, ok = pairs(m, n, gate, weight)
    if ok.sum() < 100:
        return (0., 0., np.nan)
    H, W = [x//16 for x in r.shape]; I = float(sum(w[i*16:i*16+16, j*16:j*16+16].mean() for i in range(H) for j in range(W))); v = wmedian(r[ok], w[ok]); sd = np.nan
    if se:                      # block bootstrap over 32 px blocks, 200 draws, a noise level per image and not a quoted interval
        yy, xx = np.nonzero(ok); b = yy//32*100+xx//32; u, j = np.unique(b, return_inverse=True); G = [(r[ok][j == x], w[ok][j == x]) for x in range(len(u))]; rng = np.random.default_rng(0)
        sd = float(np.std([wmedian(*map(np.concatenate, zip(*[G[x] for x in rng.integers(0, len(G), len(G))]))) for _ in range(200)]))
    return v, I, sd


def fit_stretch(m, n, cap=20.):
    """Stretch that best turns n into m, in angle, with a cap. No tangents, so noise does not blow up at small or large tilts."""
    m, n = [x[::3, ::3].reshape(-1, 3) for x in (face(m), face(n))]; ok = np.isfinite(m).all(-1) & np.isfinite(n).all(-1); m, n = m[ok], n[ok]
    if ok.sum() < 50:
        return 0.
    g = np.arange(-.8, .801, .02); L = []
    for x in g:
        k = n*[1, 1, np.exp(-x)]; k /= np.linalg.norm(k, axis=-1, keepdims=True); L.append(np.mean(np.minimum(np.degrees(np.arccos(np.clip((k*m).sum(-1), -1, 1))), cap)**2))
    return float(g[np.argmin(L)])


def smooth_vec(m, sigma):
    v = np.stack([gaussian_filter(m[..., i], sigma) for i in range(3)], -1); return v/np.linalg.norm(v, axis=-1, keepdims=True)


def grid(h, w, hw):
    """Position of the source pixel that nearest-pixel resizing picked for each saved pixel."""
    x, y = np.meshgrid((np.floor(np.arange(w)*hw[1]/w)+.5)/hw[1]-.5, ((np.floor(np.arange(h)*hw[0]/h)+.5)-hw[0]/2)/hw[1]); return np.stack([x, y], -1)


def truth_split(d, m, q, uvz, fo, K, hw, R=12):
    """Local plane fits (24 px windows) to the laser samples and to the predicted map at the same pixels. Weighted medians of
    gt-n (what a perfect normal head would read), m-n (what this head reads), gt-m (the head's own error), gt1-gt2 (laser noise, two halves of the samples)."""
    h, w = d.shape; px = np.stack([uvz[:, 0]*w, uvz[:, 1]*h], 1); i, j = np.clip(px[:, 1].astype(int), 0, h-1), np.clip(px[:, 0].astype(int), 0, w-1); dp, mp, dt, qp = d[i, j], m[i, j], 1/uvz[:, 2], q[i, j]
    ft = K[0, 0]/hw[1]; qt = np.stack([uvz[:, 0]-K[0, 2]/hw[1], (uvz[:, 1]*hw[0]-K[1, 2])/hw[1]], 1); good = np.isfinite(dp) & np.isfinite(dt); S = [[], [], [], [], []]
    def plane(dd, q, f):
        X = np.c_[q, np.ones(len(q))]; y = dd/np.median(dd); s = np.linalg.lstsq(X, y, rcond=None)[0]; return np.sqrt(np.mean((X@s-y)**2)), [s[0]*f, s[1]*f, s[2]]
    for cy in range(R, h-R+1, R):
        for cx in range(R, w-R+1, R):
            k = np.nonzero(good & (abs(px[:, 0]-cx) < R) & (abs(px[:, 1]-cy) < R))[0]
            if len(k) < 12 or np.ptp(px[k], 0).min() < R:
                continue
            T, N, mm = plane(dt[k], qt[k], ft), plane(dp[k], qp[k], fo), mp[k].mean(0)
            if T[0] < .01 and N[0] < .01 and np.linalg.norm(mm) > .98:
                for x, y in zip(S, (T[1], N[1], -mm, plane(dt[k[::2]], qt[k[::2]], ft)[1], plane(dt[k[1::2]], qt[k[1::2]], ft)[1])):
                    x.append(y)
    if len(S[0]) < 10:
        return dict(windows=len(S[0]))
    T, N, M, T1, T2 = map(np.array, S); g = pairs(T, N)[2] & pairs(M, N)[2] & pairs(T, M)[2]; W = pairs(T, N, 15., 'sym')[1]
    if g.sum() < 10:
        return dict(windows=int(g.sum()))
    un = lambda v: v/np.linalg.norm(v, axis=-1, keepdims=True); an = lambda a, b: float(np.median(np.degrees(np.arccos(np.clip(abs((un(a)*un(b)).sum(-1)), 0, 1))))); r = lambda a, b: wmedian((logtan(a)-logtan(b))[g], W[g])
    return {'gt-n': r(T, N), 'm-n': r(M, N), 'gt-m': r(T, M), 'gt1-gt2': r(T1, T2), 'angle gt,m': an(T, M), 'angle gt,n': an(T, N), 'windows': int(g.sum())}


def readings(d, part=0, parts=1):
    H = lib.half_map(); pk = {(r['family'], r['scene'], r['id']): r for r in lib.pack(d, 'all')}; out = []; other = {}; items = [r for r in map(json.loads, open(NORM/'index.jsonl')) if (r['family'], r['scene'], r['id']) in pk]
    for r in items:             # first image of each scene, for a control that takes normals from another scene
        other.setdefault(r['scene'], r)
    sc = sorted(other)
    for r in items[part::parts]:
        k = (r['family'], r['scene'], r['id']); z = np.load(NORM/r['file']); P = z['points'].astype(float); m = z['normal'].astype(float); hw, K = z['hw'], z['K'].astype(float); ok = z['mask'].astype(bool) & np.isfinite(P).all(-1) & (P[..., 2] > 0)
        with np.errstate(all='ignore'):
            uvz = pk[k].load()['truth_uvz'].astype(float); e = lib.err(np.log(np.where(ok, P[..., 2], np.nan)), uvz)
        P[~ok] = np.nan; h, w = ok.shape; q = grid(h, w, hw); fo = float(z['intrinsics'][0, 0]); dd = 1/P[..., 2]; x = dict(k=k, half=H[k[:2]], e=e, a=float(np.log(K[0, 0]/hw[1]/fo)), lnf=float(np.log(fo)), fy=float(np.log(K[1, 1]/K[0, 0])), pp=[float(K[0, 2]/hw[1]-.5), float(K[1, 2]/hw[0]-.5)])
        n = cross_normals(P); V = x['V'] = {}; V['plan'] = reading(m, n, se=True); a, b = pairs(m, n)[::2]; x['used'] = float(b.mean())
        un = [face(y) for y in (m, n)]; g = np.isfinite(un[1]).all(-1); x['angle'] = float(np.median(np.degrees(np.arccos(np.clip((un[0]*un[1]).sum(-1)[g], -1, 1))))); x['mP'] = float(np.mean((m*P).sum(-1)[ok] < 0)); x['dir'] = float(np.mean(b[g]))
        o = other[sc[(sc.index(r['scene'])+1) % len(sc)]]; mo = cv2.resize(np.load(NORM/o['file'])['normal'].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(float); V['other scene'] = reading(mo, n)
        for s in (1, 4, 8):
            V[f'step {s}'] = reading(m, cross_normals(P, s))
        for g_ in (1.5, 3, 6):
            V[f'smooth depth {g_}'] = reading(m, inv_normals(dd, q, fo, 2, g_)); V[f'smooth both {g_}'] = reading(smooth_vec(m, g_), inv_normals(dd, q, fo, 2, g_, 'curve'))
        nc = inv_normals(dd, q, fo, 2, 0, 'curve'); V['curve rule'] = reading(m, nc); V['curve rule, both weights'] = reading(m, nc, 15., 'sym'); V['both weights'] = reading(m, n, 15., 'sym'); V['gate 30'] = reading(m, n, 30.); V['gate 5'] = reading(m, n, 5.)
        c = dd[2:-2, 2:-2]; x['rough'] = [float(y) for y in np.nanpercentile(abs(dd[2:-2, :-4]+dd[2:-2, 4:]-2*c)/c, [50, 75])]
        ns = inv_normals(dd, q, fo, 2, 1.5, 'curve'); x['fit'] = fit_stretch(m, ns); V['angle fit'] = (x['fit'], V['curve rule'][1], np.nan)
        x['split'] = truth_split(dd, m, q, uvz, fo, K, hw); out.append(x)
    CACHE.mkdir(exist_ok=True); json.dump(out, open(CACHE/f'{d}_{part}.json', 'w')); print(d, part, len(out)); return 0


def room(rng, H, W, f, cells=9):
    """Piecewise planes with tilts of 10 to 70 degrees to the axis. Returns inverse depth and true normals at full size."""
    y, x = np.mgrid[:H, :W]; q = np.stack([(x+.5-W/2)/W, (y+.5-H/2)/W], -1); c = np.stack([rng.uniform(0, W, cells), rng.uniform(0, H, cells)], 1); lab = np.argmin([(x-u)**2+(y-v)**2 for u, v in c], 0); d = np.zeros((H, W)); nrm = np.zeros((H, W, 3))
    for i, (u, v) in enumerate(c):
        while True:
            t, z, D = np.radians(rng.uniform(10, 70)), rng.uniform(0, 2*np.pi), rng.uniform(1.5, 6); n = np.array([np.sin(t)*np.cos(z), np.sin(t)*np.sin(z), np.cos(t)]); g = lab == i; r = np.stack([q[g][:, 0]/f, q[g][:, 1]/f, np.ones(g.sum())], -1)@n; r0 = np.array([(u-W/2)/W/f, (v-H/2)/W/f, 1])@n
            if g.sum() == 0 or (r0 > .1 and r.min() > .15*r0):
                break
        d[g] = r/(D*r0) if g.any() else 0; nrm[g] = -n
    return q, lab, d, nrm


def synth(kind, scenes=80):
    """ETH3D-like and ARKit-like cameras. The predicted map has the right relative depth and a focal wrong by exp(-a); the normal head sees the truth plus noise."""
    H, W, f, sa = dict(eth3d=(682, 1024, .55, .085), arkv=(640, 480, 1.11, .056))[kind]; out = {}; h, w = [round(x*256/max(H, W)) for x in (H, W)]; near = lambda x: cv2.resize(x, (w, h), interpolation=cv2.INTER_NEAREST); px = max(H, W)/256
    # name: roughness of ln depth, tilt error per plane (deg), pixel noise (deg), share of the focal error that the normal head also makes
    for nm, rough, tilt, pix, lam in (('no noise', 0, 0, 0, 0), ('depth roughness only', .004, 0, 0, 0), ('head 3 deg per plane', .004, 3, 2, 0), ('head 6 deg per plane', .004, 6, 3, 0), ('head shares 80% of the error', .004, 3, 2, .8)):
        R = []; rng = np.random.default_rng(1)
        for _ in range(scenes):
            a = rng.normal(0, sa); q, lab, d, n = room(rng, H, W, f); fo = f*np.exp(-a); t = gaussian_filter(rng.normal(size=(H//2, W//2)), 3*px/2); t = cv2.resize(t/t.std()*rough, (W, H)); d = d*np.exp(t); P = np.stack([q[..., 0]/fo/d, q[..., 1]/fo/d, 1/d], -1); m = n*[1, 1, np.exp(lam*a)]; m /= np.linalg.norm(m, axis=-1, keepdims=True)
            for i in range(lab.max()+1):
                if tilt:        # rotation by a random small vector; median angle = tilt
                    v = rng.normal(size=3)*np.radians(tilt)/1.538; m[lab == i] = m[lab == i]@cv2.Rodrigues(v)[0].T
            P, m, qq, dd = [near(x) for x in (P, m, q, d)]; m = m+rng.normal(size=m.shape)*np.radians(pix); m /= np.linalg.norm(m, axis=-1, keepdims=True); c = dd[2:-2, 2:-2]; N = cross_normals(P); g = np.isfinite(N).all(-1); V = dict(plan=reading(m, N), curve=reading(m, inv_normals(dd, qq, fo, 2, 0, 'curve')), step4=reading(m, cross_normals(P, 4)), smooth3=reading(m, inv_normals(dd, qq, fo, 2, 3, 'curve')))
            R.append((a, {k: v[0] for k, v in V.items()}, float(np.median(abs(dd[2:-2, :-4]+dd[2:-2, 4:]-2*c)/c)), float(np.median(np.degrees(np.arccos(np.clip((face(m)*face(N)).sum(-1)[g], -1, 1)))))))
        a = np.array([r[0] for r in R]); o = out[nm] = dict(roughness=float(np.median([r[2] for r in R])), angle=float(np.median([r[3] for r in R])))
        for v in R[0][1]:
            x = np.array([r[1][v] for r in R]); o[v] = dict(rho=float(spearmanr(x, a)[0]), slope=float(np.polyfit(a, x, 1)[0]), bias=float(np.median(x-a)), sd=float(np.std(x-a)), worst=float(abs(x-a).max()))
        print(f"{kind:6s}{nm:30s} rough {o['roughness']:.4f} angle {o['angle']:.1f} ", ' | '.join(f"{v} rho {o[v]['rho']:.2f} slope {o[v]['slope']:.2f} bias {o[v]['bias']:+.3f} sd {o[v]['sd']:.3f} worst {o[v]['worst']:.3f}" for v in R[0][1]), flush=True)
    CACHE.mkdir(exist_ok=True); json.dump(out, open(CACHE/f'synth_{kind}.json', 'w')); return 0


KS = [0, .1, .3, 1, 3, 10, 30, 100, 300, 1000, 3000, np.inf]


def shrink(R, v, k):
    return np.array([0. if np.isinf(k) else r['V'][v][0]*r['V'][v][1]/(r['V'][v][1]+k+1e-9) for r in R])


def fit(R, v, ks=KS):
    """k and offset that minimise the family-balanced mean |ln focal error|; the offset is the pooled median, as the plan's loss implies."""
    a = np.array([r['a'] for r in R]); f = np.array([r['f'] for r in R]); best = (9., 0, 0.)
    for k in ks:
        g = shrink(R, v, k); c = float(np.median(g-a)); L = float(np.mean([abs(g-c-a)[f == x].mean() for x in sorted(set(f))])); best = min(best, (L, k, c), key=lambda t: t[0])
    return best[1], best[2]


def rho_ci(R, x, draws=2000):
    a = np.array([r['a'] for r in R]); S = np.array([r['k'][1] for r in R]); G = [np.nonzero(S == s)[0] for s in sorted(set(S))]; rng = np.random.default_rng(0); B = []
    for _ in range(draws):
        i = np.concatenate([G[j] for j in rng.integers(0, len(G), len(G))]); B.append(np.corrcoef(rankdata(x[i]), rankdata(a[i]))[0, 1] if np.ptp(x[i]) and np.ptp(a[i]) else 0)
    return [float(spearmanr(x, a)[0]), *map(float, np.percentile(B, [2.5, 97.5]))]


def scored(R, P, note=None):
    """P: {image key: correction to ln focal and ln depth}. Three pooled families. note: log the judge look."""
    if note:
        lib.judge('architecture-2', {r['k']: r['e'] for r in R}, {r['k']: r['e']+P[r['k']] for r in R}, 'check '+note)
    t = lib.compare({(r['f'],)+r['k'][1:]: r['e'] for r in R}, {(r['f'],)+r['k'][1:]: r['e']+P[r['k']] for r in R}); o = dict(e=[t['macro']['base'], t['macro']['new']], gain=[t['macro']['gain_pct'], *t['macro']['ci']], fam={f: [v['gain_pct'], *v['ci']] for f, v in t['families'].items()}, focal={})
    for f in F3:
        q = [r for r in R if r['f'] == f]; b, n = np.mean([abs(r['a']) for r in q]), np.mean([abs(r['a']-P[r['k']]) for r in q]); o['focal'][f] = [float(b), float(n), float(100*(1-n/b))]
    return o


def show(nm, o):
    print(f"{nm:44s} e {o['e'][0]:.4f}->{o['e'][1]:.4f} gain {o['gain'][0]:+.1f} [{o['gain'][1]:.1f}, {o['gain'][2]:.1f}] fam", ' '.join(f"{v[0]:+.1f}" for v in o['fam'].values()), '| focal', ' '.join(f"{v[0]:.3f}->{v[1]:.3f} ({v[2]:+.0f}%)" for v in o['focal'].values()))


def score(look=''):
    R = [dict(r, k=tuple(r['k']), f=FAM(r['k'][0])) for d in ('eth3d', 'arkv', 'av2') for p in sorted(CACHE.glob(f'{d}_*.json')) for r in json.load(open(p))]; assert len(R) == 400 == len({r['k'] for r in R}); D, J = [[r for r in R if r['half'] == h] for h in ('dev', 'judge')]; out = dict(images=[len(D), len(J)]); names = [v for v in R[0]['V'] if v != 'other scene']
    # 1. rank correlations of every variant
    out['rho'] = {h: {v: {f: rho_ci([r for r in Q if r['f'] == f], np.array([r['V'][v][0] for r in Q if r['f'] == f])) for f in F3} for v in R[0]['V']} for h, Q in (('dev', D), ('judge', J))}
    for v in R[0]['V']:
        print(f'{v:26s}', ' | '.join(h+' '+' '.join('%+.2f [%.2f, %.2f]' % tuple(out['rho'][h][v][f]) for f in F3) for h in ('dev', 'judge')))
    # 2. fused with k and offset from the other families' dev scenes, on dev and judge
    lofo = lambda Q, v: {r['k']: x for f in F3 for te in [[r for r in Q if r['f'] == f]] for k, c in [fit([r for r in D if r['f'] != f], v)] for r, x in zip(te, shrink(te, v, k)-c)}
    out['fits'] = {v: {f: fit([r for r in D if r['f'] != f], v) for f in F3} for v in names}; out['lofo dev'] = {v: scored(D, lofo(D, v)) for v in names}
    for v in names:
        show('dev, other families: '+v, out['lofo dev'][v])
    if look != 'judge':
        return 0
    best = max(names, key=lambda v: out['lofo dev'][v]['gain'][0]); out['best on dev'] = best; L = out['judge'] = {}
    L['plan'] = scored(J, lofo(J, 'plan'), 'reproduction, k and offset from the other families'); L['best on dev: '+best] = scored(J, lofo(J, best), f'variant best on dev ({best})'); L['curve rule'] = scored(J, lofo(J, 'curve rule'), 'curve rule instead of the 5% depth step')
    same = lambda v: {r['k']: x for f in F3 for te in [[r for r in J if r['f'] == f]] for k, c in [fit([r for r in D if r['f'] == f], v)] for r, x in zip(te, shrink(te, v, k)-c)}
    L['plan, k and offset from the same family dev'] = scored(J, same('plan'), 'k and offset from dev scenes of the same family'); L['curve, k and offset from the same family dev'] = scored(J, same('curve rule'), 'curve rule, k and offset from dev scenes of the same family')
    # 3. upper bounds: everything chosen on the judge scenes themselves, per family
    def top(v, target, ks, slopes=(1,)):
        P = {}
        for f in F3:
            te = [r for r in J if r['f'] == f]; a, e = [np.array([r[x] for r in te]) for x in 'ae']; S = np.array([r['k'][1] for r in te]); w = np.array([1/np.sum(S == s) for s in S]); w /= w.sum(); b = (9.,)
            for k in ks:
                for sl in slopes:
                    g = sl*shrink(te, v, k); C = np.arange(-.6, .601, .0025); l = (abs(g[None]-C[:, None]-a[None]).mean(1) if target == 'focal' else (abs(e[None]+g[None]-C[:, None])*w).sum(1)); i = int(np.argmin(l)); b = min(b, (float(l[i]), k, float(C[i]), sl), key=lambda t: t[0])
            P.update({r['k']: x for r, x in zip(te, b[3]*shrink(te, v, b[1])-b[2])}); top.fit[v, target, f, len(slopes)] = b
        return P
    top.fit = {}; U = out['upper bound'] = {}
    for t in ('focal', 'e'):
        U[f'offset only, tuned for {t}'] = scored(J, top('plan', t, [np.inf])); U[f'plan reading, tuned for {t}'] = scored(J, top('plan', t, KS), f'upper bound, k and offset fitted on judge for {t}'); U[f'plan reading and slope 0 to 3, tuned for {t}'] = scored(J, top('plan', t, KS, np.arange(0, 3.01, .1))); U[f'curve rule, tuned for {t}'] = scored(J, top('curve rule', t, KS)); P = {v: top(v, t, KS) for v in names}
        U[f'best of {len(names)} variants per family, tuned for {t}'] = scored(J, {r['k']: P[min(names, key=lambda v: np.mean([abs(q['a']-P[v][q['k']]) for q in J if q['f'] == r['f']]) if t == 'focal' else np.mean([np.mean([abs(q['e']+P[v][q['k']]) for q in J if q['k'][:2] == s]) for s in sorted({q['k'][:2] for q in J if q['f'] == r['f']})]))][r['k']] for r in J})
    out['upper bound fits'] = {' / '.join(map(str, k)): v for k, v in top.fit.items() if k[0] in ('plan', 'curve rule')}
    L['true focal (ceiling of the whole idea)'] = scored(J, {r['k']: r['a'] for r in J}, 'ceiling, true focal error')
    for g in (L, U):
        for nm, o in g.items():
            show(nm, o)
    # 4. truth split and noise
    out['split'] = {}
    for h, Q in (('dev', D), ('judge', J), ('all', R)):
        for f in F3:
            q = [r for r in Q if r['f'] == f and 'gt-n' in r['split']]; a = np.array([r['a'] for r in q]); o = out['split'][f'{h} {f}'] = dict(images=len(q), sd_true=float(np.std([r['a'] for r in Q if r['f'] == f])), sd_reading=float(np.std([r['V']['plan'][0] for r in Q if r['f'] == f])), image_se=float(np.nanmedian([r['V']['plan'][2] for r in Q if r['f'] == f])), reading_minus_true=float(np.median([r['V']['plan'][0]-r['a'] for r in Q if r['f'] == f])), used=float(np.mean([r['used'] for r in Q if r['f'] == f])), angle=float(np.median([r['angle'] for r in Q if r['f'] == f])))
            for nm in ('gt-n', 'm-n', 'gt-m', 'gt1-gt2'):
                if len(q) >= 15:
                    x = np.array([r['split'][nm] for r in q]); p = np.percentile(x, [16, 84]); o[nm] = dict(rho=rho_ci(q, x), median=float(np.median(x)), half_range68=float(p[1]-p[0])/2)
            if len(q) >= 15:
                o['angle gt,m'], o['angle gt,n'] = [float(np.median([r['split'][x] for r in q])) for x in ('angle gt,m', 'angle gt,n')]
            print(h, f, json.dumps({k: ([round(y, 3) for y in v['rho']]+[round(v['median'], 3), round(v['half_range68'], 3)] if isinstance(v, dict) else round(v, 3)) for k, v in o.items()}))
    # 5. ETH3D: scenes or images?
    import itertools
    E = [r for r in R if r['f'] == 'ETH3D']; SC = sorted({r['k'][1] for r in E}); st = out['eth3d'] = dict(scenes={}); G = {s: [r for r in E if r['k'][1] == s] for s in SC}
    for v in ('plan', 'curve rule'):
        x = lambda q: np.array([r['V'][v][0] for r in q]); a = lambda q: np.array([r['a'] for r in q]); w = {s: float(spearmanr(x(G[s]), a(G[s]))[0]) for s in SC}; hv = {s: G[s][0]['half'] for s in SC}
        sets = [float(spearmanr(np.concatenate([x(G[s]) for s in c]), np.concatenate([a(G[s]) for s in c]))[0]) for c in itertools.combinations(SC, 4)]; m = {h: float(spearmanr([x(G[s]).mean() for s in SC if h in ('all', hv[s])], [a(G[s]).mean() for s in SC if h in ('all', hv[s])])[0]) for h in ('dev', 'judge', 'all')}
        ctr = {h: float(spearmanr(np.concatenate([x(G[s])-x(G[s]).mean() for s in SC if h in ('all', hv[s])]), np.concatenate([a(G[s])-a(G[s]).mean() for s in SC if h in ('all', hv[s])]))[0]) for h in ('dev', 'judge', 'all')}
        drop = {s: float(spearmanr(np.concatenate([x(G[t]) for t in SC if hv[t] == 'judge' and t != s]), np.concatenate([a(G[t]) for t in SC if hv[t] == 'judge' and t != s]))[0]) for s in SC if hv[s] == 'judge'}
        st[v] = dict(all_ten=rho_ci(E, x(E)), within_scene=w, scene_mean_rho=m, scene_centred_rho=ctr, four_scene_subsets=[float(y) for y in np.percentile(sets, [0, 5, 50, 95, 100])], share_subsets_at_or_above_053=float(np.mean(np.array(sets) >= .5268)), share_at_or_above_030=float(np.mean(np.array(sets) >= .3)), judge_without=drop, means={s: [hv[s], float(a(G[s]).mean()), float(x(G[s]).mean())] for s in SC}); print(v, json.dumps(st[v]))
    A = [r for r in R if r['f'].startswith('ARK')]; out['arkit all twenty scenes'] = {v: rho_ci(A, np.array([r['V'][v][0] for r in A])) for v in ('plan', 'curve rule')}; print(out['arkit all twenty scenes'])
    out['synthetic'] = {k: json.load(open(CACHE/f'synth_{k}.json')) for k in ('eth3d', 'arkv')}
    ref = json.load(open(HERE/'result.json'))['main']; out['against result.json'] = {f: dict(rho=[out['rho']['judge']['plan'][f][0], ref['families'][f]['spearman']], focal_after=[L['plan']['focal'][f][1], ref['families'][f]['focal_after']]) for f in F3}; out['against result.json']['gain'] = [L['plan']['gain'], ref['three_families']['gain']]; print(json.dumps(out['against result.json']))
    json.dump(out, open(HERE/'check_result.json', 'w'), indent=1); return 0


def extra():
    """Follow-up questions; adds to check_result.json. Judge scenes are read here without lib.judge."""
    out = json.load(open(HERE/'check_result.json')); X = out['extra'] = {}; R = [dict(r, k=tuple(r['k']), f=FAM(r['k'][0])) for d in ('eth3d', 'arkv', 'av2') for p in sorted(CACHE.glob(f'{d}_*.json')) for r in json.load(open(p))]; D, J = [[r for r in R if r['half'] == h] for h in ('dev', 'judge')]
    # does truth_split return the known stretch when the truth is exact?
    rng = np.random.default_rng(3); T = []
    for _ in range(12):
        H, W, f = 682, 1024, .55; a = rng.normal(0, .085); q, lab, d, n = room(rng, H, W, f); fo = f*np.exp(-a); w, h = 256, round(H/4); near = lambda x: cv2.resize(x, (w, h), interpolation=cv2.INTER_NEAREST); i = rng.integers(0, H*W, 4000); v, u = i//W, i % W; o = truth_split(near(d), near(n), grid(h, w, (H, W)), np.stack([(u+.5)/W, (v+.5)/H, 1/d[v, u]], 1), fo, np.array([[f*W, 0, W/2], [0, f*W, H/2], [0, 0, 1]]), (H, W)); T.append([a, o['gt-n'], o['m-n']])
    T = np.array(T); X['truth split on exact synthetic truth, worst error'] = float(abs(T[:, 1:]-T[:, :1]).max())
    # is the reading worth anything over a constant? both with constants from dev scenes of the same family
    def same(v, ks):
        return {r['k']: x for f in F3 for te in [[r for r in J if r['f'] == f]] for k, c in [fit([r for r in D if r['f'] == f], v, ks)] for r, x in zip(te, shrink(te, v, k)-c)}
    off = same('plan', [np.inf]); X['offset only, same family dev'] = scored(J, off); show('offset only, same family dev', X['offset only, same family dev'])
    for v in ('plan', 'curve rule'):
        P = same(v, KS); t = lib.compare({(r['f'],)+r['k'][1:]: r['e']+off[r['k']] for r in J}, {(r['f'],)+r['k'][1:]: r['e']+P[r['k']] for r in J}); X[f'{v} over offset only, same family dev'] = dict(gain=[t['macro']['gain_pct'], *t['macro']['ci']], fam={f: [z['gain_pct'], *z['ci']] for f, z in t['families'].items()})
    E = [r for r in R if r['f'] == 'ETH3D']; col = lambda q, v: np.array([r['V'][v][0] for r in q]); tr = lambda q: np.array([r['a'] for r in q])
    X['ETH3D dev without one scene'] = {v: {s: float(spearmanr(col(q, v), tr(q))[0]) for s in sorted({r['k'][1] for r in E if r['half'] == 'dev'}) for q in [[r for r in E if r['half'] == 'dev' and r['k'][1] != s]]} for v in ('plan', 'curve rule')}
    X['true focal spread inside a family (sd of ln f_true)'] = {f: float(np.std([r['a']+r['lnf'] for r in R if r['f'] == f])) for f in F3}
    # the tester's shuffled control takes the previous image of the same size in file order
    prev, n, m = {}, 0, 0
    for r in map(json.loads, open(NORM/'index.jsonl')):
        z = np.load(NORM/r['file'])['mask'].shape; q = prev.get(z); prev[z] = r; j = lib.half_map()[r['family'], r['scene']] == 'judge'; m += j; n += j and q is not None and q['scene'] == r['scene']
    X['shuffled control: judge images whose partner is from the same scene'] = [int(n), int(m)]
    for h, Q in (('dev', D), ('judge', J)):
        X[f'family bias of the reading, {h}'] = {v: {f: float(np.median([r['V'][v][0]-r['a'] for r in Q if r['f'] == f])) for f in F3} for v in ('plan', 'curve rule')}
    # laser normals in place of the head: best focal cut with slope and offset fitted on the scored images themselves
    X['laser normals as the head, slope and offset fitted in sample'] = {}
    for f in F3[:2]:
        for nm in ('gt-n', 'm-n'):
            q = [r for r in R if r['f'] == f and 'gt-n' in r['split']]; x, a = np.array([r['split'][nm] for r in q]), tr(q); g = np.arange(0, 1.51, .02)[:, None]*x; l = min(float(np.mean(abs(y-np.median(y-a)-a))) for y in g); X['laser normals as the head, slope and offset fitted in sample'][f'{f} {nm}'] = [len(q), float(np.mean(abs(a))), float(np.mean(abs(a-np.median(a)))), l]
    V = [v for v in R[0]['V'] if v != 'other scene']; A = [r for r in R if r['f'].startswith('ARK')]; X['ARKit, twenty scenes, every variant'] = {v: rho_ci(A, col(A, v)) for v in V}; X['ARKit judge, best rho over variants'] = max((out['rho']['judge'][v]['ARKitScenes-video'][0], v) for v in V)
    print(json.dumps(X, indent=1)); print('fits', {v: out['fits'][v] for v in ('plan', 'curve rule')}); print({k: v for k, v in out['upper bound fits'].items()})
    json.dump(out, open(HERE/'check_result.json', 'w'), indent=1); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(readings(argv[2], *map(int, argv[3:])) if argv[1] == 'readings' else synth(argv[2]) if argv[1] == 'synth' else extra() if argv[1] == 'extra' else score(*argv[2:]))
