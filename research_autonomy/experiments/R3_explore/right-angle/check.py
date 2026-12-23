"""Second agent's check of physics-2 (right-angle focal).
  check.py dev      own plane fitter and closed-form focal on the dev half, five gate settings
  check.py sweep    tester's planes, 192 solver settings on the dev half
  check.py judge    judge half, logged with "check": tester's nominal method, true-focal control, own method (gate 5 deg, slope .5, half step, fixed from dev)
  check.py tester   the tester's original check.py, kept unchanged at the bottom (source of check.log); run it from this folder
Caches go to the scratchpad, results to stdout."""
import itertools, pickle, sys
from pathlib import Path
import numpy as np
RA = Path(__file__).resolve().parent; sys.path.insert(0, str(RA.parent)); import lib
MODE = sys.argv[1]; CACHE = lib.SCRATCH/'ra_check'; CACHE.mkdir(exist_ok=True)
FAMS = ['ARKitScenes-video', 'Argoverse2', 'ETH3D-indoor', 'ETH3D-outdoor']


def my_planes(x, y, z, tau, seed):
    """Own fitter: seeds from local windows (or near neighbours), truncated-quadratic score, refit by reweighting. Returns [(a, b, c, share)] for 1/Z = a x + b y + c."""
    rng = np.random.default_rng(seed); ok = np.isfinite(z) & (z > 0); x, y, z = x[ok], y[ok], z[ok]; n = len(z)
    if n < 100: return []
    P = np.stack([x, y, np.ones(n)], 1)*z[:, None]; free = np.ones(n, bool); out = []
    for _ in range(6):
        I = np.flatnonzero(free)
        if len(I) < .04*n: break
        best = (0, None); Q = P[I]; Ql = Q[rng.choice(len(I), min(len(I), 2500), False)]
        for r in (.08, .2):
            for i in rng.choice(len(I), 120):
                near = np.flatnonzero((abs(x[I]-x[I[i]]) < r) & (abs(y[I]-y[I[i]]) < r))
                if len(near) < 12: continue
                q = Q[near if len(near) < 200 else rng.choice(near, 200, False)]
                p = np.linalg.lstsq(q, np.ones(len(q)), rcond=None)[0]; s = np.clip(1-((Ql@p-1)/tau)**2, 0, None).mean()
                if s > best[0]: best = (s, p)
        if best[1] is None: break
        p = best[1]
        for _ in range(6):
            w = np.clip(1-((Q@p-1)/tau)**2, 0, None)
            if (w > 0).sum() < 12: break
            p = np.linalg.lstsq(Q*w[:, None], w, rcond=None)[0]
        inl = abs(Q@p-1) < tau
        if inl.sum() < .04*n: break
        out.append((*p, inl.sum()/n)); free[I[inl]] = False
    return out


def pairs(pl, f0):
    """Closed form per pair: ln(f/f0) from f^2 = -c1 c2/(a1 a2 + b1 b2), angle at f0 (deg from 90), d cos/d ln f at f0, area weight."""
    out = []
    for i in range(len(pl)):
        for j in range(i):
            p, q = pl[i], pl[j]; d = p[0]*q[0]+p[1]*q[1]; c = p[2]*q[2]
            cs = lambda f: (d*f*f+c)/np.sqrt(((p[0]**2+p[1]**2)*f*f+p[2]**2)*((q[0]**2+q[1]**2)*f*f+q[2]**2))
            g = (cs(f0*1.01)-cs(f0/1.01))/(2*np.log(1.01)); f2 = -c/d if d else -1
            out.append((np.log(np.sqrt(f2)/f0) if f2 > 0 else np.nan, np.degrees(np.arcsin(np.clip(cs(f0), -1, 1))), g, min(p[3], q[3])))
    return out


def estimate(P, gate=10, gmin=.3):
    """Weighted median of closed-form ln(f/f0) over pairs near square at f0 whose angle sees the focal."""
    P = [p for p in P if np.isfinite(p[0]) and abs(p[1]) < gate and abs(p[2]) > gmin and abs(p[0]) < .4]
    if not P: return np.nan
    v = np.array([p[0] for p in P]); w = np.array([p[3]*p[2]**2 for p in P]); o = np.argsort(v); cw = np.cumsum(w[o]); return float(v[o][np.searchsorted(cw, cw[-1]/2)])


def images(half):
    out = []
    for d in lib.VIDEO:
        rec = lib.records(d)
        for n, r in enumerate(lib.pack(d, half)):
            z = r.load(); h, w = z['hw']; asp = h/w; fov = np.array([rec[m][r['id'], 'U']['fov'] for m in lib.ENS]); f0 = float(np.exp(np.log(.5/np.tan(np.radians(fov)/2)).mean())); t = z['truth_uvz'].astype(float)
            it = dict(d=d, key=(r['family'], r['scene'], r['id']), f0=f0, dt=float(np.log(z['K'][0, 0]/w/f0)))
            for tau in (.02, .01): it['T', tau] = pairs(my_planes(t[:, 0]-.5, (t[:, 1]-.5)*asp, t[:, 2], tau, n), f0)
            for reg in 'UK':
                L = lib.ensemble(z, reg).astype(float); H, W = L.shape; X, Y = np.meshgrid((np.arange(W)+.5)/W-.5, ((np.arange(H)+.5)/H-.5)*asp)
                it['e'+reg] = lib.err(L, t); it[reg, .01] = pairs(my_planes(X.ravel(), Y.ravel(), np.exp(L).ravel(), .01, n), f0)
            out.append(it)
    return out


def cached(name, make):
    p = CACHE/name
    if not p.exists():
        pickle.dump(make(), open(p, 'wb'))
    return pickle.load(open(p, 'rb'))


def tester():
    """The functions of test.py, without running its main()."""
    ns = dict(__file__=str(RA/'test.py'), __name__='tester'); exec((RA/'test.py').read_text().replace('\nmain()\n', '\n'), ns); return ns


def report(I, gate, gmin):
    """Focal error of the closed-form estimate on truth samples (T), no-focal maps (U) and true-focal maps (K); dt = ln(true/ensemble focal)."""
    print(f'--- gate {gate} deg, |d cos/d ln f| > {gmin}')
    for f in FAMS:
        J = [i for i in I if i['key'][0] == f]; dt = np.array([i['dt'] for i in J]); r = {s: np.array([estimate(i[s], gate, gmin) for i in J]) for s in (('T', .02), ('T', .01), ('U', .01), ('K', .01))}; line = [f]
        for (s, t), v in r.items():
            ok = np.isfinite(v); e = v[ok]-dt[ok]
            line.append(f'{s}{t} n {ok.sum()}/{len(ok)}'+(f' sd {e.std():.3f} |ra| {abs(e).mean():.3f} |ens| {abs(dt[ok]).mean():.3f}' if ok.sum() > 2 else ''))
        u, k = r['U', .01], r['K', .01]; b = np.isfinite(u) & np.isfinite(k); ok = np.isfinite(u)
        if b.sum() > 5:
            line.append(f'follow slope {(dt[b]*(k-u)[b]).sum()/(dt[b]**2).sum():.2f}; corr(proposed, needed correction) {np.corrcoef(u[ok], dt[ok])[0, 1]:.2f}')
        print('  '+' | '.join(line))


def moved(I, st, gate, gmin, lam):
    return {i['key']: i['eU'] for i in I}, {i['key']: i['eU']+st[i['d']]['k']*lam*float(np.nan_to_num(estimate(i['U', .01], gate, gmin))) for i in I}


def show(name, c):
    print(name, 'macro %.4f to %.4f, %.1f%% [%.1f, %.1f]' % (c['macro']['base'], c['macro']['new'], c['macro']['gain_pct'], *c['macro']['ci']), {f: '%.1f [%.1f, %.1f]' % (v['gain_pct'], *v['ci']) for f, v in c['families'].items()})


def solve2(pl, f0, s0, sigma, gate, area, G):
    """Tester's objective with the gate at the ensemble focal and optional area weights. Returns data-only ln f, fused ln f, posterior sd, data-only sd."""
    f = f0*np.exp(G); C = []; W = []
    for (p, a), (q, b) in itertools.combinations(pl, 2):
        c = ((p[0]*q[0]+p[1]*q[1])*f**2+p[2]*q[2])/np.sqrt(((p[0]**2+p[1]**2)*f**2+p[2]**2)*((q[0]**2+q[1]**2)*f**2+q[2]**2))
        if abs(c[len(G)//2]) <= np.sin(np.radians(gate)): C.append(c); W.append(min(a, b)/.1 if area else 1.)
    if not C: return None
    C = np.array(C); W = np.array(W)[:, None]; data = (W*.5*np.log1p((C/sigma)**2)).sum(0); a, b = int(data.argmin()), int((data+G**2/(2*s0**2)).argmin()); d = np.gradient(C, G, axis=1)
    info = lambda k: float((W[:, 0]*d[:, k]**2/(sigma**2*(1+(C[:, k]/sigma)**2))).sum()); return G[a], G[b], (info(b)+1/s0**2)**-.5, max(info(a), 1e-12)**-.5


if MODE == 'dev':
    I = cached('own_dev.pkl', lambda: images('dev')); T = tester(); st = T['stats_from_dev'](T['prepare']('dev'))
    for g in ((5, .3), (5, .5), (10, .3), (10, .7), (15, .15)):
        report(I, *g)
        for lam in (.5, 1):
            show(f'  |e|, step {lam}:', lib.compare(*moved(I, st, *g, lam)))
elif MODE == 'sweep':
    T = tester(); D = cached('tester_dev.pkl', lambda: (lambda D: (T['fit_planes'](D, T['CFG']), D)[1])(T['prepare']('dev'))); st = T['stats_from_dev'](D); rows = []
    for gate, sigma, area, s0, rule in itertools.product((3, 6, 10, 15), (.02, .05, .1, .2), (0, 1), (0, .03, .05), (2, 3)):
        b, n, cov = {}, {}, 0
        for i in D:
            k = (i['fam'], i['scene'], i['id']); b[k] = n[k] = i['eU']; s = solve2(i['pl_U'], i['f0'], s0 or st[i['d']]['s0'], sigma, gate, area, T['GRID'])
            if s and s[rule] <= .07: n[k] = i['eU']+st[i['d']]['k']*s[1]; cov += i['d'] == 'arkv'
        c = lib.compare(b, n, draws=100); rows.append((c['families'][FAMS[0]]['gain_pct'], c['macro']['gain_pct'], cov/400, dict(gate=gate, sigma=sigma, area=area, s0=s0 or 'other sets', rule=['posterior', 'data only'][rule-2])))
    rows.sort(key=lambda r: -r[0]); used = [r for r in rows if r[2] >= .3]
    print(len(rows), 'settings, best ARKit gain', rows[0][0], 'best macro gain', max(r[1] for r in rows), '; with ARKit coverage >= .3:', len(used), 'best', used[0], 'worst', used[-1])
elif MODE == 'judge':
    T = tester(); st = T['stats_from_dev'](T['prepare']('dev')); J = T['prepare']('judge'); T['fit_planes'](J, T['CFG']); T['run'](J, st, T['CFG'])
    for s in ('truth', 'U'):
        for f, r in T['focal_report'](J, s).items(): print(s, f, {k: round(v, 3) for k, v in r.items()})
    print('follow', T['follow'](J))
    I = cached('own_judge.pkl', lambda: images('judge')); report(I, 5, .5)
    show("tester's nominal method:", lib.judge('physics-2', *T['scores'](J, st, 'fused'), note="check: tester's nominal fused focal"))
    show('true focal, same accepted images:', lib.judge('physics-2', *T['scores'](J, st, 'true'), note='check: control, true focal on the accepted images'))
    show('own method:', lib.judge('physics-2', *moved(I, st, 5, .5, .5), note='check: own plane fitter and closed form, gate 5 deg, slope .5, half step'))
elif MODE == 'tester':
    """Dev half only: synthetic sanity check, tau_model 0.02 runs, and a more generous oracle (images whose truth data alone give sd <= 0.07)."""
    import numpy as np, json, contextlib, io
    exec(open('test.py').read().replace('\nmain()\n', '\n').replace('Path(__file__).resolve().parent', 'Path.cwd()'))

    # synthetic: floor, two walls, camera pitched and yawed; true focal 1.1 image widths, prior 10% off
    def synth(noise, yaw=35, pitch=20):
        ft = 1.1; x, y = np.meshgrid((np.arange(96)+.5)/96-.5, ((np.arange(128)+.5)/128-.5)*4/3); x, y = x.ravel(), y.ravel()
        a, b = np.radians(yaw), np.radians(pitch)
        R = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])@np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        inv = [np.stack([x/ft, y/ft, np.ones_like(x)], 1)@(R@n)/d for n, d in (([0, 1, 0], 1.4), ([0, 0, 1], 4.0), ([1, 0, 0], 2.0))]
        z = 1/np.maximum.reduce(inv+[np.full_like(x, 1e-3)])
        z = z*np.exp(noise*np.random.default_rng(1).standard_normal(len(z)))
        pl = planes(x, y, z, 0.02 if noise else 0.01)
        s = solve(pl, ft*1.1, 0.1, 0.05)
        print('synthetic noise', noise, 'planes', len(pl), 'ln(f_ra/true)', round(s['ra']+np.log(1.1), 4), 'fused', round(s['fu']+np.log(1.1), 4), 'sd', round(s['sd'], 3), 'pairs', s['pairs'])
    synth(0); synth(0.005)

    dev = prepare('dev'); st = stats_from_dev(dev)
    for tau in (0.01, 0.02):
        cfg = dict(CFG, tau_model=tau); fit_planes(dev, cfg)
        for sigma in (0.03, 0.05, 0.1):
            run(dev, st, dict(cfg, sigma=sigma))
            if tau == 0.02:
                r = focal_report(dev, 'U'); b, n = scores(dev, st, 'fused'); c = lib.compare(b, n)
                print('tau', tau, 'sigma', sigma, {f: {k: round(v[k], 3) for k in ('coverage', 'abs_f0', 'abs_fused', 'sd_ra', 'corr_ra_ens') if k in v} for f, v in r.items() if f in ('all', 'ARKitScenes-video')},
                      'follow', round(follow(dev)['all']['slope'], 2), 'gain macro', round(c['macro']['gain_pct'], 2), 'ARKit', round(c['families']['ARKitScenes-video']['gain_pct'], 2))
            else:
                for f in ['all']+sorted({i['fam'] for i in dev}):
                    x = np.array([np.log(i['f0']/i['ft'])+i['s_truth']['ra'] for i in dev if f in ('all', i['fam']) and i['s_truth']['pairs'] and i['s_truth']['sd_data'] <= 0.07])
                    if len(x) > 2:
                        print('oracle observable-only sigma', sigma, f, 'n', len(x), 'sd', round(float(x.std()), 3), 'mad_sd', round(float(1.4826*np.median(abs(x-np.median(x)))), 3), 'median abs', round(float(np.median(abs(x))), 3))
    print('ensemble focal sd / mean abs on dev', {f: (round(float(np.std([np.log(i['f0']/i['ft']) for i in dev if i['fam'] == f])), 3), round(float(np.mean([abs(np.log(i['f0']/i['ft'])) for i in dev if i['fam'] == f])), 3)) for f in sorted({i['fam'] for i in dev})})
