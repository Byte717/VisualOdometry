"""physics-2: right-angle focal from inverse-depth planes. Usage: test.py dev | judge"""
import sys, json, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); import lib

HERE = Path(__file__).resolve().parent
GRID = np.linspace(-0.4, 0.4, 321)                       # ln(f/f0)
CFG = dict(tau_model=0.01, tau_truth=0.02, sigma=0.05, iters=500, maxplanes=6, minfrac=0.04, gate_deg=15, gate_rng=0.2, accept_sd=0.07)


def planes(x, y, z, tau, seed=0):
    """Sequential RANSAC for 1/Z = a x + b y + c; inlier if the relative depth residual is below tau."""
    rng = np.random.default_rng(seed); ok = np.isfinite(z) & (z > 0); x, y, z = x[ok], y[ok], z[ok]
    N = len(z); A = np.stack([x*z, y*z, z], 1); left = np.arange(N); out = []; need = int(np.ceil(CFG['minfrac']*N))
    while len(out) < CFG['maxplanes'] and len(left) >= need:
        Al = A[left]; idx = rng.integers(0, len(left), (CFG['iters'], 3))
        M = Al[idx]; sv = np.linalg.svd(M, compute_uv=False); good = sv[:, -1] > 1e-8*sv[:, 0]
        if not good.any():
            break
        P = np.linalg.solve(M[good], np.ones((good.sum(), 3, 1)))[..., 0]
        cnt = np.concatenate([(np.abs(Al@P[i:i+100].T-1) < tau).sum(0) for i in range(0, len(P), 100)])
        inl = np.abs(Al@P[cnt.argmax()]-1) < tau
        for _ in range(2):
            if inl.sum() < 3:
                break
            p = np.linalg.lstsq(Al[inl], np.ones(inl.sum()), rcond=None)[0]; inl = np.abs(Al@p-1) < tau
        if inl.sum() < need:
            break
        out.append((p, inl.sum()/N)); left = left[~inl]
    return out


def solve(pl, f0, s0, sigma):
    """Returns right-angle-only ln f, fused ln f, posterior sd, number of gated pairs, data-only sd."""
    f = f0*np.exp(GRID); C = []
    for i in range(len(pl)):
        for j in range(i+1, len(pl)):
            p, q = pl[i][0], pl[j][0]
            c = ((p[0]*q[0]+p[1]*q[1])*f**2+p[2]*q[2])/np.sqrt(((p[0]**2+p[1]**2)*f**2+p[2]**2)*((q[0]**2+q[1]**2)*f**2+q[2]**2))
            if np.abs(c[np.abs(GRID) <= np.log(1+CFG['gate_rng'])]).min() <= np.sin(np.radians(CFG['gate_deg'])):
                C.append(c)
    if not C:
        return dict(ra=np.nan, fu=0.0, sd=s0, pairs=0, sd_data=np.inf)
    C = np.array(C); data = 0.5*np.log1p((C/sigma)**2).sum(0); post = data+GRID**2/(2*s0**2)
    d = np.gradient(C, GRID, axis=1)
    info = lambda k: float((d[:, k]**2/(sigma**2*(1+(C[:, k]/sigma)**2))).sum())
    a, b = int(data.argmin()), int(post.argmin())
    return dict(ra=float(GRID[a]), fu=float(GRID[b]), sd=float((info(b)+1/s0**2)**-0.5), pairs=len(C), sd_data=float(max(info(a), 1e-12)**-0.5))


def dataset(r):
    return r['family'].split('-')[0]


def prepare(half):
    """Per image: true and ensemble focal (units of image width), e for U/K maps."""
    out = []
    for d in lib.VIDEO:
        rec = lib.records(d)
        for r in lib.pack(d, half):
            z = r.load(); h, w = z['hw']; fx = float(z['K'][0, 0])/w
            fov = [rec[m][r['id'], 'U']['fov'] for m in lib.ENS]
            f0 = float(np.exp(np.mean([np.log(0.5/np.tan(np.radians(v)/2)) for v in fov])))
            eU = lib.err(lib.ensemble(z, 'U'), z['truth_uvz']); eK = lib.err(lib.ensemble(z, 'K'), z['truth_uvz'])
            out.append(dict(row=r, d=d, fam=r['family'], scene=r['scene'], id=r['id'], f0=f0, ft=fx, eU=eU, eK=eK, aspect=float(h)/w))
    return out


def fit_planes(I, cfg):
    """Planes for truth samples and for the U and K ensemble maps. Coordinates are centred on the image centre, in image widths."""
    for n, it in enumerate(I):
        z = it['row'].load(); t = z['truth_uvz']; asp = it['aspect']
        it['pl_truth'] = planes(t[:, 0]-0.5, (t[:, 1]-0.5)*asp, t[:, 2].astype(float), cfg['tau_truth'], n)
        for reg in 'UK':
            L = lib.ensemble(z, reg); H, W = L.shape
            x, y = np.meshgrid((np.arange(W)+0.5)/W-0.5, ((np.arange(H)+0.5)/H-0.5)*asp)
            it['pl_'+reg] = planes(x.ravel(), y.ravel(), np.exp(L.ravel().astype(float)), cfg['tau_model'], n)


def stats_from_dev(D):
    """Per dataset: focal prior sd s0 and focal-to-depth slope k, both fitted on the dev half of the other datasets (scene means weighted equally)."""
    out = {}
    for d in lib.VIDEO:
        sc = collections.defaultdict(list)
        for it in D:
            if it['d'] != d:
                x = np.log(it['ft']/it['f0']); sc[it['d'], it['scene']].append((x*x, x*(it['eK']-it['eU'])))
        by = collections.defaultdict(list)
        for (o, _), v in sc.items():
            by[o].append(np.nanmean(v, 0))
        m = np.mean([np.mean(v, 0) for v in by.values()], 0)
        out[d] = dict(s0=float(np.sqrt(m[0])), k=float(m[1]/m[0]))
    return out


def macro(I, val, sel):
    """Mean per scene, then per family, then over families, over selected images."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for it in I:
        if sel(it):
            by[it['fam']][it['scene']].append(val(it))
    fam = {f: float(np.mean([np.mean(v) for v in S.values()])) for f, S in by.items()}
    return (float(np.mean(list(fam.values()))) if fam else float('nan')), fam


def run(I, st, cfg):
    for it in I:
        for src in ('truth', 'U', 'K'):
            s = solve(it['pl_'+src], it['f0'], st[it['d']]['s0'], cfg['sigma'])
            s['acc'] = bool(s['pairs'] > 0 and s['sd'] <= cfg['accept_sd'])
            it['s_'+src] = s


def focal_report(I, src):
    le = lambda it: np.log(it['f0']/it['ft'])
    ra = lambda it: it['s_'+src]['ra']-le(it)*-1
    fu = lambda it: it['s_'+src]['fu']+le(it)
    acc = lambda it: it['s_'+src]['acc']
    rep = {}
    for name, sub in [('all', None)]+[(f, f) for f in sorted({i['fam'] for i in I})]:
        J = [i for i in I if sub is None or i['fam'] == sub]; A = [i for i in J if acc(i)]
        r = dict(images=len(J), pairs_any=sum(i['s_'+src]['pairs'] > 0 for i in J), accepted=len(A), coverage=len(A)/len(J),
                 data_only_observable=sum(i['s_'+src]['sd_data'] <= cfg_sd for i in J))
        if len(A) > 2:
            x = np.array([ra(i) for i in A]); y = np.array([le(i) for i in A])
            r.update(sd_ra=float(x.std()), mad_sd_ra=float(1.4826*np.median(abs(x-np.median(x)))), bias_ra=float(x.mean()),
                     abs_f0=macro(A, lambda i: abs(le(i)), lambda i: True)[0], abs_ra=macro(A, lambda i: abs(ra(i)), lambda i: True)[0],
                     abs_fused=macro(A, lambda i: abs(fu(i)), lambda i: True)[0],
                     corr_ra_ens=float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float('nan'))
        rep[name] = r
    return rep


cfg_sd = CFG['accept_sd']


def follow(I):
    """Circularity: slope of (right-angle focal from K maps - from U maps) on (true - ensemble focal). 1 = the depth map follows the focal it was given."""
    A = [i for i in I if i['s_U']['acc'] and i['s_K']['pairs'] > 0]
    out = {}
    for f in ['all']+sorted({i['fam'] for i in A}):
        B = [i for i in A if f in ('all', i['fam'])]
        x = np.array([np.log(i['ft']/i['f0']) for i in B]); y = np.array([i['s_K']['ra']-i['s_U']['ra'] for i in B])
        out[f] = dict(n=len(B), slope=float((x*y).sum()/(x*x).sum()), mean_true_minus_ens=float(x.mean()), mean_shift=float(y.mean()))
    return out


def scores(I, st, mode):
    base, new = {}, {}
    for it in I:
        k = (it['fam'], it['scene'], it['id']); base[k] = it['eU']; s = it['s_U']; dl = 0.0
        if s['acc']:
            dl = s['fu'] if mode == 'fused' else np.log(it['ft']/it['f0'])
        new[k] = it['eU']+st[it['d']]['k']*dl
    return base, new


def main():
    mode = sys.argv[1]
    dev = prepare('dev')
    st = stats_from_dev(dev)
    print('prior/slope', st)
    if mode == 'dev':
        for tau in (0.01, 0.02):
            cfg = dict(CFG, tau_model=tau); fit_planes(dev, cfg)
            for sigma in (0.03, 0.05, 0.1):
                cfg['sigma'] = sigma; run(dev, st, cfg)
                print('\n=== tau_model', tau, 'sigma', sigma)
                for src in ('truth', 'U', 'K'):
                    for f, r in focal_report(dev, src).items():
                        print(src, f, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
                print('follow', follow(dev))
                b, n = scores(dev, st, 'fused'); c = lib.compare(b, n)
                print('dev |e|', c['macro'], {f: (round(v['base'], 4), round(v['new'], 4), round(v['gain_pct'], 2)) for f, v in c['families'].items()})
    else:
        cfg = dict(CFG, **json.load(open(HERE/'frozen.json')))
        J = prepare('judge'); fit_planes(J, cfg); run(J, st, cfg)
        res = dict(cfg=cfg, stats=st, scenes={f: len({i['scene'] for i in J if i['fam'] == f}) for f in sorted({i['fam'] for i in J})},
                   focal={s: focal_report(J, s) for s in ('truth', 'U', 'K')}, follow=follow(J))
        res['score'] = lib.judge('physics-2', *scores(J, st, 'fused'), note='frozen fused right-angle focal')
        res['control_truefocal'] = lib.judge('physics-2', *scores(J, st, 'true'), note='control: true focal on the accepted images (ceiling)')
        json.dump(res, open(HERE/'result.json', 'w'), indent=1)
        print(json.dumps(res, indent=1))


main()
