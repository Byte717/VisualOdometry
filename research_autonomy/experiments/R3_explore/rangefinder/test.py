"""distillation-1 step 1 and weak-supervision-1 step 1: a SIMULATED autofocus distance (truth in a window, plus noise).
usage: test.py dev | judge"""
import json, sys, collections
import numpy as np
from scipy import optimize, stats
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))
import lib

HERE = __import__('pathlib').Path(__file__).resolve().parent
# frozen primary configuration
WIN, POS, SD, CENS, GATE, PIVOT, NU, MINPTS, SEED = .15, (.5, .5), .05, 5.0, 3.0, np.log(2.0), 4, 5, 0
SETS = {'ETH3D': 'eth3d', 'ARKit': 'arkv', 'AV2': 'av2'}


def load(d, half):
    out = []
    for r in lib.pack(d, half):
        z = r.load(); u = z['truth_uvz']; lz = np.log(u[:, 2].astype(float))
        out.append(dict(key=(r['family'], r['scene'], r['id']), fam=r['family'], uv=u[:, :2], lz=lz,
                        U=lib.sample(lib.ensemble(z, 'U'), u).astype(float), K=lib.sample(lib.ensemble(z, 'K'), u).astype(float)))
        assert np.isfinite(out[-1]['U']).all() and np.isfinite(out[-1]['K']).all(), r['id']
    return out


def window(im, win=WIN, pos=POS):
    """(ln median truth depth, ln median U depth, ln median K depth) at truth samples in the window, or None."""
    m = (np.abs(im['uv'][:, 0]-pos[0]) <= win/2) & (np.abs(im['uv'][:, 1]-pos[1]) <= win/2)
    if m.sum() < MINPTS:
        return None
    return float(np.median(im['lz'][m])), float(np.median(im['U'][m])), float(np.median(im['K'][m]))


def noise(im, sd, seed=SEED):
    return sd*np.random.default_rng([seed, int(lib._h(im['key'][2])[:12], 16)]).standard_normal()


def e_of(L, im):
    return float(np.median(L-im['lz']))


def labels(ims, win=WIN, pos=POS, sd=SD, seed=SEED, cens=CENS, bias=0.0):
    out = []
    for im in ims:
        w = window(im, win, pos)
        if w is None:
            continue
        lt = w[0]+noise(im, sd, seed)+bias
        c = lt > np.log(cens)
        out.append(dict(im=im, lt=lt, x=w[1], r=w[1]-(np.log(cens) if c else lt), cens=bool(c), e=e_of(im['U'], im)))
    return out


def fit(x, r, cens):
    """Student-t regression r = a + b (x - PIVOT); censored rows are left-censored (true r below the recorded bound)."""
    x, r, cens = np.asarray(x)-PIVOT, np.asarray(r), np.asarray(cens, bool)
    def nll(p):
        a, b, ls = p; s = np.exp(np.clip(ls, -6, 2)); z = (r-a-b*x)/s
        return -(stats.t.logpdf(z[~cens], NU)-np.log(s)).sum()-stats.t.logcdf(z[cens], NU).sum()
    best = min((optimize.minimize(nll, p0, method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-9, maxiter=5000)) for p0 in ([0, 0, -2], [.1, .05, -1.5])), key=lambda o: o.fun)
    return dict(a=float(best.x[0]), b=float(best.x[1]), s=float(np.exp(best.x[2])), n=len(r), censored=int(cens.sum()))


def fit_labels(ims, mode='tobit', gate=GATE, **kw):
    """mode: tobit (select on predicted AF depth, censor), drop (select on predicted, discard censored), truthsel (keep valid readings only, no prediction selection)."""
    L = labels(ims, **kw)
    if mode != 'truthsel':
        L = [l for l in L if l['x'] < np.log(gate)]
    if mode != 'tobit':
        L = [l for l in L if not l['cens']]
    return fit([l['x'] for l in L], [l['r'] for l in L], [l['cens'] for l in L])


def fit_ceiling(ims, gate=GATE):
    """Same correction, fitted on true image-median labels (noise-free, uncensored)."""
    S = [(float(np.median(im['U'])), e_of(im['U'], im)) for im in ims]
    S = [s for s in S if s[0] < np.log(gate)]
    return fit([s[0] for s in S], [s[1] for s in S], [False]*len(S))


def apply(p, ims, gate=GATE):
    base, new = {}, {}
    for im in ims:
        L = im['U']; d = np.where(L < np.log(gate), p['a']+p['b']*(L-PIVOT), 0.0)
        base[im['key']] = e_of(L, im); new[im['key']] = e_of(L-d, im)
    return base, new


def label_stats(ims, win=WIN, pos=POS, sd=SD, seed=SEED, cens=None):
    """r - e, r = ln(pred AF / simulated reading). cens: drop readings beyond it (None = keep all)."""
    L = labels(ims, win, pos, sd, seed, cens=np.inf)
    if cens:
        L = [l for l in L if l['lt'] <= np.log(cens)]
    out = {}
    for name in ['all']+sorted({im['fam'] for im in ims}):
        d = np.array([l['r']-l['e'] for l in L if name in ('all', l['im']['fam'])])
        if len(d) < 2:
            out[name] = dict(n=len(d), of=sum(name in ('all', i['fam']) for i in ims)); continue
        out[name] = dict(n=len(d), of=sum(name in ('all', i['fam']) for i in ims), mean=float(d.mean()), sd=float(d.std(ddof=1)),
                         med=float(np.median(d)), robust_sd=float(1.4826*np.median(np.abs(d-np.median(d)))))
    return out


def focus(ims, err=0.0, steps=False, win=WIN, pos=POS, seed=SEED):
    """weak-supervision-1: ln S_A - ln S_true with the true-focal ensemble. S_A = reading / K depth in window."""
    d, fam = [], []
    for im in ims:
        w = window(im, win, pos)
        if w is None:
            continue
        lt = w[0]+noise(im, err, seed)
        if steps:   # ten log-spaced intervals 0.3-5 m, reading = geometric midpoint, clipped at the ends
            q = np.log(5/.3)/10
            lt = np.log(.3)+q*(np.clip(np.floor((lt-np.log(.3))/q), 0, 9)+.5)
        d.append((lt-w[2])-(-e_of(im['K'], im))); fam.append(im['fam'])
    d, fam = np.array(d), np.array(fam); out = {}
    for name in sorted({im['fam'] for im in ims}):
        x = d[fam == name]
        out[name] = dict(n=len(x), of=sum(i['fam'] == name for i in ims), mean=float(x.mean()), sd=float(x.std(ddof=1)),
                         robust_sd=float(1.4826*np.median(np.abs(x-np.median(x)))), med_abs=float(np.median(np.abs(x))))
    return out


def boot_sd(ims, draws=2000):
    """Scene-bootstrap interval of sd(ln S_A - ln S_true), perfect reading, per family."""
    out = {}
    for fam in sorted({im['fam'] for im in ims}):
        by = collections.defaultdict(list)
        for im in ims:
            w = window(im)
            if im['fam'] == fam and w:
                by[im['key'][1]].append((w[0]-w[2])+e_of(im['K'], im))
        V = list(by.values()); rng = np.random.default_rng(0)
        out[fam] = dict(scenes=len(V), ci=[float(v) for v in np.percentile([np.std(np.concatenate([V[i] for i in rng.integers(0, len(V), len(V))]), ddof=1) for _ in range(draws)], [2.5, 97.5])])
    return out


def clipping(ims):
    """Effect on e of keeping only truth below 5 m, on images where enough samples remain."""
    out = {}
    for fam in sorted({im['fam'] for im in ims}):
        d = []; share = []
        for im in ims:
            if im['fam'] != fam:
                continue
            m = im['lz'] < np.log(5); share.append(1-m.mean())
            if m.sum() >= 200:
                d.append(np.median((im['U']-im['lz'])[m])-e_of(im['U'], im))
        out[fam] = dict(n=len(d), of=len(share), share_truth_beyond_5m=float(np.mean(share)), mean_shift_in_e=float(np.mean(d)) if d else None,
                        share_pred_beyond_4p5m=float(np.mean([(im['U'] > np.log(4.5)).mean() for im in ims if im['fam'] == fam])),
                        mean_e=float(np.mean([e_of(im['U'], im) for im in ims if im['fam'] == fam])))
    return out


def scenes(ims):
    return {f: len({i['key'][1] for i in ims if i['fam'] == f}) for f in sorted({i['fam'] for i in ims})}


def dev():
    D = {k: load(v, 'dev') for k, v in SETS.items()}
    R = dict(scenes_dev={k: scenes(v) for k, v in D.items()})
    R['label'] = {k: label_stats(D[k]) for k in ('ETH3D', 'ARKit')}
    R['label_censored_readings_dropped'] = {k: label_stats(D[k], cens=CENS) for k in ('ETH3D', 'ARKit')}
    R['label_noise_window_sweep'] = [dict(set=k, win=w, pos=p, noise_sd=s, **label_stats(D[k], w, p, s)['all'])
                                     for k in ('ETH3D', 'ARKit') for w, p in [(.08, POS), (.15, POS), (.33, POS), (.15, (.5, .7)), (.15, (.5, .3)), (.15, (.3, .5)), (.15, (.7, .5))] for s in (0, .05, .1, .2)]
    R['clipping'] = {k: clipping(D[k]) for k in ('ETH3D', 'ARKit')}
    R['fits'] = {}; R['cross'] = {}
    for src, tgt in (('ETH3D', 'ARKit'), ('ARKit', 'ETH3D')):
        P = dict(tobit=fit_labels(D[src]), drop=fit_labels(D[src], 'drop'), truthsel=fit_labels(D[src], 'truthsel'), ceiling=fit_ceiling(D[src]))
        R['fits'][src] = P
        R['cross'][f'{src}->{tgt}'] = {m: lib.compare(*apply(p, D[tgt])) for m, p in P.items()}
        R['cross'][f'{src}->AV2'] = lib.compare(*apply(P['tobit'], D['AV2']))
        sweep = []
        for w, p, s, b in [(w, p, s, 0) for w, p in [(.08, POS), (.15, POS), (.33, POS), (.15, (.5, .7)), (.15, (.5, .3))] for s in (0, .05, .1, .2)]+[(WIN, POS, SD, -.03), (WIN, POS, SD, .03)]:
            q = fit_labels(D[src], win=w, pos=p, sd=s, bias=b); c = lib.compare(*apply(q, D[tgt]))['macro']
            sweep.append(dict(win=w, pos=p, sd=s, sensor_bias=b, a=q['a'], b=q['b'], n=q['n'], censored=q['censored'], gain=c['gain_pct'], ci=c['ci']))
        g = [lib.compare(*apply(fit_labels(D[src], seed=i), D[tgt]))['macro']['gain_pct'] for i in range(20)]
        R['cross'][f'{src}->{tgt} sweep'] = sweep
        R['cross'][f'{src}->{tgt} 20 seeds'] = dict(min=min(g), median=float(np.median(g)), max=max(g))
    R['focus'] = {}
    for k, ims in (('ARKit', D['ARKit']), ('ETH3D-indoor', [i for i in D['ETH3D'] if i['fam'] == 'ETH3D-indoor'])):
        R['focus'][k] = dict(perfect=focus(ims), err5=focus(ims, .05), err10=focus(ims, .1), err20=focus(ims, .2), steps=focus(ims, 0, True),
                             windows={f'{w},{p}': focus(ims, 0, False, w, p) for w, p in [(.05, POS), (.33, POS), (1.0, POS), (.15, (.5, .7)), (.15, (.5, .3))]})
    return R


def judge():
    D = {k: load(v, 'dev') for k, v in SETS.items()}
    J = {k: load(v, 'judge') for k, v in SETS.items()}
    R = dict(scenes_judge={k: scenes(v) for k, v in J.items()})
    R['label'] = {k: label_stats(J[k]) for k in ('ETH3D', 'ARKit')}
    R['clipping'] = {k: clipping(J[k]) for k in ('ETH3D', 'ARKit')}
    F = {s: dict(tobit=fit_labels(D[s]), drop=fit_labels(D[s], 'drop'), truthsel=fit_labels(D[s], 'truthsel'), ceiling=fit_ceiling(D[s])) for s in ('ETH3D', 'ARKit')}
    R['fits'] = F
    def both(m):
        base, new = {}, {}
        for src, tgt in (('ETH3D', 'ARKit'), ('ARKit', 'ETH3D')):
            b, n = apply(F[src][m], J[tgt]); base.update(b); new.update(n)
        return base, new
    def av2():
        base, new = {}, {}
        for src in F:
            b, n = apply(F[src]['tobit'], J['AV2']); R.setdefault('av2', {})[f'fit {src}'] = lib.compare(b, n)
        return b, n   # the ARKit-fit arm is the logged one; both arms are in result.json
    for name, m, note in [('tobit', 'tobit', 'main: ETH3D-dev fit on ARKit and ARKit-dev fit on ETH3D'), ('ceiling', 'ceiling', 'control: true-label ceiling'),
                          ('drop', 'drop', 'control: no censoring term'), ('truthsel', 'truthsel', 'control: no censoring, no predicted-depth selection')]:
        base, new = both(m)
        R[name] = dict(all=lib.judge('distillation-1', base, new, note))
        for src, tgt in (('ETH3D', 'ARKit'), ('ARKit', 'ETH3D')):
            k = [x for x in base if x[0].startswith(tgt)]
            R[name][f'{src}->{tgt}'] = lib.compare({x: base[x] for x in k}, {x: new[x] for x in k})
    b, n = av2()
    R['av2_logged'] = lib.judge('distillation-1', b, n, 'control: Argoverse2 do-no-harm, ARKit-dev fit')
    ind = [i for i in J['ETH3D'] if i['fam'] == 'ETH3D-indoor']
    R['focus'] = {k: dict(perfect=focus(x), err5=focus(x, .05), err10=focus(x, .1), err20=focus(x, .2), steps=focus(x, 0, True), sd_ci=boot_sd(x)) for k, x in (('ARKit', J['ARKit']), ('ETH3D-indoor', ind))}
    return R


def main(argc: int, *argv: str) -> int:
    mode = argv[1]
    R = dict(dev=dev, judge=judge)[mode]()
    (HERE/f'{mode}.json').write_text(json.dumps(R, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
