"""Independent check of rangefinder/test.py (own loader, own window, own likelihood; only lib is shared).
usage: check.py [log] | check.py extra | check.py bench     (log writes to judge_log.jsonl)"""
import collections, json, sys
from pathlib import Path
import numpy as np
from scipy import optimize, stats
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lib

LN2, LN3, LN5 = np.log(2), np.log(3), np.log(5)


def load(d):
    out, gap = [], []
    rec = lib.records(d)
    for r in lib.pack(d, 'all'):
        z = r.load(); t = z['truth_uvz'].astype(float); o = dict(fam=r['family'], scene=r['scene'], id=r['id'], half=r['half'], u=t[:, 0], v=t[:, 1], t=np.log(t[:, 2]))
        for g in 'UK':
            m = [np.log(z[f'{n}_{g}'].astype(float)) for n in lib.ENS]; h, w = m[0].shape
            i, j = np.minimum((t[:, 1]*h).astype(int), h-1), np.minimum((t[:, 0]*w).astype(int), w-1)
            o[g] = np.mean([x[i, j] for x in m], 0); o['e'+g] = np.median(o[g]-o['t'])
            for n, x in zip(lib.ENS, m):   # sampling check against the saved per-image error
                q = rec.get(n, {}).get((r['id'], g))
                if q and q.get('e_med') is not None:
                    gap.append(abs(np.median(x[i, j]-o['t'])-q['e_med']))
        out.append(o)
    return out, dict(n=len(gap), median=float(np.median(gap)), max=float(np.max(gap))) if gap else None


def win(o, side=.15, c=(.5, .5)):
    return (abs(o['u']-c[0]) <= side/2) & (abs(o['v']-c[1]) <= side/2)


def reading(o, seed=0, sd=.05, minpts=5, off=0., **k):
    """(ln reading, ln predicted window depth) or None. seed 0 uses the tester's noise draw so the main number can be reproduced."""
    m = win(o, **k)
    if m.sum() < minpts:
        return None
    n = np.random.default_rng([seed, int(lib._h(o['id'])[:12], 16)]).standard_normal() if sd else 0.
    return np.median(o['t'][m])+sd*n+off, np.median(o['U'][m])


def tfit(x, r, cens=None, slope=True):
    x, r = np.asarray(x)-LN2, np.asarray(r); cens = np.zeros(len(r), bool) if cens is None else np.asarray(cens)
    def nll(p):
        s = np.exp(np.clip(p[1], -6, 2)); q = (r-p[0]-(p[2]*x if slope else 0))/s
        return -np.sum(stats.t.logpdf(q[~cens], 4)-np.log(s))-np.sum(stats.t.logcdf(q[cens], 4))
    o = min((optimize.minimize(nll, p0[:3 if slope else 2], method='Nelder-Mead', options=dict(maxiter=8000, xatol=1e-7, fatol=1e-10)) for p0 in ([0, -2, 0], [.1, -1.5, .05])), key=lambda a: a.fun)
    return float(o.x[0]), float(o.x[2]) if slope else 0., float(o.fun)


def fit(S, kind='sim', gate=LN3, slope=True, **k):
    x, r, c = [], [], []
    for o in S:
        if kind == 'true':
            a, b = np.median(o['U']), o['eU']; z = False
        else:
            q = reading(o, **k)
            if q is None:
                continue
            z = q[0] > LN5; a, b = q[1], q[1]-min(q[0], LN5)
        if a < gate:
            x.append(a); r.append(b); c.append(z)
    a, b, _ = tfit(x, r, c, slope); return dict(a=a, b=b, gate=gate, n=len(r), cens=int(np.sum(c)))


def correct(p, T):
    B, N = {}, {}
    for o in T:
        k = (o['fam'], o['scene'], o['id']); B[k] = float(o['eU'])
        L = o['U']; N[k] = float(np.median(L-np.where(L < p['gate'], p['a']+p['b']*(L-LN2), 0)-o['t']))
    return B, N


def gain(p, T):
    r = lib.compare(*correct(p, T))['macro']; return [round(r['gain_pct'], 1)]+[round(x, 1) for x in r['ci']]


def focus(S, f, minpts=5, ratio=False, point=False, **k):
    """ln S_A - ln S_true with the true-focal ensemble and a perfect distance."""
    d, e, sc = [], [], []
    for o in S:
        if o['fam'] != f:
            continue
        m = win(o, **k)
        if m.sum() < minpts:
            continue
        if point:   # one true point nearest the window centre, against the prediction at that point
            i = np.argmin((o['u']-.5)**2+(o['v']-.5)**2); a = o['t'][i]-o['K'][i]
        else:
            a = np.median((o['t']-o['K'])[m]) if ratio else np.median(o['t'][m])-np.median(o['K'][m])
        d.append(a+o['eK']); e.append(o['eK']); sc.append(o['scene'])
    return np.array(d), np.array(e), np.array(sc)


def sdrow(d, e, sc):
    by = [d[sc == s] for s in sorted(set(sc))]; rng = np.random.default_rng(1)
    B = [np.std(np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]), ddof=1) for _ in range(2000)]
    return dict(n=len(d), scenes=len(by), sd=round(float(d.std(ddof=1)), 5), ci=[round(float(x), 3) for x in np.percentile(B, [2.5, 97.5])], share_boot_over_08=round(float(np.mean(np.array(B) > .08)), 2),
                robust=round(float(1.4826*np.median(abs(d-np.median(d)))), 4), sd_e=round(float(e.std(ddof=1)), 4), mean_abs_e=round(float(abs(e).mean()), 4), mean_abs_label_err=round(float(abs(d).mean()), 4),
                mean_abs_e_const_oracle=round(float(abs(e-np.median(e)).mean()), 4), corr_label_truth=round(float(np.corrcoef(e-d, e)[0, 1]), 3), over_15pct=round(float((abs(d) > .15).mean()), 3))


def extra(E, A, V, H):
    show = lambda n, x: print(f'{n}: {json.dumps(x, default=float)}', flush=True)
    Ed, Ej, Ad, Aj = H(E, 'dev'), H(E, 'judge'), H(A, 'dev'), H(A, 'judge')
    show('scenes', {f'{f} {h}': sorted({o['scene'] for o in S if o['fam'] == f and o['half'] == h}) for S in (E,) for f in ('ETH3D-indoor', 'ETH3D-outdoor') for h in ('dev', 'judge')})
    # best this correction form can reach when a, b are chosen on the target itself (upper bound on what any label could give)
    for g in (3, 4, 5, 1000):
        R = {}
        for nm, T in (('A judge', Aj), ('A all', A), ('E judge', Ej), ('E all', E)):
            c = [(gain(dict(a=a, b=b, gate=np.log(g)), T), a, b) for a in np.arange(-.05, .30, .025) for b in np.arange(-.3, .31, .1)]
            m = max(c, key=lambda q: q[0][0]); R[nm] = [m[0], round(m[1], 3), round(m[2], 1)]
        show(f'best possible on target, gate {g} m', R)
    # constant only against constant + slope, gates 3 and 5 m, 40 noise draws
    for g in (3, 5):
        for nm, S, T in (('E dev->A judge', Ed, Aj), ('E judge->A judge', Ej, Aj), ('E all->A all', E, A), ('A dev->E judge', Ad, Ej), ('A all->E all', A, E)):
            Q = lambda sl: [gain(fit(S, seed=i, gate=np.log(g), slope=sl), T)[0] for i in range(40)]
            show(f'gate {g} m {nm}: const+slope, const only (median, min, max, share >= 8)', [[round(float(x), 2) for x in (np.median(q), min(q), max(q), np.mean(np.array(q) >= 8))] for q in (Q(True), Q(False))])
    p = fit(Ed, slope=False); q = fit(Ad, slope=False); show('constants', [p, q])
    b, n = correct(p, Aj); b2, n2 = correct(q, Ej); show('constant-only, judge', (lib.judge('distillation-1', {**b, **b2}, {**n, **n2}, 'check: constant only, slope dropped (post hoc)') if 'log' in sys.argv else lib.compare({**b, **b2}, {**n, **n2}))['macro'])
    # is the near-range bias shared by other sets? signed error of the same four members, published results, no intrinsics
    P = [lib.published(m) for m in lib.ENS]; ks = set.intersection(*map(set, P)); by = collections.defaultdict(lambda: collections.defaultdict(list))
    for k in ks:
        by[k[0]][k[1]].append(np.mean([q[k] for q in P]))
    show('published sets: scenes, scene-mean e, |e|, |e - .05|, |e - .08|', {s: [len(v)]+[round(float(np.mean([np.mean(f(np.array(x))) for x in v.values()])), 3) for f in (lambda x: x, abs, lambda x: abs(x-.05), lambda x: abs(x-.08))] for s, v in by.items()})
    # which ARKit images make the tail of weak-supervision-1
    d, e, sc = focus(Aj, 'ARKitScenes-video'); o = np.argsort(-abs(d)); show('tail: share of variance from the worst 3% and 5% of images; sd without them', [[float((d[o[:int(k*len(d))]]**2).sum()/(d**2).sum()), float(d[o[int(k*len(d)):]].std(ddof=1))] for k in (.03, .05)])
    show('mean |label error| with 0, 5, 10, 20% reading error against mean |e|', {f: [[round(float(np.mean(abs(focus(S, f)[0]+np.random.default_rng(7).standard_normal(len(focus(S, f)[0]))*x))), 4) for x in (0, .05, .1, .2)], round(float(abs(focus(S, f)[1]).mean()), 4)] for f, S in (('ARKitScenes-video', A), ('ETH3D-indoor', E))})
    return 0


def bench():
    """Is the bias the same sign on every near-range set? Published per-image errors of the four members, images whose predicted median depth is under 3 m."""
    P = [lib.published(m) for m in lib.ENS]; ks = set.intersection(*map(set, P))
    for s in sorted({k[0] for k in ks}):
        try:
            R = lib.records(f'bench/{s}')['moge2']
        except KeyError:
            print(s, 'no saved depth records'); continue
        ids = {i: float(np.median(r['lz'])) for (i, g), r in R.items() if r.get('lz') is not None}
        E = {k: float(np.mean([p[k] for p in P])) for k in ks if k[0] == s}
        M = {k: next((ids[c] for c in (k[2], Path(k[2]).stem, str(k[2]).rsplit('.', 1)[0]) if c in ids), None) for k in E}
        hit = [k for k in E if M[k] is not None]; near = [k for k in hit if M[k]+E[k] < LN3]
        sc = lambda K, f: float(np.mean([np.mean([f(E[k]) for k in K if k[1] == g]) for g in {k[1] for k in K}])) if K else None
        print(s, json.dumps(dict(images=len(E), matched=len(hit), near=len(near), near_scenes=len({k[1] for k in near}), mean_e_near=sc(near, lambda x: x), abs_near=sc(near, abs), abs_near_minus_06=sc(near, lambda x: abs(x-.06)))), 'example ids', next(iter(ids), None), next(iter(E))[2])
    return 0


def main(argc: int, *argv: str) -> int:
    if 'bench' in argv:
        return bench()
    log = 'log' in argv; show = lambda n, x: print(f'{n}: {json.dumps(x, default=float)}', flush=True)
    E, g1 = load('eth3d'); A, g2 = load('arkv'); V, g3 = load('av2'); show('sampling vs saved e_med', [g1, g2, g3])
    H = lambda S, h: [o for o in S if o['half'] == h]
    Ed, Ej, Ad, Aj = H(E, 'dev'), H(E, 'judge'), H(A, 'dev'), H(A, 'judge')
    if 'extra' in argv:
        return extra(E, A, V, H)
    # 1. main number and ceiling
    pE, pA, cE, cA = fit(Ed), fit(Ad), fit(Ed, 'true'), fit(Ad, 'true')
    show('main fits', [pE, pA]); show('main E->A judge', gain(pE, Aj)); show('main A->E judge', gain(pA, Ej)); show('ceiling E->A, A->E', [cE, gain(cE, Aj), cA, gain(cA, Ej)])
    if log:
        for nm, p, q in (('check: main reproduced', pE, pA), ('check: ceiling reproduced', cE, cA)):
            b, n = correct(p, Aj); b2, n2 = correct(q, Ej); show(nm, lib.judge('distillation-1', {**b, **b2}, {**n, **n2}, nm)['macro'])
    # 2. is 4.2% one noise draw, one source half, one target half?
    for nm, S, T in (('E dev->A judge', Ed, Aj), ('E dev->A dev', Ed, Ad), ('E judge->A judge', Ej, Aj), ('E all->A judge', E, Aj), ('E all->A all', E, A), ('A dev->E judge', Ad, Ej), ('A all->E all', A, E)):
        G = [gain(fit(S, seed=i), T)[0] for i in range(1, 41)]; p0, c = fit(S, sd=0.), fit(S, 'true')
        show(nm, dict(seed0=gain(fit(S), T), seeds_med_min_max=[np.median(G), min(G), max(G)], share_ge_8=np.mean(np.array(G) >= 8), noise0=[p0, gain(p0, T)], ceiling=[c, gain(c, T)], oracle_fit_on_target=gain(fit(T, 'true'), T)))
    # 3. trivial control: constant only; gate choice; no predicted-depth gate at all
    for nm, S, T in (('E all->A all', E, A), ('E dev->A judge', Ed, Aj), ('A all->E all', A, E), ('A dev->E judge', Ad, Ej)):
        show('const only '+nm, [gain(fit(S, slope=False), T), 'true labels', gain(fit(S, 'true', slope=False), T)])
        show('gate sweep '+nm, {f'{np.exp(g):.1f}m': [fit(S, gate=g)['cens'], gain(fit(S, gate=g), T), gain(fit(S, 'true', gate=g), T)] for g in np.log([2, 2.5, 3, 4, 5, 1000])})
    show('flat minus c, A judge / A all / E judge / E all', {c: [gain(dict(a=c, b=0, gate=99), T) for T in (Aj, A, Ej, E)] for c in (.02, .04, .06, .08)})
    b, n = correct(pE, Aj); by = collections.defaultdict(list)
    for k in b:
        by[k[1]].append((b[k], abs(b[k]), abs(n[k])))
    show('ARKit judge per scene: mean e, |e| before, after', {s: [round(float(x), 3) for x in np.mean(v, 0)] for s, v in by.items()})
    show('argoverse: share of images whose median pixel is under 3 m; gain with no gate', [np.mean([np.median(o['U']) < LN3 for o in V]), gain({**fit(E), 'gate': 99}, V)])
    # 4. weak-supervision-1
    I = 'ETH3D-indoor'; K = 'ARKitScenes-video'
    for f, S in ((K, A), (I, E)):
        for h in ('judge', 'dev', 'all'):
            show(f'focus {f} {h}', sdrow(*focus(S if h == 'all' else H(S, h), f)))
        for nm, k in (('side .05', dict(side=.05)), ('side .10', dict(side=.10)), ('side .20', dict(side=.20)), ('side .33', dict(side=.33)), ('median of ratios', dict(ratio=True)), ('single centre point', dict(point=True)), ('min 1 pt', dict(minpts=1)), ('min 20 pts', dict(minpts=20)), ('low', dict(c=(.5, .7))), ('high', dict(c=(.5, .3))), ('left', dict(c=(.3, .5))), ('right', dict(c=(.7, .5)))):
            show(f'focus {f} judge, {nm}', [round(float(focus(H(S, h), f, **k)[0].std(ddof=1)), 4) for h in ('judge', 'dev')]+[round(float(focus(S, f, **k)[0].std(ddof=1)), 4), 'judge, dev, all'])
        d, e, sc = focus(H(S, 'judge'), f); show(f'focus {f} per scene: sd, mean d, max |d|', {s: [round(float(x), 3) for x in (d[sc == s].std(ddof=1), d[sc == s].mean(), abs(d[sc == s]).max())] for s in sorted(set(sc))})
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
