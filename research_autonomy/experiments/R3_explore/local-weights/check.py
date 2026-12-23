"""Independent check of error-model-4 (truth-free weights from member differences). usage: check.py [judge]
Own estimator and own scorer (setlevel.py is not imported). `judge` also scores the judge half, two logged looks."""
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lib

PAIRS = list(itertools.combinations(range(4), 2))


def table(half, src='published'):
    """keys [(family, scene, image)], member errors E, image weights a (scene mean, then sums to 1 per family)."""
    H = lib.half_map()
    if src == 'published':
        U = [lib.published(m) for m in lib.ENS]
    else:
        U = [{(r['family'], r['scene'], i): r['e_med'] for d in lib.VIDEO for (i, g), r in lib.records(d)[m].items() if g == 'U'} for m in lib.ENS]
    assert all(set(u) == set(U[0]) for u in U), 'members cover different images'
    K = sorted(k for k in U[0] if half == 'all' or H[k[:2]] == half)
    E = np.array([[u[k] for u in U] for k in K]); fam = np.array([k[0] for k in K]); sc = np.array([k[0]+'|'+k[1] for k in K])
    _, inv, n = np.unique(sc, return_inverse=True, return_counts=True); a = 1/n[inv]
    for f in set(fam):
        a[fam == f] /= a[fam == f].sum()
    return K, E, fam, sc, a


def private(E, a, msd=False):
    """Closed form: with s_ij = Var(z_i - z_j) and S_i = sum_j s_ij, v_i = (S_i - T/3)/2, T = sum of the six s. Negative values refitted on the boundary by brute force."""
    a = a/a.sum(); s = np.zeros((4, 4))
    for i, j in PAIRS:
        d = E[:, i]-E[:, j]; s[i, j] = s[j, i] = a@d**2-(0 if msd else (a@d)**2)
    v = (s.sum(1)-s.sum()/2/3)/2
    if (v < 0).any():
        best = None
        for r in range(1, 5):
            for on in itertools.combinations(range(4), r):
                A = np.array([[float(k in (i, j) and k in on) for k in range(4)] for i, j in PAIRS]); b = np.array([s[p] for p in PAIRS])
                x = np.linalg.lstsq(A, b, rcond=None)[0]; x[[k for k in range(4) if k not in on]] = 0
                if (x >= -1e-12).all() and (best is None or ((A@x-b)**2).sum() < best[0]):
                    best = (((A@x-b)**2).sum(), x)
        v = best[1].clip(0)
    return v


def inv(v, t):
    w = 1/(v+t); return w/w.sum(-1, keepdims=True)


def score(E, W, fam, a):
    """W: per-image weights. Returns macro |e| of equal, macro of new, gain %, per-family gains."""
    b, n = np.abs(E.mean(1)), np.abs((E*W).sum(1)); F = sorted(set(fam.tolist())); B = np.array([a[fam == f]@b[fam == f] for f in F]); N = np.array([a[fam == f]@n[fam == f] for f in F])
    return B.mean(), N.mean(), 100*(1-N.mean()/B.mean()), dict(zip(F, (100*(1-N/B)).round(1).tolist()))


def fit_truth(E, a):
    """Convex weights minimising mean |e| with truth, softmax over many starts (check of the linear program)."""
    f = lambda x: a@np.abs(E@(np.exp(x-x.max())/np.exp(x-x.max()).sum())); R = np.random.default_rng(0)
    r = min((minimize(f, x0, method='Nelder-Mead', options=dict(maxiter=4000, xatol=1e-5, fatol=1e-9)) for x0 in R.normal(0, 2, (12, 4))), key=lambda r: r.fun)
    w = np.exp(r.x-r.x.max()); return w/w.sum()


def show(name, r):
    print(f'{name:52s} {r[0]:.4f} -> {r[1]:.4f}  {r[2]:+6.2f}%  worse {sum(g < 0 for g in r[3].values())}/{len(r[3])}  {r[3]}')


def setwise(E, fam, fn):
    W = np.empty_like(E)
    for f in set(fam):
        W[fam == f] = fn(fam == f)
    return W


def main(argc: int, *argv: str) -> int:
    for src in ('published', 'pack'):
        K, E, fam, sc, a = table('dev', src); F = sorted(set(fam.tolist())); print(f'\n== {src} dev: {len(K)} images, {len(set(sc))} scenes, {len(F)} families')
        V = {f: private(E[fam == f], a[fam == f]) for f in F}; t = float(np.median(np.concatenate(list(V.values()))))
        print('t', round(t, 5), {f: inv(V[f], t).round(3).tolist() for f in F})
        show('as written: 1/(v+t)', score(E, setwise(E, fam, lambda i: inv(V[fam[i][0]], t)), fam, a))
        for c in (0.1, .3, 3):
            show(f'  t x {c}', score(E, setwise(E, fam, lambda i: inv(V[fam[i][0]], c*t)), fam, a))
        show('  mean squared difference instead of variance', score(E, setwise(E, fam, lambda i: inv(private(E[i], a[i], True), t)), fam, a))
        show('TRUTH: 1/(true total variance + t)', score(E, setwise(E, fam, lambda i: inv(a[i]@(E[i]-a[i]@E[i])**2, t)), fam, a))
        show('TRUTH: 1/(true mean square + t)', score(E, setwise(E, fam, lambda i: inv(a[i]@E[i]**2, t)), fam, a))
        show('TRUTH: hindsight convex ceiling', score(E, setwise(E, fam, lambda i: fit_truth(E[i], a[i])), fam, a))
        D = E-setwise(E, fam, lambda i: a[i]@E[i])
        show('TRUTH: set bias of each member removed, same v', score(D, setwise(D, fam, lambda i: inv(V[fam[i][0]], t)), fam, a))
        r = []
        for f in F:
            i = fam == f; r.append(np.corrcoef(V[f].argsort().argsort(), (a[i]@np.abs(E[i])).argsort().argsort())[0, 1])
        print('rank correlation of v_i with true member mean |e|, per set:', dict(zip(F, np.round(r, 2).tolist())), 'mean', round(float(np.mean(r)), 2))
        # local version with a stand-in for DINO: predicted field of view, predicted log depth and set-free member disagreement
        if src == 'published':
            M = {(d, k[0]): r for d in F for k, r in lib.records('bench/'+d)['moge2'].items()}
            name = lambda k: (k[0], k[2]) if (k[0], k[2]) in M else (k[0], k[2].rsplit('.', 1)[0])
            got = [name(k) in M for k in K]; print('moge2 records matched:', sum(got), 'of', len(K))
            if all(got):
                X = np.array([[np.log(M[name(k)]['fov']), M[name(k)]['lpm']] for k in K])
        else:
            R = {(r['family'], r['scene'], i): r for d in lib.VIDEO for (i, g), r in lib.records(d)['moge2'].items() if g == 'U'}; got = [k in R for k in K]; X = np.array([[np.log(R[k]['fov']), R[k]['lpm']] for k in K])
        if all(got):
            X = (X-X.mean(0))/X.std(0); W = np.empty_like(E); G = np.empty_like(E); one = np.ones(200)
            for n in range(len(K)):
                d = ((X-X[n])**2).sum(1); d[sc == sc[n]] = np.inf; q = np.argpartition(d, 200)[:200]; G[n] = private(E[q], one)
            t2 = float(np.median(G)); W = inv(G, t2)
            show('local, 200 nearest in (fov, median depth), other scenes', score(E, W, fam, a))
    # is mean of member e a fair stand-in for the pixel-level ensemble?
    d = []
    for r in lib.pack('eth3d', 'dev'):
        z = r.load(); e = [lib.err(np.log(z[f'{m}_U'].astype(np.float32)), z['truth_uvz']) for m in lib.ENS]; d.append((np.mean(e), lib.err(lib.ensemble(z), z['truth_uvz'])))
    d = np.array(d); print(f'\nETH3D dev pack, {len(d)} images: |mean of member e - pixel ensemble e| median {np.median(abs(d[:, 0]-d[:, 1])):.4f}, mean |e| {abs(d[:, 0]).mean():.4f} vs {abs(d[:, 1]).mean():.4f}')
    if argc > 1 and argv[1] == 'judge':
        _, E, fam, _, a = table('dev'); K, Ej, fj, _, aj = table('judge'); V = {f: private(E[fam == f], a[fam == f]) for f in set(fam)}; t = float(np.median(np.concatenate(list(V.values()))))
        T = {f: fit_truth(E[fam == f], a[fam == f]) for f in set(fam)}; print('\n== published judge, all weights frozen on dev'); base = dict(zip(K, Ej.mean(1).tolist()))
        for name, w in (('check: truth-free set weights, v from dev half, as the idea asks', {f: inv(V[f], t) for f in V}), ('check: control, convex weights fitted WITH truth on dev half of the same set', T)):
            W = np.array([w[f] for f in fj]); show(name[7:55], score(Ej, W, fj, aj)); r = lib.judge('error-model-4', base, dict(zip(K, (Ej*W).sum(1).tolist())), name); print('   lib:', {k: r['macro'][k] for k in ('base', 'new', 'gain_pct', 'ci')}, {f: [round(x, 1) for x in (q['gain_pct'], *q['ci'])] for f, q in r['families'].items()})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
