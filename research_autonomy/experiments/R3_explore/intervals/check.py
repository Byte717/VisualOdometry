"""Independent check of error-model-3. Own loading, fit, quantile and scoring; test.py is only imported for a side-by-side rerun. Writes no files (one 'check' line goes to judge_log.jsonl with --log).
usage: check.py [--log]"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import lib


def table(half):
    """Columns: fam, scene, id, e, vd (var of member e), vt (truth-free var of member scale, pack only), vf (var of member ln focal)."""
    fam, scn, ids, X = [], [], [], []
    for d in lib.VIDEO:
        R = lib.records(d)
        for r in lib.pack(d, half):
            z = r.load(); m = [R[k][r['id'], 'U'] for k in lib.ENS]; uv = z['truth_uvz']
            with np.errstate(all='ignore'):
                L = np.stack([np.log(z[f'{k}_U'].astype(np.float32)) for k in lib.ENS])
            E = np.median(np.stack([lib.sample(l, uv) for l in L]).mean(0)-np.log(uv[:, 2])) if np.isfinite(L).all() else lib.err(L.mean(0), uv)
            ok = np.isfinite(L).all(0); D = L[:, ok]; vt = np.median(D-D.mean(0), 1).var()
            em = [x['e_med'] for x in m]; f = [np.log(2*np.tan(np.radians(x['fov'])/2)) for x in m]
            fam.append('ETH3D' if d == 'eth3d' else r['family']); scn.append(r['scene']); ids.append(r['id']); X.append((E, np.var(em), vt, np.var(f), np.mean(em)))
    P = [lib.published(k) for k in lib.ENS]; H = lib.half_map(); assert all(set(p) == set(P[0]) for p in P)
    for k in P[0]:
        if k[0] != 'ETH3D' and H[k[:2]] == half:
            em = [p[k] for p in P]; fam.append(k[0]); scn.append(k[1]); ids.append(k[2]); X.append((np.mean(em), np.var(em), np.var(em), 0, np.mean(em)))
    X = np.array(X); assert np.isfinite(X).all()
    assert len(set(zip(fam, scn, ids))) == len(ids)
    fam, scn = np.array(fam), np.array([f'{a}|{b}' for a, b in zip(fam, scn)])
    n = {s: c for s, c in zip(*np.unique(scn, return_counts=True))}
    return dict(fam=fam, scn=scn, ids=ids, e=X[:, 0], ae=abs(X[:, 0]), vd=X[:, 1], vt=X[:, 2], vf=X[:, 3], w=np.array([1/n[s] for s in scn]))


def sig(p, F):
    return np.sqrt(np.exp(2*p[0])+(F*np.exp(2*np.array(p[1:]))).sum(1))


def fit(F, ae, w, loss):
    """gauss: likelihood as in the idea. pinball: width-optimal, minimise mean width + 80% exceedance cost (gives sigma its best chance at rule 2)."""
    def g(p):
        s = sig(p, F); return w@(np.log(s)+ae**2/(2*s*s)) if loss == 'gauss' else w@(s+np.maximum(ae-s, 0)/.2)
    S = [minimize(g, [np.log(a)]+[np.log(b)]*F.shape[1], method='Nelder-Mead', options=dict(maxiter=3000, xatol=1e-5, fatol=1e-9)) for a in (.05, .1) for b in (.05, 1.5)]
    return min(S, key=lambda r: r.fun).x


def famw(T, m):
    w = np.zeros(m.sum()); g = T['fam'][m]
    for f in set(g):
        w[g == f] = 1/(g == f).sum()
    return w/w.sum()


def wq(r, w, level):
    """Smallest r whose cumulative weight reaches level (w may sum to < 1: the rest is at infinity)."""
    o = np.argsort(r); c = np.cumsum(w[o]); return r[o][np.argmax(c >= level-1e-12)] if c[-1] >= level-1e-12 else np.inf


def mean(T, x, i):
    return np.average(x[i], weights=T['w'][i])


def run(C, T, cols, loss='gauss', only=None):
    fams = [f for f in sorted(set(T['fam'])) if only is None or f in only]; F = lambda D: np.stack([D[c] for c in cols], 1)
    s, qh, qi = np.zeros(len(T['e'])), {}, {}
    for f in fams:
        m = (C['fam'] != f) & np.isin(C['fam'], fams); t = T['fam'] == f; w = famw(C, m)
        if cols:
            p = fit(F(C)[m], C['ae'][m], w, loss); sc = sig(p, F(C)[m]); s[t] = sig(p, F(T)[t])
        else:
            sc = np.ones(m.sum()); s[t] = 1
        G = len(set(C['fam'][m])); r = C['ae'][m]/sc
        qh[f] = wq(r, w*G/(G+1), .8); qi[f] = np.sort(r)[int(np.ceil((len(r)+1)*.8))-1]
    I = {f: np.where(T['fam'] == f)[0] for f in fams}; out = dict(s=s, I=I)
    for n, q in (('hier', qh), ('image', qi)):
        h = np.zeros(len(s))
        for f in fams:
            h[I[f]] = q[f]*s[I[f]]
        cov = np.array([mean(T, 1.*(T['ae'] <= h), I[f]) for f in fams]); wid = np.array([mean(T, 2*h, I[f]) for f in fams])
        idx = np.concatenate(list(I.values())); fw = np.concatenate([T['w'][I[f]]/T['w'][I[f]].sum()/len(fams) for f in fams]); k = wq((T['ae'][idx]/h[idx]), fw, .8)
        own = np.array([wq(T['ae'][I[f]]/s[I[f]], T['w'][I[f]]/T['w'][I[f]].sum(), .8)*2*mean(T, s, I[f]) for f in fams])
        out[n] = dict(cov=100*cov, wid=wid, matched=k*wid, own=own)
    return out


def keep(T, s, I, frac=.7):
    """Gain (%) in |e| from keeping the frac smallest s within each family: ratio of family means, mean of ratios, per family; and image-weighted mean of ratios."""
    a, b, c = [], [], []
    for i in I.values():
        k = i[np.argsort(s[i], kind='stable')[:round(frac*len(i))]]; a.append(mean(T, T['ae'], i)); b.append(mean(T, T['ae'], k)); c.append(1-T['ae'][k].mean()/T['ae'][i].mean())
    a, b = np.array(a), np.array(b); return 100*(1-b.mean()/a.mean()), 100*np.mean(1-b/a), 100*(1-b/a), 100*np.mean(c)


def main(argc, *argv):
    D = {h: table(h) for h in ('dev', 'judge')}; C = D['dev']; print('images', {h: len(t['e']) for h, t in D.items()}, 'max |pack/published e|', C['ae'].max())
    import test as T0
    for h in ('dev', 'judge'):
        T = D[h]; con = run(C, T, []); fams = list(con['I'])
        print(f'\n=== {h} ===')
        R = T0.evaluate(T0.Set(T0.load('dev')[0]), T0.Set(T0.load(h)[0]))['headline']; print('test.py rerun', {k: round(v['value'], 2) for k, v in R.items()})
        print('constant: hier %.1f image %.1f, by family image' % (con['hier']['cov'].mean(), con['image']['cov'].mean()), dict(zip(fams, con['image']['cov'].round())))
        for name, cols, loss in (('as written', ['vd', 'vf'], 'gauss'), ('truth-free disagreement', ['vt', 'vf'], 'gauss'), ('depth term only', ['vd'], 'gauss'), ('as written, pinball fit', ['vd', 'vf'], 'pinball'), ('depth only, pinball fit', ['vd'], 'pinball')):
            r = run(C, T, cols, loss); sv = lambda n, k: 100*(1-r[n][k].mean()/con[n][k].mean()); K = keep(T, r['s'], r['I'])
            print('%-25s cov hier %.1f image %.1f (min %s %.0f) | saving matched hier %.1f image %.1f, matched inside each family %.1f | keep70 %.1f, mean of ratios %.1f, image-weighted %.1f' % (name, r['hier']['cov'].mean(), r['image']['cov'].mean(), fams[r['image']['cov'].argmin()], r['image']['cov'].min(), sv('hier', 'matched'), sv('image', 'matched'), sv('hier', 'own'), K[0], K[1], K[3]))
            if name == 'as written':
                base = r; print('   keep70 by family', dict(zip(fams, K[2].round(1)))); print('   spearman(sigma, |e|)', {f: round(float(spearmanr(r['s'][i], T['ae'][i])[0]), 2) for f, i in r['I'].items()})
                for f in fams:
                    o = [g for g in fams if g != f]; a, b = run(C, T, cols, loss, o), run(C, T, [], loss, o); k = keep(T, a['s'], a['I'])[0]
                    print('   drop %-18s saving %.1f keep70 %.1f' % (f, 100*(1-a['hier']['matched'].mean()/b['hier']['matched'].mean()), k))
        s, I = base['s'], base['I']
        print('focal families only: focal term alone keep70 %.1f, depth alone %.1f' % tuple(keep(T, T[c], {f: I[f] for f in ('ETH3D', 'ARKitScenes-video', 'Argoverse2')})[0] for c in ('vf', 'vd')))
        print('oracle keep70 (rank by true |e|) %.1f' % keep(T, T['ae'], I)[0])
        # abstention across families: one threshold on sigma for everything, each family weighted equally
        fw = np.zeros(len(s))
        for i in I.values():
            fw[i] = T['w'][i]/T['w'][i].sum()/len(I)
        t = wq(s, fw, .7); k = s <= t; print('one threshold over all families, keep 70%%: gain %.1f; share kept by family %s' % (100*(1-(fw[k]@T['ae'][k]/fw[k].sum())/(fw@T['ae'])), {f: round(float(fw[i][k[i]].sum()*len(I)), 2) for f, i in I.items()}))
        share = {f: float(fw[i][k[i]].sum()*len(I)) for f, i in I.items()}; A = np.array([mean(T, T['ae'], i) for i in I.values()]); S = np.array(list(share.values()))
        kept = np.array([np.average(T['ae'][i], weights=T['w'][i]*k[i]) if k[i].any() else 0 for i in I.values()]); g = lambda j: 100*(1-(S[j]*kept[j]).sum()/S[j].sum()/A[j].mean())
        J = np.random.default_rng(2).integers(0, len(A), (4000, len(A))); print('   same shares but random images inside each family: %.1f; family bootstrap of the gain' % (100*(1-(S@A)/S.sum()/A.mean())), np.percentile([g(j) for j in J], [2.5, 97.5]).round(1))
        # kill rules 2 and 3 with whole families resampled as well as scenes held fixed
        fi = list(I.values()); wn = [T['w'][i]/T['w'][i].sum() for i in fi]; hs = base['hier']['wid']; hc = con['hier']['wid']; Q = {}
        ra = [T['ae'][i]/(s[i]*hs[a]/(2*mean(T, s, i))) for a, i in enumerate(fi)]; rb = [T['ae'][i]/(hc[a]/2) for a, i in enumerate(fi)]
        def save(j):
            c = np.bincount(j, minlength=len(fi)); w = np.concatenate([wn[a]*c[a]/len(j) for a in range(len(fi))]); return 100*(1-wq(np.concatenate(ra), w, .8)*hs[j].mean()/(wq(np.concatenate(rb), w, .8)*hc[j].mean()))
        km = np.array([mean(T, T['ae'], i[np.argsort(s[i], kind='stable')[:round(.7*len(i))]]) for i in fi])
        print('   family bootstrap: saving %.1f' % save(np.arange(len(fi))), np.percentile([save(j) for j in J[:1000]], [2.5, 97.5]).round(1), 'keep70', np.percentile([100*(1-km[j].mean()/A[j].mean()) for j in J], [2.5, 97.5]).round(1))
        # trivial control for the hierarchical step: pool the images and simply ask for 90%
        c9 = {}; w9 = []
        for f, i in I.items():
            r = np.sort(C['ae'][C['fam'] != f]); q9 = r[int(np.ceil((len(r)+1)*.9))-1]; c9[f] = 100*mean(T, 1.*(T['ae'] <= q9), i); w9.append(2*q9)
        print('trivial: image-level constant asked for 90%%: coverage %.1f, min family %.0f, width %.3f; hierarchical constant: min family %.0f, width %.3f' % (np.mean(list(c9.values())), min(c9.values()), np.mean(w9), con['hier']['cov'].min(), hc.mean()))
        # ARKit under image-level calibration: is it below 65% beyond scene noise?
        q = run(C, T, ['vd', 'vf']); f = 'ARKitScenes-video'; i = I[f]; hw = None
        m = C['fam'] != f; p = fit(np.stack([C['vd'], C['vf']], 1)[m], C['ae'][m], famw(C, m), 'gauss'); r = np.sort(C['ae'][m]/sig(p, np.stack([C['vd'], C['vf']], 1)[m])); hw = r[int(np.ceil((len(r)+1)*.8))-1]*q['s'][i]
        c = np.array([np.mean(T['ae'][i][T['scn'][i] == x] <= hw[T['scn'][i] == x]) for x in np.unique(T['scn'][i])]); b = np.random.default_rng(1).choice(c, (4000, len(c))).mean(1)
        print('ARKit image-level coverage %.0f, scene bootstrap' % (100*c.mean()), np.percentile(100*b, [2.5, 97.5]).round())
    if '--log' in argv:
        pf = {x['scene']: x['family'] for x in lib.pack('eth3d', 'all')}; T = D['judge']
        E = {(pf[s.split('|', 1)[1]] if f == 'ETH3D' else f, s.split('|', 1)[1], i): float(e) for f, s, i, e in zip(T['fam'], T['scn'], T['ids'], T['e'])}
        print('point score', lib.judge('error-model-3', E, dict(E), 'check: second-agent rerun, point prediction unchanged; coverage, width and risk-coverage recomputed in intervals/check.py')['macro'])
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
