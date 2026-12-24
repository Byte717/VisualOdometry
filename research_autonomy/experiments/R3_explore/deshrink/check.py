"""Second-agent check of the deshrink test. Own table, own fits; imports nothing from test.py or table.py.
usage: python check.py          the check (dev and judge; judge scores are logged with "check" in the note)
       python check.py build    the tester's original check.py, kept verbatim in build_tester() below: rebuilds table.pkl
Error e = ln(pred/truth), corrections d add to it. Fits use the dev half of the other families only, unless a line says "ceiling".
"""
import collections, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.dont_write_bytecode = True
import lib

PUB = ['NYUv2', 'KITTI', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']; IN = {'ETH3D-indoor', 'ARKitScenes-video', 'NYUv2', 'iBims-1', 'HAMMER'}
MUS = np.log(np.geomspace(.3, 600, 90)); KS = np.r_[-np.geomspace(.03, 300, 60)[::-1], 0, np.geomspace(.03, 300, 60)]


def table():
    """fam (lib name), sub, scene, id, half, e; per member: error em; p, v at truth pixels; pw = whole-map p; u = whole-map ensemble median; lt = truth median (slopes only)."""
    T = []
    for d in lib.VIDEO:
        for r in lib.pack(d, 'all'):
            z = r.load(); q = z['truth_uvz']; L = np.log(q[:, 2])
            with np.errstate(all='ignore'):
                m = [np.log(z[f'{k}_U'].astype(np.float64)) for k in lib.ENS]; E = np.mean(m, 0); s = [np.median(lib.sample(x, q)) for x in m]
            T.append(dict(fam='ETH3D' if d == 'eth3d' else r['family'], sub=r['family'], scene=r['scene'], id=r['id'], half=r['half'], e=float(np.nanmedian(lib.sample(E, q)-L)),
                          p=np.mean(s), v=np.var(s, ddof=1), u=np.median(E[np.isfinite(E)]), ut=np.median(lib.sample(E, q)), lt=np.median(L)))
    P = {m: lib.published(m) for m in lib.ENS+['moge2']}; H = lib.half_map()
    for ds in PUB:
        rec = lib.records('bench/'+ds)['moge2']
        for k in P['moge2']:
            if k[0] == ds:
                em = np.array([P[m][k] for m in lib.ENS]); r = rec[k[2], 'U']; g = P['moge2'][k]
                # lp is over truth pixels, lpm over the whole map: the tester used lpm for p although the pack rows use truth pixels
                T.append(dict(fam=ds, sub=ds, scene=k[1], id=k[2], half=H[k[:2]], e=em.mean(), p=r['lp']+em.mean()-g, p_lpm=r['lpm']+em.mean()-g, v=np.var(em, ddof=1), u=r['lpm']+em.mean()-g, ut=r['lp']+em.mean()-g))
    for t in T:
        t.setdefault('p_lpm', t['p'])
    return T


c = lambda R, k: np.array([r[k] for r in R], float)


def wt(R, key='fam', fam_equal=True):
    n = collections.Counter((r[key], r['scene']) for r in R); s = collections.Counter(f for f, _ in n)
    w = np.array([1/n[r[key], r['scene']]/(s[r[key]] if fam_equal else 1) for r in R]); return w/w.sum()


def wmed(x, w):
    i = np.argsort(x); return x[i][np.searchsorted(np.cumsum(w[i]), .5*w.sum())]


def fit_dis(R, clip, p='p'):
    """Plain two-stage grid over (k, mu0); no local optimiser."""
    P, v, e, w = c(R, p), c(R, 'v'), c(R, 'e'), wt(R); best = (9, 0, 0); ks, mus = KS, MUS
    for _ in range(3):
        for mu in mus:
            q = np.abs(e+np.clip(ks[:, None]*(v*(P-mu)), -clip, clip))@w; j = int(np.argmin(q)); best = min(best, (q[j], ks[j], mu))
        k, mu = best[1:]; dk, dm = abs(k)*.25+1e-3, .3 if _ == 0 else .05; ks, mus = np.linspace(k-dk, k+dk, 41), np.linspace(mu-dm, mu+dm, 31)
    k, mu = best[1:]; return (lambda T: np.clip(k*c(T, 'v')*(c(T, p)-mu), -clip, clip)), (round(k, 3), round(float(np.exp(mu)), 1))


def fit_line(R, x='ut', w=None):
    """LAD line by slope grid and weighted-median intercept."""
    X, e, w = c(R, x), c(R, 'e'), wt(R) if w is None else w; S = np.linspace(-.3, .3, 601)
    I = [wmed(-e-s*X, w) for s in S]; j = int(np.argmin([w@np.abs(e+s*X+i) for s, i in zip(S, I)])); return (lambda T: I[j]+S[j]*c(T, x)), (round(S[j], 3), round(I[j], 3))


def g(u, u0, w):
    return w*np.logaddexp(0, (u0-u)/w)


def prof(R, w, onsets, widths=np.geomspace(.05, 2, 25)):
    """ws3 curve: for each onset the best (loss, a, width). For fixed onset and width the strength a is an exact weighted median."""
    u, e = c(R, 'u'), c(R, 'e'); out = []
    for u0 in np.log(onsets):
        b = (9,)
        for s in widths:
            h = np.maximum(g(u, u0, s), 1e-12); a = float(np.clip(wmed(e/h, w*h), -1, 1)); b = min(b, (float(w@np.abs(e-a*h)), a, u0, s))
        out.append(b)
    return out


ON = np.geomspace(.2, 50, 45)
key = lambda r, f='fam': (r[f], r['scene'], r['id'])


def lofo(T, fit, half, by=lambda r: 0, fams=None):
    b, n, par = {}, {}, {}
    for f in fams or sorted({r['fam'] for r in T}):
        for t in sorted({by(r) for r in T}):
            te = [r for r in T if r['fam'] == f and r['half'] == half and by(r) == t]
            if te:
                h, par[f, t] = fit([r for r in T if r['fam'] != f and r['half'] == 'dev' and by(r) == t])
                for r, d in zip(te, h(te)):
                    b[key(r)] = r['e']; n[key(r)] = r['e']+d
    return b, n, par


def show(tag, half, idea, b, n, par=None):
    r = lib.judge(idea, b, n, 'check: '+tag) if half == 'judge' else lib.compare(b, n); m = r['macro']
    print(f"{half:5s} {tag:52s} {m['base']:.4f}>{m['new']:.4f} {m['gain_pct']:+.1f} [{m['ci'][0]:+.1f}, {m['ci'][1]:+.1f}] | "+' '.join(f"{f[:6]} {v['gain_pct']:+.0f}" for f, v in r['families'].items()), flush=True)
    if par:
        print('      ', par)
    return r


def slope(R, x, y, fe, draws=1000):
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in R:
        by[r['fam']][r['scene']].append((r[x], y(r)))
    rng = np.random.default_rng(1)

    def one(pick):
        X, Y, W = [], [], []
        for f, S in by.items():
            v = list(S.values()); ii = rng.integers(0, len(v), len(v)) if pick else range(len(v)); a = np.concatenate([np.array(v[i]) for i in ii]); w = np.concatenate([np.full(len(v[i]), 1/len(v[i])/len(v)) for i in ii])
            X.append(a[:, 0]-(w@a[:, 0] if fe else 0)); Y.append(a[:, 1]-(w@a[:, 1] if fe else 0)); W.append(w)
        X, Y, W = map(np.concatenate, (X, Y, W)); W = W/W.sum(); X = X-W@X; Y = Y-W@Y; return (W*X)@Y/((W*X)@X)
    b = [one(True) for _ in range(draws)]; return '%.3f [%.3f, %.3f]' % (one(False), *np.percentile(b, [2.5, 97.5]))


def main():
    T = table()
    import pickle
    old = {(r['sub'], r['scene'], r['image']): r for r in pickle.load(open(HERE/'table.pkl', 'rb'))}; nm = {'ARKit': 'ARKitScenes-video', 'AV2': 'Argoverse2'}
    assert len(old) == len(T); D = {k: max(abs(r[k]-old[key(r, 'sub')][q]) for r in T if r['fam'] not in PUB) for k, q in (('e', 'e'), ('p', 'p_t'), ('v', 'v_t'), ('u', 'u'), ('ut', 'u_t'))}
    print('rows', len(T), 'max |mine - tester| pack', D, 'public', {k: max(abs(r[k]-old[key(r, 'sub')][q]) for r in T if r['fam'] in PUB) for k, q in (('e', 'e'), ('p_lpm', 'p'), ('v', 'v'))}, 'halves equal', all(r['half'] == old[key(r, 'sub')]['half'] for r in T))
    print('== slopes'); ty = lambda r: 'in' if r['sub'] in IN or (r['fam'] == 'DIODE' and 'indoor' in r['scene']) else 'out'
    for h in ('dev', 'judge'):
        P = [r for r in T if r['half'] == h and r['fam'] not in PUB]
        print(h, 'em2 step 1', {f[:5]: slope([r for r in P if r['fam'] == f], 'p', lambda r: r['lt'], True) for f in ('ETH3D', 'ARKitScenes-video', 'Argoverse2')}, 'pooled', slope(P, 'p', lambda r: r['lt'], True))
        print(h, 'driver-16', {t: slope([r for r in T if r['half'] == h and ty(r) == t], 'ut', lambda r: r['ut']-r['e'], False) for t in ('in', 'out')})
    print('== em2, contrarian-1, driver-16: reproduction, p at truth pixels everywhere, and ceilings (fitted on the scored half itself, all families)')
    noH = [r for r in T if r['fam'] != 'HAMMER']
    for h in ('dev', 'judge'):
        for idea, cl in (('error-model-2', .15), ('contrarian-1', .4)):
            show(f'{idea} as tested', h, idea, *lofo(T, lambda R: fit_dis(R, cl, 'p_lpm'), h)); show(f'{idea} p at truth pixels', h, idea, *lofo(T, lambda R: fit_dis(R, cl), h))
            for tag, Q in (('ceiling', T), ('ceiling without HAMMER', noH)):
                R = [r for r in Q if r['half'] == h]; f, par = fit_dis(R, cl); d = f(R); show(f'{idea} {tag}', h, idea, {key(r): r['e'] for r in R}, {key(r): r['e']+x for r, x in zip(R, d)}, par)
        show('driver-16 stretch per type', h, 'driver-16', *lofo(T, fit_line, h, by=ty))
        R = [r for r in T if r['half'] == h]; b, n = {}, {}
        for t in ('in', 'out'):
            Q = [r for r in R if ty(r) == t]; w = wt(R)[[ty(r) == t for r in R]]; f, par = fit_line(Q, w=w); print('       ', t, par); b.update({key(r): r['e'] for r in Q}); n.update({key(r): r['e']+x for r, x in zip(Q, f(Q))})
        show('driver-16 ceiling', h, 'driver-16', b, n)
    ws3(T)


def ws3(T):
    print('== weak-supervision-3'); P = [r for r in T if r['fam'] not in PUB]; dev = lambda *S: [r for r in P if r['half'] == 'dev' and r['sub'] in S]
    A, E, O, V = 'ARKitScenes-video', 'ETH3D-indoor', 'ETH3D-outdoor', 'Argoverse2'
    tr = {'ETH3D+AV2': dev(E, O, V), 'ARKit+AV2': dev(A, V), 'ETH3D+ARKit': dev(E, O, A), 'all pack': dev(A, E, O, V)}; B = {}
    for n, R in tr.items():
        pr = prof(R, wt(R, 'sub', False), ON); L = np.array([x[0] for x in pr]); B[n] = pr[int(L.argmin())]; ok = ON[L <= L.min()*1.01]; ok5 = ON[L <= L.min()*1.05]
        print(f'fit {n:12s} loss {L.min():.4f} (no correction {float(wt(R, "sub", False)@np.abs(c(R, "e"))):.4f}) a {B[n][1]:.3f} onset {np.exp(B[n][2]):.2f} m width {B[n][3]:.2f} | onsets within 1% of best loss {ok.min():.2f}-{ok.max():.2f} m, within 5% {ok5.min():.2f}-{ok5.max():.2f} m')
        print('       correction g at 0.7, 1, 1.5, 2, 3, 5, 10, 20 m:', np.round([B[n][1]*g(np.log(z), *B[n][2:]) for z in (.7, 1, 1.5, 2, 3, 5, 10, 20)], 3))
    # one onset shared by both fits, chosen on dev as the smallest summed relative loss
    pa, pb = (prof(tr[n], wt(tr[n], 'sub', False), ON) for n in ('ETH3D+AV2', 'ARKit+AV2')); la, lb = (np.array([x[0] for x in q]) for q in (pa, pb)); j = int(np.argmin(la/la.min()+lb/lb.min()))
    print(f'one shared onset {ON[j]:.2f} m costs {100*(la[j]/la.min()-1):.2f}% and {100*(lb[j]/lb.min()-1):.2f}% of dev loss')

    def score(tag, half, rows, par, k='sub'):
        show(tag, half, 'weak-supervision-3', {key(r, k): r['e'] for r in rows}, {key(r, k): r['e']-par[r['sub']][1]*g(r['u'], *par[r['sub']][2:]) for r in rows})
    sh = {A: pa[j], E: pb[j], O: pb[j], V: B['ETH3D+ARKit']}; own = dict(sh); own.update({A: B['ETH3D+AV2'], E: B['ARKit+AV2'], O: B['ARKit+AV2']})
    cst = lambda R: wmed(c(R, 'e'), wt(R, 'sub', False)); near = lambda R: [r for r in R if r['u'] < np.log(5)]
    for h in ('dev', 'judge'):
        R = [r for r in P if r['half'] == h]; score('curve, pack leave one family out', h, R, own); score('curve, one shared onset for both fits', h, R, sh)
        K = {A: cst(near(tr['ETH3D+AV2'])), E: cst(near(tr['ARKit+AV2'])), O: cst(near(tr['ARKit+AV2'])), V: cst(near(tr['ETH3D+ARKit']))}
        show('control: constant, only where predicted median < 5 m', h, 'weak-supervision-3', {key(r, 'sub'): r['e'] for r in R}, {key(r, 'sub'): r['e']-(K[r['sub']] if r['u'] < np.log(5) else 0) for r in R}, {k[:8]: round(float(x), 3) for k, x in K.items()})
    # transfer: parameters from the pack dev half, scored on six families the fit never saw
    for h in ('dev', 'judge'):
        R = [r for r in T if r['half'] == h and r['fam'] in PUB]; score('curve fitted on all pack families, public sets', h, R, {f: B['all pack'] for f in PUB})
        Q = [r for r in R if r['fam'] in ('NYUv2', 'iBims-1', 'HAMMER') or 'indoor' in r['scene']]; score('  the same, indoor images only', h, Q, {f: B['all pack'] for f in PUB})
        if h == 'dev':
            for n in ('ETH3D+AV2', 'ARKit+AV2'):
                score(f'curve fitted on {n}, public sets', h, R, {f: B[n] for f in PUB})
    # nine families, leave one out, equal family weight
    def f9(R):
        b = min(prof(R, wt(R), ON)); return (lambda X: -b[1]*g(c(X, 'u'), *b[2:])), (round(b[1], 3), round(float(np.exp(b[2])), 2), round(b[3], 2))
    for h in ('dev', 'judge'):
        show('curve, nine families, leave one out', h, 'weak-supervision-3', *lofo(T, f9, h))
        near9 = [r for r in T if r['half'] == h and r['u'] < np.log(5)]; print('       mean signed e where predicted median < 5 m:', {f[:6]: (round(float(np.mean([r['e'] for r in near9 if r['fam'] == f])), 3), sum(r['fam'] == f for r in near9)) for f in sorted({r['fam'] for r in near9})}) if h == 'dev' else None


def build_tester():
    src = Path(__file__).read_text().split('# ---- TESTER ORIGINAL (verbatim) ----\n', 1)[1]
    exec(compile('\n'.join(x[2:] for x in src.splitlines()), 'tester_check', 'exec'), {'__name__': 'tester_check'})


if __name__ == '__main__':
    build_tester() if sys.argv[1:] == ['build'] else main()

# ---- TESTER ORIGINAL (verbatim) ----
# """Build the table and check the reconstruction of member median depths for the public sets."""
# import pickle, collections
# import numpy as np
# from table import *
# A = pack_rows(); B, missing = pub_rows()
# pickle.dump(A+B, open('table.pkl', 'wb'))
# print('missing', missing)
# for ds in PUB:
#     R = [r for r in B if r['fam'] == ds]
#     d = np.array([r['em2']-r['em2_rec'] for r in R])
#     print(ds, len(R), 'published vs record e (moge2): median abs %.4f p99 %.4f' % (np.median(np.abs(d)), np.nanpercentile(np.abs(d), 99)))
# # Same identity on pack ETH3D (both sources exist): full-map member medians vs lpm-free reconstruction
# P = {m: lib.published(m) for m in lib.ENS+['moge2']}
# M2 = {}
# for r in lib.pack('eth3d', 'all'):
#     z = r.load(); x = np.log(z['moge2_U'].astype(float)); M2[r['id']] = float(np.median(x[np.isfinite(x)]))
# rec = lib.records('bench/ETH3D')['moge2']
# dp, dv, de = [], [], []
# for a in A:
#     if a['fam'] != 'ETH3D' or a['half'] != 'dev': continue
#     k = ('ETH3D', a['scene'], a['image'])
#     if k not in P['moge2']: continue
#     es = [P[m][k] for m in lib.ENS]; pm = [rec[a['image'], 'U']['lpm']+x-P['moge2'][k] for x in es]
#     dp.append(np.mean(pm)-a['p']); dv.append((np.var(pm, ddof=1), a['v'])); de.append(np.mean(es)-a['e'])
# dv = np.array(dv)
# print('ETH3D dev n', len(dp), 'p diff median %.4f median abs %.4f' % (np.median(dp), np.median(np.abs(dp))), 'v corr %.3f' % np.corrcoef(dv.T)[0, 1], 'e diff median abs %.4f' % np.median(np.abs(de)))
# for f in sorted({r['sub'] for r in A+B}):
#     for h in ('dev', 'judge'):
#         R = [r for r in A+B if r['sub'] == f and r['half'] == h]
#         print(f, h, 'scenes', len({r['scene'] for r in R}), 'images', len(R), 'mean e %+.3f' % np.mean([r['e'] for r in R]) if h == 'dev' else '')
# c = collections.Counter(r['image'].split('/')[0].split('_', 1)[1] for r in B if r['fam'] == 'HAMMER'); print(c)
