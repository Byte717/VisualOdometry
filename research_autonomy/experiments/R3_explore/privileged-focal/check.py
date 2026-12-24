"""Independent check of distillation-2 (offline part). Own lookup, own averaging, own focal conversion; lib is used for data access and the logged look only.
  python check.py          no judge() call (reads both halves; everything here is exposed)
  python check.py log      also logs the reproduction with lib.judge, note 'check'
"""
import collections, itertools, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); import lib
F3 = ['ETH3D-indoor', 'ETH3D-outdoor', 'ARKitScenes-video']; M = lib.ENS


def load():
    out = []
    for d in lib.VIDEO:
        rec = lib.records(d)
        for row in lib.pack(d, 'all'):
            z = row.load(); t = z['truth_uvz']; h, w = z['hw']; K = z['K']; lt = np.log(t[:, 2]); s = {}
            for m in M:
                for g in 'UKS':
                    if f'{m}_{g}' in z:
                        a = z[f'{m}_{g}'].astype(np.float64); H, W = a.shape
                        s[m, g] = np.log(a[np.minimum((t[:, 1]*H).astype(int), H-1), np.minimum((t[:, 0]*W).astype(int), W-1)]) - lt
            gt = np.log(K[0, 0]/w); f = {}
            for m in M:
                for g in 'UKS':
                    r = rec[m].get((row['id'], g))
                    if r:
                        f[m, g] = -np.log(2*np.tan(np.radians(r['fov'])/2)) - gt if r.get('fov') else np.nan
                        f[m, g, 'e'] = r['e_med']; f['gtdiff'] = abs(-np.log(2*np.tan(np.radians(r['fov_gt'])/2)) - gt)
            out.append(dict(gtlf=float(gt), fam=row['family'], sc=row['scene'], id=row['id'], half=row['half'], s=s, f=f, portrait=bool(h > w), has_s=all((m, 'S') in s for m in M)))
    return out


def ens(r, g):
    return np.mean([r['s'][m, g] for m in M], 0)


def agg(R, val, fams=F3):
    """Mean |val| per scene, then per family; returns {family: {scene: mean}}."""
    A = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in R:
        if r['fam'] in fams: A[r['fam']][r['sc']].append(abs(val(r)))
    return {f: {s: np.mean(v) for s, v in S.items()} for f, S in A.items()}


def gain(R, new, fams=F3, base=lambda r: r['e'][1.0]):
    a, b = agg(R, base, fams), agg(R, new, fams); fa = {f: np.mean(list(a[f].values())) for f in a}; fb = {f: np.mean(list(b[f].values())) for f in a}
    return dict(three=100*(1-sum(fb.values())/sum(fa.values())), **{f: 100*(1-fb[f]/fa[f]) for f in fa})


def show(n, g):
    print(f'{n:58s}', ' '.join(f'{k.replace("ETH3D-", "").replace("Scenes-video", "")} {v:6.1f}' for k, v in g.items()), flush=True)


def boot(R, base, new, fams=F3):
    k = lambda r: (r['fam'], r['sc'], r['id']); Q = [r for r in R if r['fam'] in fams]
    return np.round(lib.compare({k(r): base(r) for r in Q}, {k(r): new(r) for r in Q})['macro']['ci'], 1)


def published():
    """Same question on seven public benchmarks: mean of member e (not the median of the averaged map), U and true-focal runs."""
    U, K = {m: lib.published(m) for m in M}, {m: lib.published(m+'_withK') for m in M}; keys = set.intersection(*map(set, U.values()), *map(set, K.values())); print('images', len(keys), 'of', max(map(len, U.values())))
    Q = []
    for k in sorted(keys):
        u, v = np.mean([U[m][k] for m in M]), np.mean([K[m][k] for m in M]); Q.append(dict(fam=k[0], sc=k[1], id=k[2], half=lib.half_map()[k[:2]], e={1.0: u, .5: (u+v)/2, 0.0: v}))
    fams = sorted({r['fam'] for r in Q}); print('ensemble bias', {f: round(float(np.mean([r['e'][1.0] for r in Q if r['fam'] == f])), 3) for f in fams})
    for lab, S in (('judge', [r for r in Q if r['half'] == 'judge']), ('all', Q)):
        for p in (.5, 0.0): show(f'{lab}: rho={p}', {('mean7' if a == 'three' else a): v for a, v in gain(S, lambda r: r['e'][p], fams).items()}); print('   interval', boot(S, lambda r: r['e'][1.0], lambda r: r['e'][p], fams))
        show(f'{lab}: fixed shift .05', {('mean7' if a == 'three' else a): v for a, v in gain(S, lambda r: r['e'][1.0]-.05, fams).items()})


def main():
    R = load(); med = lambda x: float(np.nanmedian(x))
    for r in R:
        u, k = ens(r, 'U'), ens(r, 'K'); r['e'] = {p: med(k+p*(u-k)) for p in (1.0, .75, .5, .25, 0.0, -.25, -.5)}
        r['mu'] = {m: med(r['s'][m, 'U']) for m in M}; r['mk'] = {m: med(r['s'][m, 'K']) for m in M}
        r['d'] = {m: r['f'][m, 'U'] for m in M}; r['delta'] = np.mean(list(r['d'].values())); r['sd'] = np.std(list(r['d'].values()))
    J, D = [r for r in R if r['half'] == 'judge'], [r for r in R if r['half'] == 'dev']
    print('== data checks'); print('images', len(R), 'max |ln f_gt(record) - ln f(K)|', max(r['f']['gtdiff'] for r in R), 'nonfinite', sum(not np.isfinite(v) for r in R for v in r['e'].values()))
    print('max/median |e_pack - e_record|:', {g: (round(max(abs(r['m'+g.lower()][m]-r['f'][m, g, 'e']) for r in R for m in M), 4), round(float(np.median([abs(r['m'+g.lower()][m]-r['f'][m, g, 'e']) for r in R for m in M])), 5)) for g in 'UK'})
    for f in F3+['Argoverse2']: print('unidepth_v2 K-run |ln focal error| quantiles .5 .9 1', f, np.round(np.quantile([abs(r['f']['unidepth_v2', 'K']) for r in R if r['fam'] == f], [.5, .9, 1]), 3))
    print('K-run focal error, max |ln|:', {m: round(max(abs(r['f'][m, 'K']) for r in R), 4) for m in M}, 'portrait share', {f: round(np.mean([r['portrait'] for r in R if r['fam'] == f]), 2) for f in F3})
    print('== reproduction (gain %, rho=.5)'); show('judge', gain(J, lambda r: r['e'][.5])); show('dev', gain(D, lambda r: r['e'][.5])); show('all scenes', gain(R, lambda r: r['e'][.5])); show('all scenes, rho=0', gain(R, lambda r: r['e'][0.0])); show('rho=.75, judge', gain(J, lambda r: r['e'][.75])); show('rho=.75, all scenes', gain(R, lambda r: r['e'][.75])); print('all scenes, rho=.5, 95% interval', boot(R, lambda r: r['e'][1.0], lambda r: r['e'][.5]))
    a, b, c = (agg(R, lambda r, p=p: r['e'][p]) for p in (1.0, .5, 0.0))
    for f in F3[:2]:
        print(f, {s: (dict((r['sc'], r['half']) for r in R)[s], round(a[f][s], 4), round(b[f][s], 4), round(c[f][s], 4)) for s in a[f]})
    x = [100*(1-b[F3[2]][s]/a[F3[2]][s]) for s in a[F3[2]]]; print('ARKit scenes improved', sum(v > 0 for v in x), 'of', len(x))
    print('== how often would the rule pass with another split of the same scenes')
    rng = np.random.default_rng(0); A = {f: np.array([[a[f][s], b[f][s]] for s in a[f]]) for f in F3}; n = 0; why = collections.Counter(); N = 4000
    for _ in range(N):
        g = [A[f][rng.permutation(len(A[f]))[:(10 if f == F3[2] else 2)]].mean(0) for f in F3]; q = [1-v[1]/v[0] for v in g]; t = np.sum(g, 0); ok3 = 1-t[1]/t[0] >= .08
        n += ok3 and min(q) >= .05; why['mean<8'] += not ok3
        for f, v in zip(F3, q): why[f+'<5'] += v < .05
    print('pass share', n/N, {k: round(v/N, 3) for k, v in why.items()})
    print('== is the blend a focal effect? per member: e_U-e_K = a + s*delta (all three families, scenes pooled)')
    S = {}
    for m in M:
        for f in F3:
            y = np.array([r['mu'][m]-r['mk'][m] for r in R if r['fam'] == f]); d = np.array([r['d'][m] for r in R if r['fam'] == f]); s, i = np.polyfit(d, y, 1); print(f'{m:26s}{f:20s} slope {s:5.2f} intercept {i:+.3f} corr {np.corrcoef(d, y)[0, 1]:.2f} mean delta {d.mean():+.3f} mean|delta| {np.abs(d).mean():.3f} mean y {y.mean():+.3f}')
        y = np.array([r['mu'][m]-r['mk'][m] for r in D if r['fam'] in F3]); d = np.array([r['d'][m] for r in D if r['fam'] in F3]); S[m] = float(d@y/(d@d))
    print('dev slopes through zero', {m: round(v, 2) for m, v in S.items()})
    foc = lambda r, p: med(ens(r, 'U') - (1-p)*np.mean([S[m]*r['d'][m] for m in M]))
    show('focal-only part of the blend, rho=.5, judge', gain(J, lambda r: foc(r, .5))); show('focal-only part of the blend, rho=.5, all', gain(R, lambda r: foc(r, .5)))
    print('== real runs at a wrong focal (S = SfM focal) against the interpolation, images with 2-30% S focal error')
    for m in M:
        for f in F3[2:]+['Argoverse2']:
            Q = [r for r in R if r['fam'] == f and r['has_s'] and np.isfinite(r['f'].get((M[0], 'S'), np.nan)) and .02 < abs(r['f'][M[0], 'S']) < .3]
            if len(Q) > 20:
                ds = np.array([r['f'][M[0], 'S'] for r in Q]); ys = np.array([med(r['s'][m, 'S'])-r['mk'][m] for r in Q]); du = np.array([r['d'][m] for r in Q]); yu = np.array([r['mu'][m]-r['mk'][m] for r in Q])
                print(f'{m:26s}{f:20s} n {len(Q)} slope of e vs ln f: S runs {ds@ys/(ds@ds):.2f}, U runs {du@yu/(du@du):.2f}')
    print('== the sign assumption: same size of focal error, other sign'); show('rho=-.5, judge', gain(J, lambda r: r['e'][-.5])); show('rho=-.5, all', gain(R, lambda r: r['e'][-.5]))
    show('random sign (mean of |e| at +.5 and -.5), judge', gain(J, lambda r: (abs(r['e'][.5])+abs(r['e'][-.5]))/2)); show('random sign, all', gain(R, lambda r: (abs(r['e'][.5])+abs(r['e'][-.5]))/2))
    print('== constant and shuffled controls')
    sh = {f: np.mean([np.mean([r['e'][1.0]-r['e'][.5] for r in R if r['fam'] == f and r['sc'] == s]) for s in {r['sc'] for r in R if r['fam'] == f}]) for f in F3}
    print('mean shift applied by rho=.5 per family (ln)', {f: round(float(v), 4) for f, v in sh.items()}); show('family-mean shift only (oracle per family), judge', gain(J, lambda r: r['e'][1.0]-sh[r['fam']]))
    # RGB-only constant: best shift on the dev half of the two other families
    grid = np.linspace(-.2, .2, 401); cst = {}
    for f in F3:
        T = [r for r in D if r['fam'] in F3 and r['fam'] != f]; o = [x for x in F3 if x != f]
        cst[f] = float(grid[np.argmin([sum(np.mean(list(v.values())) for v in agg(T, lambda r: r['e'][1.0]-c, o).values()) for c in grid])])
    print('constant fitted on dev of the other two families', cst); show('that constant, judge', gain(J, lambda r: r['e'][1.0]-cst[r['fam']]))
    show('that constant, dev (in-sample for the other families)', gain(D, lambda r: r['e'][1.0]-cst[r['fam']]))
    for c in (.03, .05, .07): show(f'fixed shift {c}, all scenes incl. Argoverse2', gain(R, lambda r: r['e'][1.0]-c, F3+['Argoverse2']))
    print('per-image part only: rho=.5 minus its family-mean shift'); show('judge', gain(J, lambda r: r['e'][.5]+sh[r['fam']])); show('all', gain(R, lambda r: r['e'][.5]+sh[r['fam']]))
    print('== focal halving after the shared bias is removed (one constant per arm, fitted on the other two families, same half as noted)')
    def cfit(T, p, held):
        o = [x for x in F3 if x != held]; T = [r for r in T if r['fam'] in o]
        return float(grid[np.argmin([sum(np.mean(list(v.values())) for v in agg(T, lambda r: r['e'][p]-c, o).values()) for c in grid])])
    for lab, fit, te in (('fit dev, score judge', D, J), ('fit judge, score dev', J, D), ('fit all, score all', R, R)):
        cc = {p: {f: cfit(fit, p, f) for f in F3} for p in (1.0, .5, 0.0)}; bs = lambda r: r['e'][1.0]-cc[1.0][r['fam']]
        print(lab, 'constants', {p: {f: round(v, 3) for f, v in q.items()} for p, q in cc.items()}); show('  rho=.5+const vs rho=1+const', gain(te, lambda r: r['e'][.5]-cc[.5][r['fam']], base=bs)); print('   95% three-family scene interval', boot(te, bs, lambda r: r['e'][.5]-cc[.5][r['fam']])); show('  rho=0+const vs rho=1+const', gain(te, lambda r: r['e'][0.0]-cc[0.0][r['fam']], base=bs))
    for lab, te in (('judge', J), ('all', R)):  # oracle: best constant inside the scored family, both arms
        def best(p, f): return float(grid[np.argmin([np.mean(list(agg(te, lambda r: r['e'][p]-c, [f])[f].values())) for c in grid])])
        cc = {p: {f: best(p, f) for f in F3} for p in (1.0, .5, 0.0)}; bs = lambda r: r['e'][1.0]-cc[1.0][r['fam']]
        show(f'oracle constant per family, {lab}: rho=.5 vs 1', gain(te, lambda r: r['e'][.5]-cc[.5][r['fam']], base=bs)); show(f'oracle constant per family, {lab}: rho=0 vs 1', gain(te, lambda r: r['e'][0.0]-cc[0.0][r['fam']], base=bs))
    print('== (b): held-out focal recalibration, all fits by weighted LAD on a grid-free solver from test.py'); import importlib.util
    sp = importlib.util.spec_from_file_location('t', HERE/'test.py'); T_ = importlib.util.module_from_spec(sp); sp.loader.exec_module(T_)
    feats = {'a+b*sd': lambda r: [1, r['sd']], 'a+b*lnf_ens': lambda r: [1, r['lf']], 'a only': lambda r: [1]}
    for r in R: r['lf'] = r['delta'] + r['gtlf']
    for name, X in feats.items():
        for fit, te, lab in ((D, J, 'dev->judge'), (J, D, 'judge->dev'), (R, R, 'all->all')):
            cut, dep = {}, {}
            for f in F3:
                tr = [r for r in fit if r['fam'] in F3 and r['fam'] != f]; q = [r for r in te if r['fam'] == f]
                co = T_.lad(np.array([X(r) for r in tr], float), np.array([r['delta'] for r in tr]), T_.weights([(r['fam'], r['sc']) for r in tr]))
                for r in q: r['cor'] = float(np.dot(co, X(r)))
                cut[f] = gain(q, lambda r: r['delta']-r['cor'], [f], lambda r: r['delta'])[f]; dep[f] = q
            q = sum(dep.values(), []); show(f'{name} {lab}: focal |error| cut', cut); show('   depth |e| gain when the correction is applied', gain(q, lambda r: r['e'][1.0]-np.mean(list(S.values()))*r['cor']))
    print('== mean |ln focal error| without intrinsics: is half of the ensemble value within reach of any model we have? (scene, then family mean)')
    mg = {(d, k[0]): v for d in lib.VIDEO for k, v in lib.records(d)['moge2'].items() if k[1] == 'U'}; dd = {'ETH3D-indoor': 'eth3d', 'ETH3D-outdoor': 'eth3d', 'ARKitScenes-video': 'arkv', 'Argoverse2': 'av2'}
    for r in R: x = mg[dd[r['fam']], r['id']]; r['d']['moge2'] = -np.log(np.tan(np.radians(x['fov'])/2)/np.tan(np.radians(x['fov_gt'])/2))
    for n, v in {'ensemble': lambda r: r['delta'], **{m: (lambda r, m=m: r['d'][m]) for m in M+['moge2']}}.items():
        a = agg(R, v, F3+['Argoverse2']); q = {f: np.mean(list(x.values())) for f, x in a.items()}; print(f'{n:26s}', {f: round(float(x), 3) for f, x in q.items()}, 'three-family', round(float(np.mean([q[f] for f in F3])), 3))
    print('== seven public benchmarks'); published()
    if 'log' in sys.argv:
        k = lambda r: (r['fam'], r['sc'], r['id']); Q = [r for r in J if r['fam'] in F3]
        print(json.dumps(lib.judge('distillation-2', {k(r): r['e'][1.0] for r in Q}, {k(r): r['e'][.5] for r in Q}, 'check: independent reproduction of rho=.5')))


if __name__ == '__main__':
    main()
