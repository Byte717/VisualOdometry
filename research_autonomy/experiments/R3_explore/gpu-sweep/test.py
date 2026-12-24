"""Six GPU-sweep ideas. usage: python test.py <dir with <model>.jsonl> dev|judge   (judge writes result.json and logs each look)"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); import lib

PIPE = ['jpeg30', 'jpeg60', 'half_area', 'half_lanczos', 'sharpen', 'blur', 'gamma', 'noise']
ZOOM, CUT, TOK = ['base', 'zoom1.25', 'zoom1.5', 'zoom2'], ['base', 'cut_top', 'cut_bottom', 'cut_left', 'cut_right', 'hflip'], ['tok600', 'tok1200', 'tok2400']
ALL = ['base']+PIPE+ZOOM[1:]+CUT[1:]
F3 = lambda f: 'ETH3D' if f.startswith('ETH3D') else f


def load(d):
    T = {}
    for m in lib.ENS+['moge2']:
        p = Path(d)/f'{m}.jsonl'
        if p.exists():
            T[m] = t = {}
            for r in map(json.loads, open(p)):
                if r['var'] != 'END':
                    t.setdefault((r['family'], r['scene'], r['id']), {})[r['var'], r['reg']] = r
    return T


def by_scene(keys, *cols):
    g = collections.defaultdict(list)
    for i, k in enumerate(keys):
        g[k[1]].append([c[i] for c in cols])
    return np.array([np.mean(v, 0) for v in g.values()])


def corr_ci(a, n=2000):
    r = lambda x: np.corrcoef(x[:, 0], x[:, 1])[0, 1]; g = np.random.default_rng(0); b = [r(a[g.integers(0, len(a), len(a))]) for _ in range(n)]; return [float(r(a)), *map(float, np.nanpercentile(b, [2.5, 97.5]))]


def main(argc, *argv):
    T, half = load(argv[1]), argv[2]; H = lib.half_map(); ks = sorted(set.intersection(*[set(t) for t in T.values()])); ens = [m for m in lib.ENS if m in T]; full = len(ens) == 4; out = dict(half=half, members=ens, images={})
    S = {h: [k for k in ks if H[k[:2]] == h] for h in ('dev', 'judge')}; K = S[half]; out['images'] = {f: [sum(k[0] == f for k in K), len({k[1] for k in K if k[0] == f})] for f in sorted({k[0] for k in K})}; print(out['images'], 'members', ens)
    dl = lambda m, k, v: 0. if v == 'base' else T[m][k][v, 'U']['dl']; e0 = lambda m, k: T[m][k]['base', 'U']['e']
    miss = [(m, k, v) for m in T for k in ks for v in ALL if (v, 'U') not in T[m][k] or T[m][k][v, 'U']['dl'] is None or e0(m, k) is None]; assert not miss, miss[:5]
    D = {m: {k: np.array([dl(m, k, v) for v in ALL]) for k in ks} for m in T}; ix = lambda vs: [ALL.index(v) for v in vs]; D['ENSEMBLE'] = {k: np.mean([D[m][k] for m in ens], 0) for k in ks}; E = {m: {k: e0(m, k) for k in ks} for m in T}; E['ENSEMBLE'] = {k: float(np.mean([E[m][k] for m in ens])) for k in ks}

    def score(idea, m, f, note=''):
        b, n = {k: E[m][k] for k in K}, {k: float(f(k)) for k in K}; r = lib.judge(idea, b, n, f'{m} {note}') if half == 'judge' else lib.compare(b, n); q = r['macro']; o = dict(base=q['base'], new=q['new'], gain=[q['gain_pct'], *q['ci']], fam={a: round(v['gain_pct'], 1) for a, v in r['families'].items()}, failures=r['failures']); print(f"  {idea:15s}{m:26s}{note:14s} {o['base']:.4f} -> {o['new']:.4f}  {o['gain'][0]:+.1f} [{o['gain'][1]:.1f}, {o['gain'][2]:.1f}]  {o['fam']}"); return o

    A = ['ENSEMBLE']+list(T); fams = sorted({k[0] for k in K}); mean = lambda m, k, v: E[m][k]+D[m][k][ix(v)].mean()
    # shared-bias-3
    o = out['shared-bias-3'] = {}
    for m in A:
        sd = float(np.median([D[m][k][ix(PIPE)].std() for k in K])); mv = {}
        for f in fams:
            q = [k for k in K if k[0] == f]; b = np.mean([E[m][k] for k in q])
            for v in PIPE:
                n = b+np.mean([D[m][k][ix([v])[0]] for k in q]); mv[f'{f}/{v}'] = float(abs(b)-abs(n))
        t = max(mv, key=mv.get); o[m] = dict(median_sd=sd, best_move=[t, mv[t]], average=score('shared-bias-3', m, lambda k: mean(m, k, PIPE))); print('      median sd %.3f, largest move toward zero %s %.3f' % (sd, t, mv[t]))
    q = o['ENSEMBLE']; o['killed'] = bool(q['median_sd'] < .03 or (q['average']['gain'][0] < 3 and q['best_move'][1] < .03))
    # driver-9, driver-10
    def pick(m, k):
        z = D[m][k][ix(ZOOM)]; j = int(np.argmin(abs(np.diff(z)))); return E[m][k]+(z[j]+z[j+1])/2
    o = out['driver-9'] = {m: dict(chosen=score('driver-9', m, lambda k: pick(m, k), 'chosen'), average=score('driver-9', m, lambda k: mean(m, k, ZOOM), 'control: mean')) for m in A}; q = o['ENSEMBLE']; o['killed'] = bool(q['chosen']['gain'][0] < 5 or 100*(1-q['chosen']['new']/q['average']['new']) < 3)
    o = out['driver-10'] = {m: score('driver-10', m, lambda k: mean(m, k, CUT)) for m in A}; o['killed'] = bool(o['ENSEMBLE']['gain'][0] < 3)
    # driver-12
    u = {m: {k: D[m][k].std() for k in ks} for m in ens}
    def wt(t, k):
        w = np.array([1/(u[m][k]**2+t**2) for m in ens]); return float(np.dot(w/w.sum(), [E[m][k] for m in ens]))
    dv = S['dev']; tb = {t: lib.compare({k: E['ENSEMBLE'][k] for k in dv}, {k: wt(t, k) for k in dv})['macro']['new'] for t in (.003, .01, .02, .03, .05, .1, .2, .5)}; t = min(tb, key=tb.get)
    rho = {f'{m}/{f}': float(spearmanr([u[m][k] for k in K if F3(k[0]) == f], [abs(E[m][k]) for k in K if F3(k[0]) == f])[0]) for m in ens for f in sorted({F3(x) for x in fams})}; r = float(np.mean(list(rho.values()))); q = score('driver-12', 'ENSEMBLE', lambda k: wt(t, k), f't={t}'); out['driver-12'] = dict(t=t, rank_corr=r, each=rho, result=q, killed=bool(r < .2 or q['gain'][0] < 4)); print('      mean rank correlation %.2f' % r)
    # error-model-5
    o = out['error-model-5'] = {}; ok = []
    for m in [x for x in ('moge2', 'metricanything_pointmap', 'foundationgeo') if x in T]:
        d = {k: T[m][k]['tok2400', 'U']['dl']-T[m][k]['tok600', 'U']['dl'] for k in ks}; e = {k: T[m][k]['tok2400', 'U']['e'] for k in ks}; c = {}; kk = {}
        for f in sorted({F3(x) for x in fams}):
            q = [k for k in K if F3(k[0]) == f]; c[f] = corr_ci(by_scene(q, [d[k] for k in q], [e[k] for k in q])); tr = [k for k in dv if F3(k[0]) != f]; g = np.linspace(-3, 3, 121); kk[f] = float(g[np.argmin([lib.compare({k: e[k] for k in tr}, {k: e[k]+x*d[k] for k in tr})['macro']['new'] for x in g])])
        E['tok'] = e; s = score('error-model-5', 'tok', lambda k: e[k]+kk[F3(k[0])]*d[k], m); n = sum(v[0] <= -.2 and v[2] < 0 for v in c.values()); o[m] = dict(corr=c, k=kk, result=s, families_passing=n); print('      corr', {a: [round(x, 2) for x in v] for a, v in c.items()}, 'k', kk); ok.append(n >= 2 and s['gain'][0] >= 5) if m != 'foundationgeo' else 0
    o['killed'] = not (len(ok) == 2 and all(ok))
    # test-time-3
    o = out['test-time-3'] = {}; ok = []
    for m in T:
        ls = lambda k, v: np.log(max(T[m][k]['keep_'+v, 'K']['slope'] or np.nan, 1e-3)); V = {k: ls(k, 'top')-ls(k, 'bottom') for k in ks}; Hh = {k: ls(k, 'left')-ls(k, 'right') for k in ks}; e = {k: T[m][k]['base', 'K']['e'] for k in ks}; two = [f for f in sorted({F3(x) for x in fams}) if 'Argo' not in f]; G = lambda half_, f: [k for k in S[half_] if F3(k[0]) == f]; res = {}
        for nm, X in (('V', V), ('H', Hh)):
            c = {}; new = {}; con = {}
            for f in two:
                q, tr = G(half, f), G('dev', [x for x in two if x != f][0]); fin = [k for k in tr if np.isfinite(X[k])]; x = np.array([X[k] for k in fin]); y = np.array([e[k] for k in fin]); xm, off = x.mean(), float(np.median(y)); bs = np.linspace(-2, 2, 161); b = float(bs[np.argmin([np.mean(abs(y-off-v*(x-xm))) for v in bs])])
                qq = [k for k in q if np.isfinite(X[k])]; c[f] = float(np.corrcoef([X[k] for k in qq], [e[k] for k in qq])[0, 1]); con.update({k: e[k]-off for k in q}); new.update({k: e[k]-off-b*((X[k] if np.isfinite(X[k]) else xm)-xm) for k in q})
            r = lib.judge('test-time-3', con, new, f'{m} {nm} against constant offset') if half == 'judge' else lib.compare(con, new); res[nm] = dict(corr=c, gain=[r['macro']['gain_pct'], *r['macro']['ci']])
        o[m] = res; v = list(res['V']['corr'].values()); good = min(map(abs, v)) >= .32 and v[0]*v[1] > 0 and res['V']['gain'][0] >= 5 and res['V']['gain'][0] > res['H']['gain'][0]; ok.append(good) if m in ('moge2', 'unidepth_v2') else 0; print(f"  test-time-3    {m:26s} V corr { {a: round(x, 2) for a, x in res['V']['corr'].items()} } gain {res['V']['gain'][0]:+.1f}   H corr { {a: round(x, 2) for a, x in res['H']['corr'].items()} } gain {res['H']['gain'][0]:+.1f}")
    o['killed'] = not (len(ok) == 2 and all(ok))
    print({k: v['killed'] for k, v in out.items() if isinstance(v, dict) and 'killed' in v}, '' if full else 'INCOMPLETE ENSEMBLE')
    if half == 'judge':
        json.dump(out, open(Path(__file__).parent/'result.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
