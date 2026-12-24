"""Independent check of driver-6 and driver-15. usage: python check.py dev | judge [why]   (`why` = only the follow-up controls for driver-15; prints only; judge looks are logged with "check" in the note)

Fixed after the dev run, before the judge run:
- driver-15 corrected primary = shift by s^2 with nothing fitted. That is the decision-theory answer in the idea (AbsRel optimum of a log-normal is median * exp(-s^2)). The free k in test.py
  also absorbs the mean bias and explodes on images with huge s. Scored on the video packs and on a seven-set proxy; bar 1.5% as written with the idea, plus: must not be matched by the constant control.
- Secondary: s capped at .2, k fitted. The linear form is dev only.
- driver-6 without a measured focal: ensemble Z/f with the best single focal source on dev (metricanything_pointmap, +1.5%, and it already flips sign between families)."""
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lib  # noqa: E402

SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']


def score(half, idea, base, new, note):
    r = lib.judge(idea, base, new, 'check: '+note) if half == 'judge' else lib.compare(base, new)
    m = r['macro']
    print(f"  {note:62s} {m['base']:.4f} > {m['new']:.4f}  {m['gain_pct']:+6.1f} [{m['ci'][0]:.1f}, {m['ci'][1]:.1f}] ", {f: round(v['gain_pct'], 1) for f, v in r['families'].items()}, 'fail', r['failures'])
    return r


def lnf(fov):
    return -np.log(np.tan(np.radians(fov)/2))


def scenes(keys):
    d = collections.defaultdict(list)
    for i, k in enumerate(keys):
        d[k[1]].append(i)
    return [np.array(v) for v in d.values()]


def sds(x, groups):
    w = np.zeros(len(x))
    for g in groups:
        w[g] = 1/len(g)/len(groups)
    m = (w*x).sum()
    iq = np.subtract(*np.percentile(x, [75, 25]))/1.349
    return np.array([np.sqrt((w*(x-m)**2).sum()), x.std(), iq])


def driver6(half):
    pub, pubK = lib.published('moge2'), lib.published('moge2_withK')
    base, comp, rerun = {}, {}, {}
    print('driver-6: spread of e(lnZ), e(lnZ/f), and e(lnZ | true focal given to MoGe-2); reduction % by estimator (scene-weighted sd, image sd, IQR); P(reduction>=10) by scene bootstrap')
    npass = np.zeros(3, int); versusK = 0; boots = []
    for s in SETS:
        R = lib.records('bench/'+s)['moge2']; keys = sorted(lib.split({k: 0 for k in pub if k[0] == s}, half))
        r = [R[k[2], 'U'] for k in keys]; eZ = np.array([x['e_med'] for x in r]); ef = np.array([lnf(x['fov'])-lnf(x['fov_gt']) for x in r])
        assert np.isfinite(eZ).all() and np.isfinite(ef).all() and max(abs(eZ[i]-pub[k]) for i, k in enumerate(keys)) < .11
        eK = np.array([pubK.get(k, np.nan) for k in keys]); G = scenes(keys); sZ, sF, sK = sds(eZ, G), sds(eZ-ef, G), sds(eK, G)
        red = 100*(1-sF/sZ); npass += red >= 10; versusK += sF[0] <= .9*sK[0]
        rng = np.random.default_rng(1); b = []
        for _ in range(400):
            g = [G[j] for j in rng.integers(0, len(G), len(G))]; ii = np.concatenate(g); n = np.cumsum([0]+[len(x) for x in g]); gg = [np.arange(n[t], n[t+1]) for t in range(len(g))]
            b.append(100*(1-sds((eZ-ef)[ii], gg)[0]/sds(eZ[ii], gg)[0]))
        b = np.array(b); boots.append(b >= 10)
        sh = np.mean([100*(1-sds(eZ-rng.permutation(ef), G)[0]/sZ[0]) for _ in range(50)])
        print(f'  {s:8s} n {len(keys):4d}/{len(G):3d}  sd {sZ[0]:.3f} {sF[0]:.3f} {sK[0]:.3f} withK-missing {int(np.isnan(eK).sum())}  red {np.round(red, 1)}  P {np.mean(b >= 10):.2f}  shuffled-focal red {sh:.0f}  corr(eZ,ef) {np.corrcoef(eZ, ef)[0, 1]:.2f} ef mean {ef.mean():+.3f} sd {ef.std():.3f}')
        for i, k in enumerate(keys):
            base[k] = eZ[i]; comp[k] = eZ[i]-ef[i]; rerun[k] = eK[i]
    print('  sets passing 10% (scene sd, image sd, IQR)', npass, ' P(at least 4 sets)', np.mean(np.sum(boots, 0) >= 4), ' sets where lnZ/f spread is 10% below MoGe-2 given true focal:', versusK)
    score(half, 'driver-6', base, comp, 'MoGe-2 Z/f times TRUE focal vs MoGe-2')
    score(half, 'driver-6', rerun, comp, 'MoGe-2 Z/f times TRUE focal vs MoGe-2 given TRUE focal')
    ens = {k: float(np.mean([p[k] for p in PUB])) for k in base}
    ensK = {k: float(np.mean([p[k] for p in PUBK])) for k in base}
    score(half, 'driver-6', ens, comp, 'MoGe-2 Z/f times TRUE focal vs frozen ensemble without focal')
    score(half, 'driver-6', ensK, comp, 'MoGe-2 Z/f times TRUE focal vs frozen ensemble given TRUE focal')


def driver6_rgb(half):
    """No measured focal. Z/f times the predictor's own focal is exactly Z, so only a different focal source can change anything."""
    E = collections.defaultdict(dict); F = collections.defaultdict(dict)
    for d in lib.VIDEO:
        R = lib.records(d)
        for row in lib.pack(d, half):
            k = (row['family'], row['scene'], row['id']); z = row.load()
            for m in lib.ENS+['moge2']:
                r = R[m][row['id'], 'U']; E[m][k] = r['e_med']; F[m][k] = lnf(r['fov'])-lnf(r['fov_gt'])
            E['ens'][k] = lib.err(lib.ensemble(z), z['truth_uvz']); F['ens'][k] = float(np.mean([F[m][k] for m in lib.ENS]))
    print('driver-6 without a measured focal (video packs): Z/f of one source times the focal of another')
    print('  mean |focal error|', {m: {f: round(float(np.mean([abs(v) for k, v in F[m].items() if k[0] == f])), 3) for f in sorted({k[0] for k in F[m]})} for m in F})
    mix = lambda a, b: {k: E[a][k]-F[a][k]+F[b][k] for k in E[a]}
    score(half, 'driver-6', E['moge2'], mix('moge2', 'ens'), 'MoGe-2 Z/f times ensemble-mean focal vs MoGe-2')
    score(half, 'driver-6', E['ens'], mix('moge2', 'ens'), 'MoGe-2 Z/f times ensemble-mean focal vs ensemble')
    for m in (lib.ENS if half == 'dev' else [BEST_FOCAL]):
        score(half, 'driver-6', E['ens'], mix('ens', m), f'ensemble Z/f times {m} focal vs ensemble')


# ---------- driver-15 ----------
def load15(half):
    out = {}
    for d in lib.VIDEO:
        for row in lib.pack(d, half):
            z = row.load(); L = np.array([np.log(z[f'{m}_U'].astype(np.float64)) for m in lib.ENS]); e = lib.sample(L.mean(0), z['truth_uvz'])-np.log(z['truth_uvz'][:, 2])
            s = np.nanmedian(L-L.mean(0), axis=(1, 2)).std(); out[row['family'], row['scene'], row['id']] = (np.exp(e), float(s), float(np.median(e)))
    return out


def load15_sets(half):
    """Seven benchmarks: ensemble e and member spread from published per-image results; within-image residual taken as normal with the size of MoGe-2's scale-aligned AbsRel (proxy)."""
    z = np.polynomial.hermite_e.hermegauss(41); out = {}
    H = lib.split({k: 0 for k in PUB[0] if all(k in p for p in PUB)}, half); R = {s: lib.records('bench/'+s)['moge2'] for s in SETS}
    for k in H:
        v = np.array([p[k] for p in PUB]); out[k] = (np.exp(v.mean()+R[k[0]][k[2], 'U']['al']*np.sqrt(np.pi/2)*z[0]), float(v.std()), float(v.mean()), z[1]/z[1].sum())
    return out


def rel(D, sh):
    return {k: float(np.average(np.abs(v[0]*np.exp(-sh(v[1]))-1), weights=v[3] if len(v) > 3 else None)) for k, v in D.items()}


def macro(V):
    return lib.compare(V, V, draws=2)['macro']['base']


FORMS = {'k*s^2 (tested form)': (lambda k: lambda s: k*s*s, np.arange(-4, 30, .5)), 'k*s (linear)': (lambda k: lambda s: k*s, np.arange(-1, 3, .05)),
         'k*min(s,.2)^2 (capped)': (lambda k: lambda s: k*min(s, .2)**2, np.arange(-4, 30, .5)), 'constant (control)': (lambda k: lambda s: k, np.arange(-.3, .4, .01))}


def driver15(half, load, name):
    dev = load('dev'); te = dev if half == 'dev' else load(half); fams = sorted({k[0] for k in te}); base = rel(te, lambda s: 0)
    print(f'driver-15, {name}: {len(te)} images; s by family (median, max)', {f: (round(float(np.median([v[1] for k, v in te.items() if k[0] == f])), 3), round(max(v[1] for k, v in te.items() if k[0] == f), 2)) for f in fams})
    b = {k: v[2] for k, v in te.items()}
    score(half, 'driver-15', base, rel(te, lambda s: s*s), name+', AbsRel, theory shift s^2, nothing fitted')
    for n, (form, grid) in FORMS.items():
        if half == 'judge' and 'linear' in n:
            continue
        new, en, P = {}, {}, {}
        tab = {k: [] for k in fams}
        for p in grid:                                          # per-family dev AbsRel at each grid value
            r = lib.compare(*(2*[rel(dev, form(p))]), draws=2)['families']
            for f in fams:
                tab[f].append(r[f]['base'])
        for f in fams:
            p = grid[int(np.argmin(np.mean([tab[g] for g in fams if g != f], 0)))]; P[f] = round(float(p), 2)
            T = {k: v for k, v in te.items() if k[0] == f}; new.update(rel(T, form(p))); en.update({k: v[2]-form(p)(v[1]) for k, v in T.items()})
        score(half, 'driver-15', base, new, f'{name}, AbsRel, {n}'); print('      fitted', P, ' |e| gain %.1f' % lib.compare(b, en, draws=2)['macro']['gain_pct'])
        if n.startswith('k*s^2'):
            w = sorted(((new[k]-base[k], k, te[k][1]) for k in te), reverse=True)[:6]; print('      worst images', [(k[0], k[1], round(d, 2), 's=%.2f' % s) for d, k, s in w])


def why15(half, load, name):
    """What carries the s^2 shift: the per-image spread, or just moving nearer by the same average amount? And what does it do to |e|? Added after the first judge run."""
    te = load(half); dev = load('dev'); c = float(np.mean([v['base'] for v in lib.compare(*(2*[{k: v[1]**2 for k, v in dev.items()}]), draws=2)['families'].values()]))
    base, new, flat = rel(te, lambda s: 0), rel(te, lambda s: s*s), rel(te, lambda s: c); b = {k: v[2] for k, v in te.items()}
    print(f'driver-15 follow-up, {name}; dev mean s^2 = {c:.4f}')
    score(half, 'driver-15', b, {k: v[2]-v[1]**2 for k, v in te.items()}, name+', |e|, theory shift s^2')
    score(half, 'driver-15', base, flat, name+', AbsRel, same mean shift for every image')
    score(half, 'driver-15', flat, new, name+', AbsRel, s^2 against same mean shift')
    F = lib.compare(base, new, draws=2)['families']; g = {f: v['base']-v['new'] for f, v in F.items()}
    print('  share of the AbsRel gain by family', {f: round(x/sum(g.values()), 2) for f, x in g.items()}, ' gain % leaving one family out', {f: round(100*(sum(g.values())-g[f])/(sum(v['base'] for v in F.values())-F[f]['base']), 1) for f in g})


PUB = [lib.published(m) for m in lib.ENS]; PUBK = [lib.published(m+'_withK') for m in lib.ENS]
BEST_FOCAL = 'metricanything_pointmap'                                           # set from the dev run


def main(argc: int, *argv: str) -> int:
    half = argv[1]; assert half in ('dev', 'judge')
    if argv[2:] == ('why',):
        why15(half, load15, 'video packs'); why15(half, load15_sets, 'seven sets (proxy)'); return 0
    driver6(half); driver6_rgb(half); driver15(half, load15, 'video packs'); driver15(half, load15_sets, 'seven sets (proxy)')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
