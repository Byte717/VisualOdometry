"""Round 3 focal-gain tests: camera-3, driver-5, architecture-3.

usage: python test.py dev|judge      gains and lambda are always fitted on the dev half; the argument picks the half scored.
`judge` logs every scored comparison through lib.judge (main look or "control").
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lib

HALF = sys.argv[1]
ENS, FIVE = lib.ENS, lib.ENS+['moge2']
MOGE = ['moge2', 'metricanything_pointmap', 'foundationgeo']
FAM = ['ETH3D-indoor', 'ETH3D-outdoor', 'ARKitScenes-video', 'Argoverse2']
SRC = {'ETH3D-indoor': 'eth3d', 'ETH3D-outdoor': 'eth3d', 'ARKitScenes-video': 'arkv', 'Argoverse2': 'av2'}
SOURCES = ['eth3d', 'arkv', 'av2']
BENCH = ['KITTI', 'DDAD', 'iBims-1', 'DIODE']


def score(E):
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, v in E.items():
        by[k[0]][k[1]].append(abs(v))
    return float(np.mean([np.mean([np.mean(v) for v in S.values()]) for S in by.values()]))


def run(idea, base, new, note, main=False):
    if HALF == 'judge':
        return lib.judge(idea, base, new, note if main else 'control: '+note)
    return lib.compare(base, new)


# ---------------------------------------------------------------- pack
def load_pack():
    out = []
    for d in lib.VIDEO:
        R = lib.records(d)
        for r in lib.pack(d, 'all'):
            z, i = r.load(), r['id']; uvz = z['truth_uvz']; t = uvz[:, 2]
            def lf(rec):                        # ln(f_model / f_true) from horizontal fov
                return float(np.log(np.tan(np.radians(rec['fov_gt'])/2)/np.tan(np.radians(rec['fov'])/2)))
            with np.errstate(divide='ignore', invalid='ignore'):
                L = {(m, g): lib.sample(np.log(z[f'{m}_{g}'].astype(np.float32)), uvz) for m in FIVE for g in 'UKS' if f'{m}_{g}' in z}
            ens = {g: np.mean([L[m, g] for m in ENS], 0) for g in 'UKS' if all((m, g) in L for m in ENS)}
            keep = np.ones(len(t), bool)
            if d == 'av2':                      # one mask for every method: gross outliers against the frozen ensemble
                res = ens['U']-np.log(t); keep = np.abs(res-np.nanmedian(res)) <= np.log(2)
            e = lambda lp: float(np.nanmedian(lp-np.log(t)))
            def absrel(lp, align=False):
                p, g = np.exp(lp[keep].astype(float)), t[keep].astype(float); ok = np.isfinite(p)
                p, g = p[ok], g[ok]
                if align:
                    p = p*np.median(g/p)
                return float(np.mean(np.abs(p-g)/g))
            x = {m: lf(R[m][i, 'U']) for m in FIVE}
            row = dict(key=(r['family'], r['scene'], i), half=r['half'], src=d, x=x, e={k: e(v) for k, v in L.items()}, ens={g: e(v) for g, v in ens.items()},
                       # supplied SfM focal = the fov the S rerun of MetricAnything reports (it honours the supplied K exactly)
                       xS=lf(R['metricanything_pointmap'][i, 'S']) if 'S' in ens else None, arch={}, masked=float(1-keep.mean()))
            for m in MOGE:
                stretch = L[m, 'U']-x[m]; shift = L[m, 'K']
                row['arch'][m] = {}
                for lam in LAMS:
                    lp = lam*stretch+(1-lam)*shift
                    row['arch'][m][lam] = (e(lp), absrel(lp), absrel(lp, True))
            out.append(row)
    return out


LAMS = [round(float(a), 2) for a in np.linspace(0, 1, 11)]


def slope(rows, m, fams):
    """e_U on ln(f_hat/f), one intercept per family, every scene weighted equally."""
    num = den = 0.0
    for f in fams:
        R = [r for r in rows if r['key'][0] == f]
        if not R:
            continue
        n = collections.Counter(r['key'][1] for r in R)
        w = np.array([1/n[r['key'][1]] for r in R]); x = np.array([r['x'][m] for r in R]); y = np.array([r['e'][m, 'U'] for r in R])
        x, y = x-np.average(x, weights=w), y-np.average(y, weights=w)
        num += (w*x*y).sum()/w.sum(); den += (w*x*x).sum()/w.sum()
    return float(num/den)


def slope_ci(rows, m, fams, draws=1000):
    rng = np.random.default_rng(0); by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r['key'][0] in fams:
            by[r['key'][0]][r['key'][1]].append(r)
    B = []
    for _ in range(draws):
        S = []
        for f, sc in by.items():
            names = list(sc)
            for j, k in enumerate(rng.integers(0, len(names), len(names))):
                S += [dict(r, key=(f, f'{j}', r['key'][2])) for r in sc[names[k]]]
        B.append(slope(S, m, fams))
    return [float(v) for v in np.percentile(B, [2.5, 97.5])]


def camera3(P, out):
    fit = [r for r in P if r['half'] == 'dev']; ev = [r for r in P if r['half'] == HALF]
    groups = {s: [f for f in FAM if SRC[f] == s] for s in SOURCES}
    g_src = {m: {s: dict(g=slope(ev, m, F), ci=slope_ci(ev, m, F)) for s, F in groups.items()} for m in FIVE}
    g_fam = {m: {f: slope(ev, m, [f]) for f in FAM} for m in FIVE}
    lofo = {s: {m: slope(fit, m, [f for f in FAM if SRC[f] != s]) for m in FIVE} for s in SOURCES}
    out['g_by_source'], out['g_by_family'], out['g_lofo_dev_fit'] = g_src, g_fam, lofo
    out['g_range_over_sources'] = {m: max(v['g'] for v in g_src[m].values())-min(v['g'] for v in g_src[m].values()) for m in ENS}

    base = {r['key']: r['ens']['U'] for r in ev}
    # ln(f*/f) per image for each focal source
    def shifted(r, lnstar, g):
        return r['ens']['U']+float(np.mean([g[m]*(lnstar-r['x'][m]) for m in ENS]))
    one = {m: 1.0 for m in ENS}
    truef_gain = {r['key']: shifted(r, 0.0, lofo[r['src']]) for r in ev}
    truef_g1 = {r['key']: shifted(r, 0.0, one) for r in ev}
    truef_rerun = {r['key']: r['ens']['K'] for r in ev}
    cons_gain = {r['key']: shifted(r, float(np.mean([r['x'][m] for m in ENS])), lofo[r['src']]) for r in ev}
    cons_g1 = {r['key']: shifted(r, float(np.mean([r['x'][m] for m in ENS])), one) for r in ev}
    # SfM focal, only in scenes where it is within 10% of the ensemble's
    d = collections.defaultdict(list)
    for r in ev:
        if r['xS'] is not None:
            d[r['key'][:2]].append(r['xS']-float(np.mean([r['x'][m] for m in ENS])))
    ok = {k for k, v in d.items() if abs(np.median(v)) <= np.log(1.1)}
    use = lambda r: r['xS'] is not None and r['key'][:2] in ok
    sfm = {n: {r['key']: (f(r) if use(r) else r['ens']['U']) for r in ev} for n, f in
           [('gain', lambda r: shifted(r, r['xS'], lofo[r['src']])), ('g1', lambda r: shifted(r, r['xS'], one)), ('rerun', lambda r: r['ens']['S'])]}
    out['sfm_scenes_accepted'] = sorted('/'.join(k) for k in ok); out['sfm_images_accepted'] = sum(map(use, ev))

    res = {}
    res['true f: gain rule vs frozen'] = run('camera-3', base, truef_gain, 'true focal gain rule vs frozen ensemble', True)
    res['true f: rerun vs frozen'] = run('camera-3', base, truef_rerun, 'true focal rerun vs frozen')
    res['true f: g=1 vs frozen'] = run('camera-3', base, truef_g1, 'true focal g=1 shift vs frozen')
    better = truef_rerun if score(truef_rerun) <= score(truef_g1) else truef_g1
    res['better_comparator'] = 'rerun' if better is truef_rerun else 'g=1'
    res['true f: gain rule vs better of rerun, g=1'] = run('camera-3', better, truef_gain, 'gain rule vs better of rerun/g=1 (criterion 2)')
    res['consensus f: gain rule vs frozen'] = run('camera-3', base, cons_gain, 'consensus focal gain rule vs frozen (criterion 3)')
    res['consensus f: g=1 vs frozen'] = run('camera-3', base, cons_g1, 'consensus focal g=1 vs frozen')
    for n, v in sfm.items():
        res[f'SfM f: {n} vs frozen'] = run('camera-3', base, v, f'SfM focal {n} vs frozen')
    out['scores'] = res

    # how far depth should move against how far the rerun moves it
    resp = {}
    for m in FIVE:
        for g in 'KS':
            if m == 'moge2' and g == 'S':
                continue
            for f in FAM:
                R = [r for r in ev if r['key'][0] == f and (m, g) in r['e']]
                if not R:
                    continue
                should = np.array([(0.0 if g == 'K' else r['xS'])-r['x'][m] for r in R]); did = np.array([r['e'][m, g]-r['e'][m, 'U'] for r in R])
                n = collections.Counter(r['key'][1] for r in R); w = np.array([1/n[r['key'][1]] for r in R])
                resp[f'{m} {g} {f}'] = dict(mean_should=float(np.average(should, weights=w)), mean_did=float(np.average(did, weights=w)),
                                           slope_through_origin=float((w*should*did).sum()/(w*should**2).sum()))
    out['rerun_response'] = resp


# ---------------------------------------------------------------- driver-5
def driver5(out):
    U = [lib.published(m) for m in ENS]; K = [lib.published(m+'_withK') for m in ENS]
    every = set().union(*U); keys = sorted(k for k in every if all(k in u for u in U))
    out['excluded_no_U'] = len(every)-len(keys); out['no_K_keep_base'] = sum(not all(k in v for v in K) for k in keys)
    eU = {k: float(np.mean([u[k] for u in U])) for k in keys}
    c = {k: (float(np.mean([v[k] for v in K]))-eU[k] if all(k in v for v in K) else 0.0) for k in keys}
    dev, ev = lib.split(eU, 'dev'), lib.split(eU, HALF)
    grid = np.linspace(-0.5, 2.0, 501)
    def best(F):
        train = [k for k in dev if k[0] != F]
        return float(grid[np.argmin([score({k: eU[k]+a*c[k] for k in train}) for a in grid])])
    fams = sorted({k[0] for k in keys}); a = {F: best(F) for F in fams}
    out['fraction_lofo'] = a
    # diagnostic only: the fraction that would be best on each set itself (scored half)
    out['fraction_best_within_set'] = {F: float(grid[np.argmin([score({k: ev[k]+g*c[k] for k in ev if k[0] == F}) for g in grid])]) for F in fams}
    part = {k: eU[k]+a[k[0]]*c[k] for k in ev}; full = {k: eU[k]+c[k] for k in ev}
    out['scores'] = {
        'partial vs frozen': run('driver-5', ev, part, 'fraction of true-focal camera part vs frozen', True),
        'full vs frozen': run('driver-5', ev, full, 'full true-focal rerun vs frozen'),
        'partial vs full': run('driver-5', full, part, 'partial vs full rerun')}


# ---------------------------------------------------------------- architecture-3
def arch3(P, out):
    dev = [r for r in P if r['half'] == 'dev']; ev = [r for r in P if r['half'] == HALF]
    E = lambda rows, fn: {r['key']: fn(r) for r in rows}
    j = dict(e=0, raw=1, aligned=2)
    mean3 = lambda lam_of, q: (lambda r: float(np.mean([abs(r['arch'][m][lam_of(r, m)][j[q]]) for m in MOGE])))
    lam = {s: {m: min(LAMS, key=lambda l: score(E([r for r in dev if r['src'] != s], lambda r: r['arch'][m][l][1]))) for m in MOGE} for s in SOURCES}
    out['lambda_lofo_dev_fit'] = lam
    out['masked_av2_point_fraction'] = float(np.mean([r['masked'] for r in ev if r['src'] == 'av2']))
    shift = lambda r, m: 0.0; stretch = lambda r, m: 1.0; fitted = lambda r, m: lam[r['src']][m]
    res = {}
    for q in ['raw', 'e', 'aligned']:
        res[f'3 models {q}: stretch vs shift'] = run('architecture-3', E(ev, mean3(shift, q)), E(ev, mean3(stretch, q)), f'pack {q}: stretch vs shift, mean of 3 models', q == 'raw')
        res[f'3 models {q}: lambda vs shift'] = run('architecture-3', E(ev, mean3(shift, q)), E(ev, mean3(fitted, q)), f'pack {q}: lambda vs shift')
    ends = [E(ev, mean3(shift, 'raw')), E(ev, mean3(stretch, 'raw'))]
    res['3 models raw: lambda vs better of 0 and 1'] = run('architecture-3', min(ends, key=score), E(ev, mean3(fitted, 'raw')), 'pack raw: lambda vs better end')
    for m in MOGE:
        for q in ['raw', 'e', 'aligned']:
            res[f'{m} {q}: stretch vs shift'] = run('architecture-3', E(ev, lambda r: r['arch'][m][0.0][j[q]]), E(ev, lambda r: r['arch'][m][1.0][j[q]]), f'pack {m} {q}')
    # frozen ensemble with true focal: MoGe-type members stretched instead of shift-solved, |e| only (log average of medians)
    def ens_stretch(r):
        return r['ens']['K']+sum(r['e'][m, 'U']-r['x'][m]-r['e'][m, 'K'] for m in ['metricanything_pointmap', 'foundationgeo'])/4
    res['ensemble (approx) e: stretch vs shift'] = run('architecture-3', E(ev, lambda r: r['ens']['K']), E(ev, ens_stretch), 'ensemble approx, 2 members stretched')

    # seven-benchmark part: only MoGe-2 has a predicted focal on the benchmarks
    PU, PK = lib.published('moge2'), lib.published('moge2_withK')
    half = lib.half_map()
    sh, st, missing = {}, {}, 0
    for ds in BENCH:
        R = lib.records('bench/'+ds)['moge2']
        for k, v in PU.items():
            if k[0] != ds or half[k[:2]] != HALF:
                continue
            rec = R.get((k[2], 'U'))
            if rec is None or k not in PK:
                missing += 1; sh[k] = st[k] = PK.get(k, v); continue
            x = float(np.log(np.tan(np.radians(rec['fov_gt'])/2)/np.tan(np.radians(rec['fov'])/2)))
            sh[k], st[k] = PK[k], v-x
    res['bench moge2 e: stretch vs shift'] = run('architecture-3', sh, st, 'MoGe-2 KITTI/DDAD/iBims/DIODE |e| (criterion: not worse by >2%)')
    out['bench_missing_keep_shift'] = missing
    out['scores'] = res


P = load_pack()
out = dict(half=HALF, pack_images=sum(r['half'] == HALF for r in P),
           pack_scenes={f: len({r['key'][1] for r in P if r['half'] == HALF and r['key'][0] == f}) for f in FAM},
           bench_and_dimed_scenes=dict(collections.Counter(k[0] for k, v in lib.half_map().items() if v == HALF)))
for name, fn in [('camera-3', lambda o: camera3(P, o)), ('driver-5', driver5), ('architecture-3', lambda o: arch3(P, o))]:
    out[name] = {}; fn(out[name])
json.dump(out, open(HERE/f'result_{HALF}.json', 'w'), indent=1)


def show(name, r):
    m = r['macro']
    print(f"{name:55s} base {m['base']:.4f} new {m['new']:.4f} gain {m['gain_pct']:6.1f}% [{m['ci'][0]:.1f}, {m['ci'][1]:.1f}] | "+'  '.join(f"{f[:9]} {v['base']:.3f}>{v['new']:.3f}" for f, v in r['families'].items()))


for k, v in out.items():
    if isinstance(v, dict) and 'scores' in v:
        print('\n==', k)
        for n, r in v['scores'].items():
            show(n, r) if isinstance(r, dict) else print(n, r)
        print(json.dumps({a: b for a, b in v.items() if a not in ('scores', 'sfm_scenes_accepted')}, default=float))
    else:
        print(k, v)
