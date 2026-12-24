"""Independent check of relief/test.py (architecture-1, offline part). Does not import test.py.
Differences from test.py: true focal from the K matrix, own pixel lookup, own averaging and bootstrap; e also taken from the saved full-resolution records.
Added: consensus focal (RGB only, no training), a simulated head sitting exactly at the idea's focal pass mark (dev only), seven-benchmark ceiling.
Usage: check.py dev | judge     (judge logs each look with "check" in the note)
       check.py dev|judge partial   (only: 75% of the true-focal correction, fraction frozen after dev; tests whether the full correction is really a ceiling)"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lib

HALF = sys.argv[1]; PARTIAL = 'partial' in sys.argv
foc = lambda fov: -np.log(2*np.tan(np.deg2rad(fov)/2))      # ln(f/width)
D = []; flags = dict(id_mismatch=0, fov_vs_K=0.0, e_pack_vs_record=[], portrait=0, nonfinite=0)
for d in lib.VIDEO:
    rec = lib.records(d)
    for r in lib.pack(d, HALF):
        z = r.load(); H, W = z['hw']; u, v, t = z['truth_uvz'].T; q = rec['moge2'][r['id'], 'U']
        assert q['id'] == r['id'] and q['scene'] == r['scene'] and q['family'] == r['family']
        m = z['moge2_U'].astype(np.float64); y, x = np.minimum((v*m.shape[0]).astype(int), m.shape[0]-1), np.minimum((u*m.shape[1]).astype(int), m.shape[1]-1)
        with np.errstate(all='ignore'):
            e = np.nanmedian(np.log(m[y, x]/t)); en = np.nanmedian(np.mean([np.log(z[f'{a}_U'].astype(np.float64)[y, x]) for a in lib.ENS], 0)-np.log(t))
        ftrue = np.log(z['K'][0, 0]/W); own = foc(q['fov'])
        other = [foc(rec[a][r['id'], 'U']['fov']) for a in lib.ENS]
        flags['fov_vs_K'] = max(flags['fov_vs_K'], abs(ftrue-foc(q['fov_gt']))); flags['e_pack_vs_record'].append(abs(e-q['e_med'])); flags['portrait'] += int(H > W)
        flags['id_mismatch'] += int(abs(np.mean(np.log(t))-q['lz']) > .05); flags['nonfinite'] += int(not np.isfinite([e, en, ftrue, own, *other]).all())
        enrec = np.mean([rec[a][r['id'], 'U']['e_med'] for a in lib.ENS])
        D.append((d, r['family'], r['scene'], r['id'], e, q['e_med'], en, enrec, ftrue-own, np.mean(other)-own, np.mean(other+[own])-own))
flags['e_pack_vs_record'] = [float(f(flags['e_pack_vs_record'])) for f in (np.median, np.max)]
print(HALF, len(D), flags)
S, F, C, I = (np.array([x[i] for x in D]) for i in range(4)); e, erec, en, enrec, y, c4, c5 = np.array([x[4:] for x in D], float).T
scenes = {d: [np.flatnonzero((S == d) & (C == s)) for s in np.unique(C[S == d])] for d in lib.VIDEO}


def table(v):
    """images -> scenes -> dataset; returns per-dataset arrays of scene means"""
    return {d: np.array([v[i].mean() for i in L]) for d, L in scenes.items()}


def show(name, new, base=None, n=4000):
    a = table(np.abs(new)); b = table(np.abs(e if base is None else base)); rng = np.random.default_rng(1); num = den = 0
    for d in a:
        k = rng.integers(0, len(a[d]), (n, len(a[d]))); num = num+a[d][k].mean(1); den = den+b[d][k].mean(1)
    M, B = np.mean([a[d].mean() for d in a]), np.mean([b[d].mean() for d in b]); lo, hi = np.percentile(100*(1-num/den), [2.5, 97.5])
    print(f'{name:44s} {M:.4f} vs {B:.4f}  {100*(1-M/B):+.1f}% [{lo:.1f}, {hi:.1f}]', {d: f'{a[d].mean():.4f} ({100*(1-a[d].mean()/b[d].mean()):+.0f}%)' for d in a}); return M


foc_err = lambda s: (float(np.mean([x.mean() for x in table(np.abs(y-s)).values()])), {d: round(float(x.mean()), 3) for d, x in table(np.abs(y-s)).items()})
show('ceiling, true focal', e+y); show('ceiling, e from full-res records', erec+y, erec); show('ceiling against ensemble', e+y, en); show('  same, full-res records', erec+y, enrec); show('ensemble against MoGe-2', en)
show('consensus focal, 4 models', e+c4); show('consensus focal, 4 + MoGe-2', e+c5); show('consensus focal 4+1 against ensemble', e+c5, en); show('  same, full-res records', erec+c5, enrec)
print('focal error: own', foc_err(0), '| consensus 4', foc_err(c4), '| consensus 4+1', foc_err(c5))
if HALF == 'dev':
    # head that just meets the idea's focal pass mark (mean |focal error| .060): what depth error does it buy?
    rng = np.random.default_rng(0); sid = {k: i for i, k in enumerate(sorted({(a, b) for a, b in zip(S, C)}))}; g = np.array([sid[a, b] for a, b in zip(S, C)])
    f0 = foc_err(0)[0]; lin = .060/f0; print('shrink arm: residual = %.2f x own focal error' % lin); show('sim head, focal .060, residual proportional', e+y*(1-lin)); show('  same against ensemble', e+y*(1-lin), en)
    for lab, E0 in (('pack maps', e), ('full-res records', erec)):
        for T in (.02, .03, .04, .05, .060):
            out = []
            for _ in range(200):
                n = rng.normal(size=len(sid))[g]+rng.normal(size=len(y)); n *= T/np.mean([x.mean() for x in table(np.abs(n)).values()])
                out.append(np.mean([x.mean() for x in table(np.abs(E0+y+n)).values()]))
            print('sim head, %s, focal error %.3f, independent scene + image noise: |e| mean %.4f, 5-95%% %.4f to %.4f; share of draws <= .081: %.2f' % (lab, T, np.mean(out), *np.percentile(out, [5, 95]), np.mean(np.array(out) <= .081)))
E = lambda v: {(f, s, i): float(x) for f, s, i, x in zip(F, C, I, v)}
if HALF == 'judge' and not PARTIAL:
    lib.judge('architecture-1', E(e), E(e+y), 'check: CEILING (true focal) reproduced; base MoGe-2 own focal')
    lib.judge('architecture-1', E(e), E(e+c5), 'check: control, consensus focal of 4 models + MoGe-2, RGB only; base MoGe-2 own focal')
    lib.judge('architecture-1', E(en), E(e+c5), 'check: control, consensus focal against the four-model ensemble')

# seven published benchmarks: ceiling against the ensemble
P = {a: lib.split(lib.published(a), HALF) for a in ['moge2', *lib.ENS]}; keys = set.intersection(*map(set, P.values())); print('published images', {a: len(v) for a, v in P.items()}, 'common', len(keys))
fr = {}
for ds in ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']:
    fr.update({(ds, i): foc(q['fov_gt'])-foc(q['fov']) for (i, _), q in lib.records('bench/'+ds)['moge2'].items()})
norm = lambda k: k[2]
miss = [k for k in keys if (k[0], norm(k)) not in fr]; print('published ids without a saved focal:', len(miss), miss[:3])
keys = sorted(keys); base = {k: P['moge2'][k] for k in keys}; ens = {k: float(np.mean([P[a][k] for a in lib.ENS])) for k in keys}; ceil = {k: base[k]+fr.get((k[0], norm(k)), np.nan) for k in keys}
if PARTIAL:
    show('75% of true-focal correction', e+.75*y); show('  against full correction', e+.75*y, e+y); show('  against ensemble', e+.75*y, en); show('  against full correction, full-res records', erec+.75*y, erec+y); show('  against ensemble, full-res records', erec+.75*y, enrec)
    p75 = {k: base[k]+.75*(ceil[k]-base[k]) for k in keys}
    for name, a, b in [('75% correction vs full correction', ceil, p75), ('75% correction vs ensemble', ens, p75)]:
        r = lib.judge('architecture-1', a, b, f'check: seven benchmarks, oracle focal, {name}') if HALF == 'judge' else lib.compare(a, b)
        print('7 sets,', name, {k: (round(v['base'], 4), round(v['new'], 4), round(v['gain_pct'], 1), [round(x, 1) for x in v['ci']]) for k, v in dict(macro=r['macro'], **r['families']).items()})
    sys.exit()
for name, a, b in [('ceiling vs MoGe-2', base, ceil), ('ceiling vs ensemble', ens, ceil)]:
    r = lib.judge('architecture-1', a, b, f'check: seven benchmarks, CEILING, {name}') if HALF == 'judge' else lib.compare(a, b)
    print('7 sets,', name, 'failures', r['failures'], {k: (round(v['base'], 4), round(v['new'], 4), round(v['gain_pct'], 1), [round(x, 1) for x in v['ci']]) for k, v in dict(macro=r['macro'], **r['families']).items()})
if HALF == 'dev':
    ks = sorted(keys); fam = np.array([k[0] for k in ks]); gid = {a: i for i, a in enumerate(sorted({k[:2] for k in ks}))}; g = np.array([gid[k[:2]] for k in ks]); rng = np.random.default_rng(0)
    B, Y = np.array([base[k] for k in ks]), np.array([fr[k[0], k[2]] for k in ks]); N = np.array([ens[k] for k in ks]); sm = lambda v: np.mean([np.mean([v[g == i].mean() for i in np.unique(g[fam == f])]) for f in np.unique(fam)])
    print('7 sets dev: own %.4f ceiling %.4f ensemble %.4f; focal error own %.4f' % (sm(abs(B)), sm(abs(B+Y)), sm(abs(N)), sm(abs(Y))))
    for T in (.02, .03, .04, .05, .060):
        o = []
        for _ in range(20):
            n = rng.normal(size=7)[np.unique(fam, return_inverse=True)[1]]+rng.normal(size=len(ks)); n *= T/sm(abs(n)); o.append(sm(abs(B+Y+n)))
        print('7 sets dev, sim head focal error %.3f (family + image noise): |e| %.4f' % (T, np.mean(o)))
    for T in (.02, .03, .04, .05, .060):
        print('7 sets dev, sim head focal error %.3f (residual proportional to own focal error): |e| %.4f' % (T, sm(abs(B+Y*(1-T/sm(abs(Y)))))))
    print('7 sets dev, five members: with MoGe-2 as is %.4f, with ceiling MoGe-2 %.4f' % (sm(abs(.8*N+.2*B)), sm(abs(.8*N+.2*(B+Y)))))
