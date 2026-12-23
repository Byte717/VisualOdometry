"""Independent check of test-time-1 (dev half only, no judge look). Own solver; does not import test.py.

For each image and reference B (truth depth, or another model's map) the cost of a depth shift c is the spread of (D_A+c)/B over 48 patches.
A grid over c gives ln f(c); a Gaussian prior on ln f, centred on the models' geometric-mean focal, is added (the tester left the prior out).
Error is scored two ways: `cf` through the idea's closed form, `cal` = ln f(c) - ln f(c_K), where c_K is the shift of the stored true-focal map, so the
closed form's own error cannot hurt the idea.

  python check.py [spread]            per-image fits and the main table (3 min); `spread` swaps the York cost for the plain ratio spread
  python check.py summary [spread]    leave-one-family-out weight, intervals, effect on depth, tester outliers
"""
import sys, json, math, collections
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.dont_write_bytecode = True; import lib
AS = ['moge2', 'metricanything_pointmap']; ALL = lib.ENS+['moge2']
GRID = np.linspace(-.45, .45, 181)                       # candidate ln f(c)/f_A
SIG = [0, .003, .01, .02, .03, .05, .1, .2, .5, 1e3]     # patch noise; 0 = no prior, 1e3 = prior only
YORK = 'spread' not in sys.argv
TAU = .10                                                # prior sd of ln f, about the size of the models' own error


def lnf(deg): return -math.log(2*math.tan(math.radians(deg)/2))


def ratio(a, r2, c):
    r = a[:, None]/(a[:, None]+c); return np.log((r2[:, None]*r).sum(0)/(r2[:, None]*r*r).sum(0))


def cells(u, v, x, y, hw):
    R, C = (8, 6) if hw[0] > hw[1] else (6, 8); p = np.minimum((v*R).astype(int), R-1)*C+np.minimum((u*C).astype(int), C-1)
    P = [(np.median(x[p == q]), np.median(y[p == q])) for q in np.unique(p) if (p == q).sum() >= 10]; return np.array(P).T


def cost(x, y, cs):
    """Robust mean square misfit of x+c = s*y for every c, s = median ratio. York: relative noise on both maps (the idea's choice). Spread: plain ratio spread."""
    q = (x[:, None]+cs)/y[:, None]; s = np.median(q, 0); q = (x[:, None]+cs-s*y[:, None])/np.sqrt((x[:, None]**2+(s*y[:, None])**2)/2) if YORK else q/s-1; return (np.minimum(np.abs(q), .3)**2).mean(0)


def summary():
    """From the saved rows: truth-free prior weight chosen on the other families, all pairs combined, shift applied to the depth itself, outliers in the tester's rows."""
    R = json.load(open(lib.SCRATCH/f'check_shift_crossing_rows_{YORK}.json')); key = lambda r: (r['family'], r['scene'], r['id']); rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
    show = lambda n, c: print(f"  {n:46s} {c['macro']['base']:.4f} -> {c['macro']['new']:.4f} gain {c['macro']['gain_pct']:+.1f}% [{c['macro']['ci'][0]:+.1f}, {c['macro']['ci'][1]:+.1f}] ", {f: round(v['gain_pct']) for f, v in c['families'].items()})
    for m in AS:
        for B in ['truth', 'unidepth_v2', 'unik3d']:
            S = [r for r in R if r['A'] == m and r['B'] == B]; P = {key(r): r['prior'] for r in S}; new = {}; print(m, B)
            score = {g: lib.compare(P, {key(r): r['cf'][str(g)] for r in S}, draws=2)['families'] for g in SIG}
            for f in {r['family'] for r in S}:
                g = min(SIG, key=lambda g: np.mean([v['new'] for h, v in score[g].items() if h != f])); new.update({key(r): r['cf'][str(g)] for r in S if r['family'] == f})
            show('|ln f| geomean focal -> crossing+prior, LOFO', lib.compare(P, new)); g = min(SIG, key=lambda g: np.mean([v['new'] for v in score[g].values()]))
            show(f'same, best in-sample weight ({g})', lib.compare(P, {key(r): r['cf'][str(g)] for r in S}))
            show('|e| no focal -> D_A + crossing shift', lib.compare({key(r): r['ea'] for r in S}, {key(r): r['en']['0'] for r in S}))
            show('|e| no focal -> true-focal map', lib.compare({key(r): r['ea'] for r in S}, {key(r): r['eK'] for r in S}))
    E = collections.defaultdict(list); P = {}
    for r in R:
        if r['B'] in ('unidepth_v2', 'unik3d'): E[key(r)].append(r['cf']['0']); P[key(r)] = r['prior']
    c = [lib.compare(P, {k: (1-w)*P[k]+w*float(np.median(v)) for k, v in E.items()}) for w in np.linspace(0, 1, 26)]; show('all 4 (A,B) pairs, median, best in-sample blend', max(c, key=lambda q: q['macro']['gain_pct'])); show('all 4 pairs, crossing only', c[-1])
    T = [r for r in json.load(open(HERE/'step0_dev_rows.json')) if r['A'] == AS[1]]; e = np.abs([r['e_log_0'] for r in sorted(T, key=lambda r: -r['spread']) if np.isfinite(r['e_log_0'])][:math.ceil(.4*len(T))])
    print(f'tester .183 row at exactly 40%: rms {rms(e):.3f}, median {np.median(e):.3f}, {int((e > .45).sum())} of {len(e)} above .45, rms without them {rms(e[e <= .45]):.3f}')


def main(argc, *argv):
    if 'summary' in argv: summary(); return 0
    rows = []; rng = np.random.default_rng(0)
    for d in lib.VIDEO:
        rec = lib.records(d); P = lib.pack(d, 'dev'); Z = {}
        for i, r in enumerate(P):
            z = r.load(); hw = z['hw']; t = z['truth_uvz'].astype(float); gt = lnf(rec['moge2'][r['id'], 'U']['fov_gt'])
            own = {m: lnf(rec[m][r['id'], 'U']['fov'])-gt for m in ALL}; prior = np.mean([own[m] for m in lib.ENS])
            o = P[(i+len(P)//2) % len(P)].load()
            for m in AS:
                a = z[f'{m}_U'].astype(float); aK = z[f'{m}_K'].astype(float); h, w = a.shape
                vv, uu = np.meshgrid((np.arange(h)+.5)/h, (np.arange(w)+.5)/w, indexing='ij'); r2 = (uu-.5)**2+((vv-.5)*hw[0]/hw[1])**2
                k = np.isfinite(a) & (a > 0); med = np.median(a[k]); kk = k & np.isfinite(aK) & (aK > 0); cK = np.median((aK-a)[kk])
                near = np.percentile(a[k], 1); s = rng.permutation(np.flatnonzero(k & (a >= near)))[:1500]; ga, gr = a.ravel()[s], r2.ravel()[s]
                T = np.r_[np.linspace(-.9*near/med, 1, 250), np.linspace(1.02, 6, 60)]; L = ratio(ga, gr, np.r_[T*med, max(cK, -.9*near)]); LK = L[-1]; L = L[:-1]
                lo = int(np.argmin(L)); hi = lo+int(np.argmax(L[lo:])); mono = np.maximum.accumulate(L[lo:hi+1])      # increasing branch of ln f(c)
                cs = np.interp(GRID, mono, T[lo:hi+1])*med; reach = (GRID >= mono[0]) & (GRID <= mono[-1])
                refs = {'truth': None, 'self_trueK_5%noise': aK*np.exp(.05*rng.standard_normal(a.shape))}
                for b in ALL:
                    if b != m: refs[b] = z[f'{b}_U'].astype(float)
                for b in ['unidepth_v2', 'unik3d']: refs[b+'_trueK'] = z[b+'_K'].astype(float)
                ob = o['unidepth_v2_U'].astype(float); refs['unidepth_v2_wrong_image'] = ob if ob.shape == a.shape else None
                for name, b in refs.items():
                    if name == 'truth':
                        x = a[np.minimum((t[:, 1]*h).astype(int), h-1), np.minimum((t[:, 0]*w).astype(int), w-1)]; q = np.isfinite(x) & (x > 0) & (t[:, 2] > 0); u, v, x, y = t[q, 0], t[q, 1], x[q], t[q, 2]
                    elif b is None: continue
                    else: q = kk & np.isfinite(b) & (b > 0); u, v, x, y = uu[q], vv[q], a[q], b[q]
                    x, y = cells(u, v, x, y, hw)
                    if len(x) < 8: continue
                    J = np.where(reach & (x.min()+cs > 0), cost(x, y, cs), 1e6); e = {}
                    for sg in SIG:
                        i0 = int(np.argmin(J if sg == 0 else 48*J/(2*sg**2)+(GRID+own[m]-prior)**2/(2*TAU**2))); e[sg] = (own[m]+GRID[i0], GRID[i0]-LK, cs[i0])
                    j0, jK = cost(x, y, np.array([0., cK])); ea = lib.err(np.log(np.where(k, a, np.nan)), t); c = cs[int(np.argmin(J))]
                    with np.errstate(invalid='ignore', divide='ignore'): en = {sg: lib.err(np.log(np.where(k & (a+e[sg][2] > 0), a+e[sg][2], np.nan)), t) for sg in SIG}
                    rows.append(dict(d=d, family=r['family'], scene=r['scene'], id=r['id'], A=m, B=name, own=own[m], prior=prior, LK=float(LK), edge=bool(np.argmin(J) in (np.flatnonzero(J < 1e6)[[0, -1]])), spread=float(np.std(med/x)), j0=float(j0), jK=float(jK), jbest=float(J.min()),
                                     cf={str(g): float(x_[0]) for g, x_ in e.items()}, cal={str(g): float(x_[1]) for g, x_ in e.items()}, ea=ea, eK=lib.err(np.log(np.where(kk, aK, np.nan)), t), en={str(g): x_ for g, x_ in en.items()}))
    fams = sorted({r['family'] for r in rows}); rms = lambda v: float(np.sqrt(np.mean(np.square(v)))); out = {}

    def macro(S, f):                                       # mean over images in a scene, scenes in a family, families
        by = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in S: by[r['family']][r['scene']].append(f(r))
        return float(np.mean([np.mean([np.mean(v) for v in F.values()]) for F in by.values()]))
    for m in AS:
        for B in dict.fromkeys(r['B'] for r in rows if r['A'] == m):
            S = [r for r in rows if r['A'] == m and r['B'] == B]; n = math.ceil(.4*len(S)); G = sorted(S, key=lambda r: -r['spread'])[:n]
            Gf = [r for f in fams for F in [sorted([r for r in S if r['family'] == f], key=lambda r: -r['spread'])] for r in F[:math.ceil(.4*len(F))]]
            o = out[f'{m} | {B}'] = dict(images=len(S), shape_fit_at_grid_edge=float(np.mean([r['edge'] for r in S])))
            for nm, X in [('all', S), ('gate40', G), ('gate40_in_family', Gf)]:
                best = {}
                for kind in ['cf', 'cal']:
                    c = min((rms([r[kind][str(g)] for r in X]), g) for g in SIG[1:]); best[kind] = dict(shape_only=rms([r[kind]['0'] for r in X]), best_with_prior=c[0], sigma=c[1])
                o[nm] = dict(own=rms([r['own'] for r in X]), geomean=rms([r['prior'] for r in X]), **best)
            o['share_true_shift_fits_better_than_none'] = float(np.mean([r['jK'] < r['j0'] for r in S])); o['median_rel_spread'] = [float(np.median(np.sqrt([r[k] for r in S]))) for k in ['j0', 'jK', 'jbest']]
            best = min((macro(S, lambda r: abs(r['cf'][str(g)])), g) for g in SIG)
            o['step2_macro_abs_lnf'] = dict(own=macro(S, lambda r: abs(r['own'])), geomean=macro(S, lambda r: abs(r['prior'])), shape_only=macro(S, lambda r: abs(r['cf']['0'])), best=best[0], best_sigma=best[1])
            ok = [r for r in S if all(np.isfinite(v) for v in r['en'].values())]; b2 = min((macro(ok, lambda r: abs(r['en'][str(g)])), g) for g in SIG)
            o['step2_macro_abs_e'] = dict(images=len(ok), none=macro(ok, lambda r: abs(r['ea'])), true_focal=macro(ok, lambda r: abs(r['eK'])), prior_focal=macro(ok, lambda r: abs(r['en']['1000.0'])), shape_only=macro(ok, lambda r: abs(r['en']['0'])), best=b2[0], best_sigma=b2[1])
            f = lambda v: f'{v:.3f}'; g = o['gate40']; gi = o['gate40_in_family']; e = o['step2_macro_abs_e']; q = o['step2_macro_abs_lnf']
            print(f"{m[:6]} B={B:24s} n={len(S):4d} edge {o['shape_fit_at_grid_edge']:.2f} | gate40 own {f(g['own'])} geo {f(g['geomean'])} shape cf/cal {f(g['cf']['shape_only'])}/{f(g['cal']['shape_only'])} +prior {f(g['cf']['best_with_prior'])}(s={g['cf']['sigma']})/{f(g['cal']['best_with_prior'])}"
                  f" | in-fam shape {f(gi['cf']['shape_only'])}/{f(gi['cal']['shape_only'])} +prior {f(gi['cf']['best_with_prior'])}(s={gi['cf']['sigma']})/{f(gi['cal']['best_with_prior'])} own {f(gi['own'])} geo {f(gi['geomean'])}"
                  f" | true shift better {o['share_true_shift_fits_better_than_none']:.2f} spread {[round(x, 3) for x in o['median_rel_spread']]}"
                  f" | |lnf| own {f(q['own'])} geo {f(q['geomean'])} shape {f(q['shape_only'])} best {f(q['best'])}(s={q['best_sigma']}) | |e| none {f(e['none'])} true {f(e['true_focal'])} prior {f(e['prior_focal'])} shape {f(e['shape_only'])} best {f(e['best'])}(s={e['best_sigma']})", flush=True)
    json.dump(out, open(lib.SCRATCH/f'check_shift_crossing_{YORK}.json', 'w'), indent=1); json.dump(rows, open(lib.SCRATCH/f'check_shift_crossing_rows_{YORK}.json', 'w'))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
