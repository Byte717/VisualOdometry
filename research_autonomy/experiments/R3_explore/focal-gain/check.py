"""Second-agent check of focal-gain. Shares no code with test.py: per-image errors come from the full-resolution records, not the low-resolution maps.

usage: python check.py dev|judge      gains and fractions are always fitted on dev; `judge` logs each comparison with "check" in the note.
"""
import collections
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lib

ENS, MOGE, BENCH = lib.ENS, ['moge2', 'metricanything_pointmap', 'foundationgeo'], ['KITTI', 'DDAD', 'iBims-1', 'DIODE']
HALF = sys.argv[1] if len(sys.argv) > 1 else 'dev'
lt = lambda deg: np.log(np.tan(np.radians(deg)/2))


def show(idea, name, base, new, log=True):
    r = lib.judge(idea, base, new, 'check: '+name) if HALF == 'judge' and log else lib.compare(base, new); m = r['macro']
    print(f"{name:58s} {m['base']:.4f} > {m['new']:.4f}  {m['gain_pct']:5.1f}% [{m['ci'][0]:.1f}, {m['ci'][1]:.1f}]  "+' '.join(f"{f[:8]} {v['base']:.3f}>{v['new']:.3f}" for f, v in r['families'].items()))


def mean_abs(E):
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, v in E.items():
        by[k[0]][k[1]].append(abs(v))
    return np.mean([np.mean([np.mean(v) for v in S.values()]) for S in by.values()])


def pack_rows():
    out = []
    for d in lib.VIDEO:
        R = lib.records(d)
        for r in lib.pack(d, 'all'):
            i = r['id']; e = lambda reg: np.array([R[m][i, reg]['e_med'] for m in ENS]) if all((i, reg) in R[m] for m in ENS) else None
            out.append(dict(r=r, k=(r['family'], r['scene'], i), d=d, half=r['half'], x=np.array([lt(R[m][i, 'U']['fov_gt'])-lt(R[m][i, 'U']['fov']) for m in ENS]), U=e('U'), K=e('K'), S=e('S'),
                            xm={m: lt(R[m][i, 'U']['fov_gt'])-lt(R[m][i, 'U']['fov']) for m in MOGE}))
    return out


def gains(rows):
    """Per-model slope of e_U on ln(f_hat/f) by weighted least squares with family dummies, scenes equal within a family, families equal."""
    n, s = collections.Counter(r['k'][:2] for r in rows), collections.Counter(f for f, _ in {r['k'][:2] for r in rows}); fam = sorted(s)
    w = np.sqrt([1/n[r['k'][:2]]/s[r['k'][0]] for r in rows]); D = np.array([[r['k'][0] == f for f in fam] for r in rows], float)
    return np.array([np.linalg.lstsq(np.c_[[r['x'][j] for r in rows], D]*w[:, None], np.array([r['U'][j] for r in rows])*w, rcond=None)[0][0] for j in range(4)])


def camera3(P):
    print('\n== camera-3, member errors averaged from full-resolution records')
    dev, ev = [r for r in P if r['half'] == 'dev'], [r for r in P if r['half'] == HALF]; E = lambda f: {r['k']: float(f(r)) for r in ev}
    print('dev gains by source', {d: gains([r for r in dev if r['d'] == d]).round(2).tolist() for d in lib.VIDEO})
    for label, held in [('source out', lambda r: r['d']), ('family out', lambda r: r['k'][0])]:
        g = {h: gains([r for r in dev if held(r) != h]) for h in {held(r) for r in P}}; print(label, {h: v.round(2).tolist() for h, v in g.items()})
        base, one, rerun = E(lambda r: r['U'].mean()), E(lambda r: (r['U']-r['x']).mean()), E(lambda r: r['K'].mean())
        rule, cons = E(lambda r: (r['U']-g[held(r)]*r['x']).mean()), E(lambda r: (r['U']+g[held(r)]*(r['x'].mean()-r['x'])).mean())
        log = label == 'source out'
        show('camera-3', f'true f, gain rule vs frozen ({label})', base, rule, log); show('camera-3', f'true f, gain rule vs g=1 ({label})', one, rule, log); show('camera-3', f'true f, gain rule vs rerun ({label})', rerun, rule, log)
        show('camera-3', f'consensus f, gain rule vs frozen ({label})', base, cons, log)
    o = min((minimize(lambda g: mean_abs(E(lambda r: (r['U']-g*r['x']).mean())), s, method='Nelder-Mead', options=dict(maxiter=500)) for s in (np.ones(4), np.array([1.1, 1.2, .9, .9]), np.array([1.5, .5, 1., .8]))), key=lambda q: q.fun).x
    show('camera-3', f'cheat: 4 shared gains fitted on scored half {o.round(2)} vs g=1', one, E(lambda r: (r['U']-o*r['x']).mean()), False)


def driver5(P):
    print('\n== driver-5')
    U, K = ({k: np.mean([v[k] for v in V]) for k in V[0]} for V in ([lib.published(m) for m in ENS], [lib.published(m+'_withK') for m in ENS]))
    print('images', len(U), 'missing true-focal runs', len(set(U)-set(K)))
    def fit(rows):             # rows: {key: (e, change)}; scalar fraction, coarse-to-fine
        f = lambda a: mean_abs({k: e+a*c for k, (e, c) in rows.items()}); a = min(np.linspace(-.5, 2, 51), key=f); return min(np.linspace(a-.05, a+.05, 21), key=f)
    H = lib.half_map(); T = {k: (U[k], K[k]-U[k]) for k in U}; dev = {k: v for k, v in T.items() if H[k[:2]] == 'dev'}
    a = {s: fit({k: v for k, v in dev.items() if k[0] != s}) for s in {k[0] for k in U}}; print('fractions', {s: round(float(v), 3) for s, v in a.items()})
    ev = {k: v for k, v in T.items() if H[k[:2]] == HALF}; base, full, part = {k: v[0] for k, v in ev.items()}, {k: v[0]+v[1] for k, v in ev.items()}, {k: v[0]+a[k[0]]*v[1] for k, v in ev.items()}
    show('driver-5', 'benchmarks, true f: partial vs frozen', base, part); show('driver-5', 'benchmarks, true f: partial vs full', full, part)
    # the case the idea is really about: an imperfect focal (unfiltered SfM), where a damped step ought to help
    T = {r['k']: (r['U'].mean(), r['S'].mean()-r['U'].mean() if r['S'] is not None else 0.) for r in P}; src = {r['k']: r['d'] for r in P}; half = {r['k']: r['half'] for r in P}
    a = {d: fit({k: v for k, v in T.items() if half[k] == 'dev' and src[k] != d}) for d in lib.VIDEO}; print('fractions, SfM focal', {d: round(float(v), 3) for d, v in a.items()})
    ev = {k: v for k, v in T.items() if half[k] == HALF}; base, full, part = {k: v[0] for k, v in ev.items()}, {k: v[0]+v[1] for k, v in ev.items()}, {k: v[0]+a[src[k]]*v[1] for k, v in ev.items()}
    show('driver-5', 'pack, unfiltered SfM f: partial vs frozen', base, part); show('driver-5', 'pack, unfiltered SfM f: partial vs full', full, part, False)


# raw AbsRel of an image from its aligned AbsRel and its median log error, assuming Laplace-shaped log residuals
Q = (np.arange(400)+.5)/400; Z = np.where(Q < .5, np.log(2*Q), -np.log(2*(1-Q))); B = np.linspace(0, .95, 400); AL = np.array([np.mean(abs(np.exp(b*Z)-1)) for b in B])
approx = lambda al, e: np.mean(abs(np.exp(np.asarray(e)[:, None]+np.interp(al, AL, B)[:, None]*Z)-1), 1)


def architecture3(P):
    print('\n== architecture-3, pack raw AbsRel from the maps (own code), mean of 3 models, true f')
    V = collections.defaultdict(dict); chk = []
    for r in P:
        if r['half'] != HALF:
            continue
        z = r['r'].load(); uv, t = z['truth_uvz'], z['truth_uvz'][:, 2].astype(float); L = lambda m, g: lib.sample(z[f'{m}_{g}'].astype(float), uv)/t; rel = lambda q: float(np.nanmean(abs(q-1)))
        ok = np.ones(len(t), bool)
        if r['d'] == 'av2':
            c = lib.sample(lib.ensemble(z), uv)-np.log(t); ok = abs(c-np.nanmedian(c)) <= np.log(2)
        A = {m: (L(m, 'K')[ok], L(m, 'U')[ok]*np.exp(-r['xm'][m]), L(m, 'U')[ok]) for m in MOGE}
        V['shift'][r['k']], V['stretch'][r['k']] = (float(np.mean([rel(A[m][j]) for m in MOGE])) for j in (0, 1))
        for m in MOGE:
            al = [rel(q/np.nanmedian(q)) for q in A[m]]; chk.append([rel(A[m][0]), rel(A[m][1]), *approx([al[0], al[2]], [np.log(np.nanmedian(A[m][0])), np.log(np.nanmedian(A[m][1]))])])
    show('architecture-3', 'pack raw AbsRel: stretch vs shift', V['shift'], V['stretch'])
    c = np.array(chk).mean(0); print('approximation on pack: shift %.4f (true %.4f), stretch %.4f (true %.4f)' % (c[2], c[0], c[3], c[1]))

    print('\n== architecture-3 as written: MoGe-2 raw AbsRel on KITTI, DDAD, iBims, DIODE. APPROXIMATE, see CHECK.md')
    PU, PK, H = lib.published('moge2'), lib.published('moge2_withK'), lib.half_map(); R = {s: lib.records('bench/'+s)['moge2'] for s in {k[0] for k in PU}}
    k = sorted(PU); rec = [R[q[0]][q[2], 'U'] for q in k]; s = np.array([q[0] for q in k]); al, x = np.array([q['al'] for q in rec]), np.array([lt(q['fov_gt'])-lt(q['fov']) for q in rec])
    eU, eK = np.array([PU[q] for q in k]), np.array([PK[q] for q in k]); sets = sorted(map(str, set(s))); by = lambda v: {q: float(v[s == q].mean()) for q in sets}; avg = lambda d, S=sets: float(np.mean([d[q] for q in S]))
    # Aligned AbsRel of the shift solve is not served per image. Known aggregates (ideas_agents.json, architecture-2): KITTI .078, seven-set mean .0562. The rest is spread evenly over the other six sets.
    a = by(al); rest = (7*.0562-.078)/(sum(a.values())-a['KITTI']); mult = lambda d: np.array([d.get(q, 1.) for q in s]); even = {q: .078/a['KITTI'] if q == 'KITTI' else rest for q in sets}
    print('aligned AbsRel without focal', {q: round(v, 4) for q, v in a.items()}, 'mean %.4f; ratio on other sets %.3f' % (avg(a), rest))
    print('sanity: raw AbsRel of MoGe-2 without focal, approx %.4f, stored %.4f' % (avg(by(approx(al, eU))), avg(by(np.array([q['rel'] for q in rec])))))
    st = approx(al, eU-x); sh = approx(al*mult(even), eK); print('sanity: seven-set raw AbsRel of the shift solve, approx %.4f, committed R1/r10b_attack.json .1367; stretch approx %.4f' % (avg(by(sh)), avg(by(st))))
    extra = 7*.0562-.078-(sum(a.values())-a['KITTI'])
    for name, d in [('even spread', even), ('all the rest on DDAD', {'KITTI': even['KITTI'], 'DDAD': 1+extra/a['DDAD']}), ('all the rest outside the four sets', {'KITTI': even['KITTI'], **{q: 1+extra/3/a[q] for q in sets if q not in BENCH}}), ('no shape loss anywhere', {})]:
        A, C = by(approx(al*mult(d), eK)), by(st); no = [q for q in BENCH if q != 'KITTI']
        print(f'  all images, {name:36s} four sets {avg(A, BENCH):.4f} > {avg(C, BENCH):.4f} = {100*(1-avg(C, BENCH)/avg(A, BENCH)):.1f}%; without KITTI {100*(1-avg(C, no)/avg(A, no)):.1f}%; seven-set shift {avg(A):.4f}')
    use = [i for i, q in enumerate(k) if q[0] in BENCH and H[q[:2]] == HALF]; D = lambda v: {k[i]: float(v[i]) for i in use}
    show('architecture-3', 'APPROX bench raw AbsRel, even spread: stretch vs shift', D(sh), D(st)); show('architecture-3', 'bench MoGe-2 |e|: stretch vs shift', D(eK), D(eU-x))


def main(argc: int, *argv: str) -> int:
    P = pack_rows(); camera3(P); driver5(P); architecture3(P)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
