"""The arithmetic of the gate for the one repair trial (page: gate.md). Made-up numbers and committed lists only: no photo, laser file, pose, mask, truth or cells file is opened, no model is run.
usage: python gate.py tau [worlds]      how often tau_total <= .025 comes out, by the plan's own two bounds, under the readings of condition 3
       python gate.py false [runs]      claims that are just false: how often they hold under each reading, with one truth, with both, and with every truth in between
       python gate.py own [runs]        exposed sets redrawn: odds that a set holds all marks when the makers' truth carries its own tau
       python gate.py readers           photos and allowed "wrong" answers
       python gate.py lists             ruler and scored groups per lens set, trucks per recording
tau, false and own use code/x6_tau.py and code/x6_score.py unchanged. Seeds are fixed. All sizes are ln depth."""
import collections
import concurrent.futures
import csv
import functools
import gzip
import json
import os

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(v, '1')
import sys

import numpy as np
from scipy.stats import binom, chi2, norm

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(HERE, '../../../code'); G = os.path.join(HERE, '../groups'); sys.path.insert(0, CODE)
LIMIT, JOBS = .025, int(os.environ.get('JOBS', 4))
# sets: number of ruler places; shares of a2, b2, c2 in the rest (measured on the open scenes after a repair); size of the repair per place: mean, spread; its uncertainty
SETS = {'foot': dict(n=31, split=(.64, .36), size=(.027, .015), sure=.007), 'trucks': dict(n=26, split=(.49, .33, .18), size=(.0155, .004), sure=.004)}
RESTS = (.006, .009, .012, .015, .018, .021)


# ---- the plan's bounds
@functools.lru_cache(None)
def redraws(n):
    return np.vstack([np.ones(n), np.random.default_rng(0).multinomial(n, np.full(n, 1/n), 2000)])


def bound(A):
    """tau_total and tau_place of x6_tau.py for one value per place, no gaps. A = places x parts, the first part is (a). Checked against x6_tau.tau in same()."""
    n = len(A); W = redraws(n); m, q = W @ A/n, W @ (A*A)/n; s = q-m*m; s[:, 0] = q[:, 0]; V = np.sqrt(np.stack([q.sum(1), s.sum(1)])); v = V[:, 0]
    return np.maximum(v*v/np.quantile(V[:, 1:], .05, axis=1)*n/(n-1), v*np.sqrt(n/chi2.ppf(.05, [n, n-1])))


def same():
    import x6_tau
    g = np.random.default_rng(5); d = max(abs(bound(A)-x6_tau.tau(A, np.arange(n))['tau']).max() for n in (26, 31) for k in (2, 3, 4) for A in [g.normal(.005, .01, (n, k)) for _ in range(10)]); assert d < 1e-12, d; return d


def rest(g, kind, R):
    """(a), (b) and trucks (c) per place with root mean square R together. (a) is a size, uneven from place to place; (b) and (c) have both signs."""
    s = SETS[kind]; n = s['n']; a = g.lognormal(-.2231435513, .4723807271, n)          # root mean square 1, spread half of the mean
    return np.column_stack([R*np.sqrt(s['split'][0])*a]+[R*np.sqrt(w)*g.standard_normal(n) for w in s['split'][1:]])


def repair(g, kind, share, size=None):
    """Size of the repair per place; exactly this share of the places has the fault."""
    n = SETS[kind]['n']; m, q = size or SETS[kind]['size']; k = np.zeros(n, bool); k[g.permutation(n)[:round(share*n)]] = True; return k*g.normal(m, q, n)


def world(x):
    kind, R, how, share, size, N = x; g = np.random.default_rng([7, len(kind), int(1e4*R), int(100*share), len(how), int(1e4*(size or (0,))[0])]); O = []
    for _ in range(N):
        A = rest(g, kind, R); d = repair(g, kind, share, size)
        if how == 'full': A = np.column_stack([A, d])
        if how == 'unsure': A = np.column_stack([A, g.normal(0, SETS[kind]['sure'], len(A))*(d != 0)])
        if how == 'filed': A[:, 1] += d                    # the makers' truth: part (b) finds the whole fault
        if how == 'some': k = d != 0; A[:, 1] += d; A = np.column_stack([A, ~k*g.normal(0, SETS[kind]['sure'], len(A))])      # these places stay unrepaired, the others carry the uncertainty
        O.append(bound(A))
    return np.array(O)


def part_tau(N):
    print('largest difference to x6_tau.tau:', same()); S = (0, .25, .5, .75, 1)
    with concurrent.futures.ProcessPoolExecutor(JOBS) as ex:
        for kind in SETS:
            print(f"\n{kind}: n = {SETS[kind]['n']}, repair per place {SETS[kind]['size']}, rms {np.hypot(*SETS[kind]['size']):.4f}, its uncertainty {SETS[kind]['sure']}; share of {N} worlds with tau_total <= {LIMIT} (median tau_total / tau_place)")
            for how in ('full', 'unsure', 'filed'):
                J = [(kind, R, how, s, None, N) for R in RESTS for s in S]; Z = list(ex.map(world, J)); print({'full': 'size of the repair added as a part of its own', 'unsure': 'only the uncertainty added', 'filed': "the makers' truth, its fault read by part (b)"}[how]); print('  rest | share of places with the fault: '+' | '.join(f'{s:.0%}' for s in S))
                for i, R in enumerate(RESTS):
                    print(f'  {R:.3f} | '+' | '.join(f'{(z[:, 0] <= LIMIT).mean():.2f} ({np.median(z[:, 0]):.3f}/{np.median(z[:, 1]):.3f})' for z in Z[i*len(S):(i+1)*len(S)]))
            print('  full size, fault everywhere, other sizes (mean, spread a third of it): share allowed'); M = (.008, .010, .012, .015, .020, .025, .030, .036); print('  rest | '+' | '.join(f'{m:.3f}' for m in M))
            Z = list(ex.map(world, [(kind, R, 'full', 1, (m, m/3), N) for R in RESTS for m in M])); [print(f'  {R:.3f} | '+' | '.join(f'{(z[:, 0] <= LIMIT).mean():.2f}' for z in Z[i*len(M):(i+1)*len(M)])) for i, R in enumerate(RESTS)]
        print('\non foot, condition 2: 1, 3 or 6 of the 31 ruler groups stay unrepaired and part (b) reads their fault; the others carry only the uncertainty. rest | share allowed (median tau_total)'); Z = list(ex.map(world, [('foot', R, 'some', k/31, None, N) for R in RESTS for k in (1, 3, 6)])); [print(f'  {R:.3f} | '+' | '.join(f'{(z[:, 0] <= LIMIT).mean():.2f} ({np.median(z[:, 0]):.3f})' for z in Z[3*i:3*i+3])) for i, R in enumerate(RESTS)]
    for kind, s in SETS.items():
        n = s['n']; f = np.sqrt(n/chi2.ppf(.05, n)); print(f'{kind}: bell bound {f:.3f} x value, so the value may be at most {LIMIT/f:.4f}; with the size of the repair ({np.hypot(*s["size"]):.4f}) left for the rest: {np.sqrt(max((LIMIT/f)**2-np.hypot(*s["size"])**2, 0)):.4f}')


# ---- claims that are just false
def edges():
    """Lines at the edge, as in fair.py of the fairness review: H1: c_place .15, averages 0. H2: c_place .5, averages of opposite sign so that c = .15."""
    W = {}
    for sd in (.06, .10):
        W['H1', sd] = (.15, 0, 0, sd); r = -.05/.13
        for k, sign in (('H2+', 1), ('H2-', -1)):
            lo, hi = 0, 1
            for _ in range(60):
                m = (lo+hi)/2; lo, hi = (m, hi) if (.5*sd**2+r*m*m)/(sd**2+m*m*(1+r*r)/2) > .15 else (lo, m)
            W[k, sd] = (.5, sign*lo, sign*r*lo, sd)
    return W


# case -> true fault = u*(size of the repair) + scatter v; seen: does part (b) read the difference between fault and repair, or does it share the repair's blind spot (then it reads the size of the repair at the makers' truth and nothing at the repaired one)
CASES = {'right repair': (1, 0, 1), 'a third left in, unseen': (1.5, 0, 0), 'half left in, unseen': (2, 0, 0), 'half left in, seen by (b)': (2, 0, 1), 'no fault, repair invented': (0, 0, 0), 'repair twice too large, unseen': (.5, 0, 0), 'right on average, .015 scatter unseen': (1, .015, 0)}
READ = ('full', 'unsure', 'none')


def edge(x):
    import x6_odds as O, x6_score as S
    kind, w, case, r, R = x; cp, A, B, sd = edges()[w]; u, v, seen = CASES[case]; g = np.random.default_rng([13, r, len(kind), *map(ord, w[0]), int(100*w[1]), *map(ord, case[:9])]); s = SETS[kind]; foot = kind == 'foot'
    D = np.arange(104) if foot else np.repeat(np.arange(len(O.CELLS)), O.CELLS); n = len(D); m, q = s['size']; small = None
    if foot: small = np.zeros(n, bool); small[g.choice(n, 29, replace=False)] = True
    X = sd*(np.sqrt(cp)*g.standard_normal((n, 1))+np.sqrt(1-cp)*g.standard_normal((n, 2)))+[A, B]; d = g.normal(m, q, n); F = u*d+v*g.standard_normal(n); sign = 1 if foot else -1; e0, e1 = X+sign*F[:, None], X+sign*(F-d)[:, None]      # on foot the filed truth is too near, on trucks too far
    a = rest(g, kind, R); dr = g.normal(m, q, s['n']); Fr = u*dr+v*g.standard_normal(s['n']); a1, a0 = a.copy(), a.copy(); a0[:, 1] += dr+seen*(Fr-dr); a1[:, 1] += seen*(Fr-dr); W = S.draws(D, r, 1000); O_ = []
    own = bound(a0); hold = lambda e, t: S.verdict(S.stats(e[:, 0], e[:, 1], W, dict(tau_total=t[0], tau_place=t[1]), small))['verdict'] == 'pass'
    for how in READ:
        t = bound(np.column_stack([a1]+([dr] if how == 'full' else [g.normal(0, s['sure'], s['n'])] if how == 'unsure' else []))); go = t[0] <= LIMIT
        one = go and hold(e1, t); both = one and hold(e0, t); mid = both and all(hold(e0+k*(e1-e0), t) for k in (.2, .4, .6, .8)); O_ += [go, one, both, mid, one and hold(e0, own)]
    return x[:3], O_+[own[0] <= LIMIT]


def part_false(N, R=.012):
    J = [(k, w, c, r, R) for k in SETS for w in edges() for c in CASES for r in range(N)]
    with concurrent.futures.ProcessPoolExecutor(JOBS) as ex:
        Z = collections.defaultdict(list); [Z[k].append(o) for k, o in ex.map(edge, J, chunksize=20)]
    print(f'claims at the edge (c or c_place = .15), rest {R}, {N} runs per world. Per reading: run allowed | false hold with the repaired truth alone / both truths / and every fifth of the way between / makers\' truth with its own tau. Largest of the worlds; false holds are shares of all runs')
    for kind in SETS:
        for how, i in zip(READ, range(0, 15, 5)):
            print(f'{kind}, reading "{how}"')
            for c in CASES:
                M = {w: np.mean(Z[kind, w, c], 0) for w in edges()}; f = lambda ws: ' / '.join(f'{max(M[w][i+j] for w in ws):.3f}' for j in range(1, 5)); print(f"  {c:40s} {np.mean([M[w][i] for w in M]):.2f} | half 2 false: {f([w for w in M if w[0] != 'H1'])} | half 1 false: {f([w for w in M if w[0] == 'H1'])}")
    print("makers' truth, own tau <= .025:", {(k, c): round(float(np.mean([np.mean(Z[k, w, c], 0)[-1] for w in edges()])), 2) for k in SETS for c in CASES})
    print('valley: c at a common push t is 1 - D2/(2V(t)), V a parabola. Largest c that a gap between two tested pushes can hide, (1-c)(gap/2)^2/V, for c = .15:'); [print(f'  rms of the lines {np.sqrt(V):.3f}: '+', '.join(f'gap {x:.3f} -> {.85*(x/2)**2/V:.3f}' for x in (.01, .02, .03, .04))) for V in (.06**2, .10**2)]


# ---- exposed sets: what the makers' truth costs with its own tau
def redrawn(x):
    import x6_odds as O, x6_score as S
    kind, s, r, taus = x; foot = kind == 'foot'
    with gzip.open(O.ERRORS, 'rt') as f:
        z = json.load(f)['sets'][s]
    e, p = np.array(z['e']), np.array(z['place']); D = np.arange(104) if foot else np.repeat(np.arange(len(O.CELLS)), O.CELLS); g = np.random.default_rng([O.SEED, r, *map(ord, s)]); X = O.redraw(g, e, p, len(D), 3 if foot else 2); a, b = X[:, :2].mean(1), X[:, 2:4].mean(1); small = None; W = S.draws(D, O.SEED, 1000)
    if foot: small = np.zeros(len(D), bool); small[g.choice(len(D), 29, replace=False)] = True
    m, q = SETS[kind]['size']; F = (1 if foot else -1)*g.normal(m, q, len(D)); h = lambda u, t: S.verdict(S.stats(a+u, b+u, W, dict(tau_total=t[0], tau_place=t[1]), small))['verdict'] == 'pass'; one = h(0, taus[0]); return s, [one]+[one and h(F, t) for t in taus]


def part_own(N):
    import x6_odds as O
    for kind, sets, taus in (('foot', O.WALK+('FIORD',), [(.018, .018), (.040, .025)]), ('trucks', O.ROAD, [(.018, .018), (.026, .018)])):
        with concurrent.futures.ProcessPoolExecutor(JOBS) as ex:
            Z = collections.defaultdict(list); [Z[s].append(o) for s, o in ex.map(redrawn, [(kind, s, r, taus) for s in sets for r in range(N)], chunksize=10)]
        print(f"{kind}: holds all marks with the repaired (right) truth at tau {taus[0]} | and with the makers' truth at the same tau | and with the makers' truth at its own tau {taus[1]}"); [print(f'  {s:9s} '+' '.join(f'{x:.2f}' for x in np.mean(Z[s], 0))) for s in sets]; print('  mean      '+' '.join(f'{x:.2f}' for x in np.mean([np.mean(Z[s], 0) for s in sets], 0)))


# ---- readers
def rule(p1, p2, most=60):
    """Fewest independent scenes n, and allowed 'wrong' ones k, so that a right repair passes in 90% and a fault left in in 5%."""
    for n in range(1, most+1):
        k = int(binom.ppf(.9, n, p1))
        if binom.cdf(k, n, p2) <= .05: return n, k


def crowd(p, rho, scenes, photos, g, N=20000):
    """'Wrong' answers per photo, photos of a scene alike by rho (bell-shaped background)."""
    z = np.sqrt(rho)*g.standard_normal((N, scenes, 1))+np.sqrt(1-rho)*g.standard_normal((N, scenes, photos)); return (z < norm.ppf(p)).sum((1, 2))


def part_readers():
    P1, P2 = (.02, .05, .10, .20, .33), (.95, .90, .80, .60, .50, .30); print("fewest scenes, allowed 'wrong' scenes. Rows: chance that a rightly repaired scene is called wrong. Columns: that a scene with the fault left in is"); print('      '+' '.join(f'{p:>7.2f}' for p in P2))
    for a in P1: print(f'  {a:.2f} '+' '.join(f'{"%d, %d" % rule(a, b) if a < b and rule(a, b) else "over 60":>7s}' for b in P2))
    g = np.random.default_rng(3); print("photos: 8 scenes x 3 on foot, 6 recordings x 2 on trucks. Largest allowed number k with 'fault left in' passing in at most 5%; then the chance that a right repair passes")
    for name, s, f in (('foot', 8, 3), ('trucks', 6, 2)):
        for rho in (0, .5, .9):
            for p2 in (.9, .7, .5):
                x = crowd(p2, rho, s, f, g); k = max([k for k in range(s*f+1) if (x <= k).mean() <= .05], default=-1); print(f'  {name} likeness {rho} fault called wrong {p2}: k = {k:2d} of {s*f}; right repair passes at false-wrong .02 .05 .10 .20 .33: '+' '.join(f'{(crowd(p, rho, s, f, g) <= k).mean():.2f}' for p in (.02, .05, .10, .20, .33)))
    print('every scanner by itself: n scenes each, k may be wrong, 7 scanners must all pass; false wrong .10, fault called wrong .90: '+'; '.join(f'n {n}, k {k}: right repair {binom.cdf(k, n, .1)**7:.2f}, one bad scanner passes {binom.cdf(k, n, .9):.3f}' for n, k in ((1, 0), (2, 0), (3, 1), (5, 2))))
    print('dry run: 14 of 14 answers wrong on photos with the fault (3 scenes), 0 of 4 on the scene called right; 95% bounds, scenes as units: fault called wrong at least', round(.05**(1/3), 2), ', false wrong at most', .95)
    print('one lens set or a share of the scenes still bad, nobody wrong among n good scenes: share that can stay hidden (95%):', {n: round(1-.05**(1/n), 2) for n in (6, 8, 12, 14, 20, 26, 31)})


# ---- lists
def part_lists():
    J = lambda f: json.load(open(f'{G}/{f}')); W = J('wanderland_scored166.json'); R = [r for r in csv.DictReader(open(f'{G}/ruler_places.csv')) if r['use'] == 'bound']; F = [r for r in R if r['set'] == 'wanderland']; scored, ruler = collections.defaultdict(set), collections.defaultdict(set); [scored[w['lens']].add(w['group60']) for w in W]; [ruler[float(r['lens'])].add(r['place']) for r in F]
    print('lens set | scored scenes, groups | ruler scenes, groups | other ruler groups for the shift of a ruler group')
    for l in sorted(scored): print(f"  {l} | {sum(w['lens'] == l for w in W)}, {len(scored[l])} | {sum(float(r['lens']) == l for r in F)}, {len(ruler[l])} | {max(len(ruler[l])-1, 0)}")
    all_ = {w['group60'] for w in W}
    for name, need in (('two ruler groups needed', 2), ('two, after one trial scene (one group) per lens set is used up', 3), ('three', 3)):
        ok = {l for l in ruler if len(ruler[l]) >= need}; bad = [w for w in W if w['lens'] not in ok]; whole = {x for x in all_ if all(w['lens'] in ok for w in W if w['group60'] == x)}; some = {w['group60'] for w in W if w['lens'] in ok}
        print(f'  {name}: lens sets repaired {len(ok)}; scored groups wholly repaired {len(whole)}, partly {len(some-whole)}, not at all {len(all_-some)}; scored scenes not repaired {len(bad)}; ruler groups in lens sets without repair {len({r["place"] for r in F if float(r["lens"]) not in ok})}')
    print('  ruler groups in all:', len({r['place'] for r in F}), '; left if one trial group per lens set is taken out:', len({r['place'] for r in F})-sum(map(bool, ruler.values())))
    T = [t for t in J('truck_scored.json') if t['area'] != 'highway']; rec = lambda s: s.rsplit('-', 1)[0]; cell = lambda t: tuple(int(v//5000) for v in t['xyz'][:2]); K = [r for r in R if r['set'] == 'trucks']; inn = {rec(r['scene']) for r in K}; A = [t for t in T if rec(t['scene']) in inn]; n = lambda L: f"{len(L)} places, {len({cell(t) for t in L})} map cells, {len({rec(t['scene']) for t in L})} recordings"
    print('trucks scored:', n(T), '| in a recording with a ruler scene:', n(A), '| without:', n([t for t in T if t not in A])); at = collections.defaultdict(set); [at[r['place']].add(rec(r['scene'])) for r in K]; print(f'trucks ruler: {len(K)} scenes, {len(at)} places, {len(inn)} recordings; places with one scene only: {sum(sum(r["place"] == p for r in K) == 1 for p in at)}; places with more than one recording: {sum(len(v) > 1 for v in at.values())}')


def main(argc: int, *argv: str) -> int:
    k = argv[1] if argc > 1 else ''; N = int(argv[2]) if argc > 2 else {'tau': 1000, 'false': 200, 'own': 100}.get(k)
    if k not in ('tau', 'false', 'own', 'readers', 'lists'):
        print(__doc__); return 2
    {'tau': part_tau, 'false': part_false, 'own': part_own}[k](N) if N else {'readers': part_readers, 'lists': part_lists}[k](); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
