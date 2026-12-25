"""How the main test can end, both sets together: the odds before registration, for orientation only. The marks, the levelling and the verdict are those of the final x6_score.py; the "fresh" places are places of the exposed sets, drawn again.
usage: python x6_odds.py [runs=1000] [counts=slots.json] [trucks=75/55] [foot=104/29] [recordings=8,7,5,6x4,3x3,6x2,10x1] [fiord=trucks] [<tau trucks> <tau on foot> [<tau_place trucks> <tau_place on foot>]]
Without tau: .010, .015, .020 and .025, the same for both sets, total and place. The real values come from ruler_tau.json later.
Trucks: 75 places in 55 map cells (CELLS: scored places per 5 x 5 km cell, from the metadata), 2 photos each, from KITTI, DDAD and RELLIS-3D. On foot: 104 groups, 29 of them (drawn by chance) with quarter-size photos only and levelled as in section 7, up to 3 photos each, from NYUv2, ETH3D, iBims-1, DIODE, HAMMER, ZEDD and FIORD.
Counts: these numbers are only the built-in ones, from before the truth rules. counts= takes places, map cells, groups and quarter-size groups from the slots file of step 7. trucks= is places/cells, or the places of every cell as in 4,3,15x2,38x1 (15x2 = 15 cells of 2). foot= is groups/quarter-size groups. The first lines of the output say which counts were used.
FIORD is no truck set: 70 degree cuts from a fisheye camera at four spots of one campus, three indoors and a bridge. By camera and places it belongs on foot. Four spots are few, so everything is printed again with FIORD in neither kind. fiord=trucks gives the old program, for comparison.
Recordings: the 75 truck places come from 28 recordings (D107). For comparison only, whole recordings are drawn for the intervals instead of map cells; the plan draws map cells, and 28 units would be under its minimum of 30. The places themselves are drawn apart here, so likeness inside a recording is not in it.
Every exposed set stands in turn for the fresh one; chances are the average over the sets of a kind, and the two kinds are taken as independent. What it cannot see: how the fresh sets differ from the exposed ones, which places are lost (it only knows how many), a real gap between photo sizes, and the errors of the ruler itself.
Simulation error: one standard error from the number of runs. The spread between the exposed sets is much larger and is printed beside it."""
import concurrent.futures
import functools
import gzip
import json
import os
import sys

import numpy as np

import x6_score as score

ERRORS = f'{score.ROOT}/experiments/X6_claim1/odds_exposed_errors.json.gz'      # set -> e: models x photos (the two MoGe models first, then the two Uni models), place: number of each photo's place
CELLS = [4, 3]+[2]*15+[1]*38
RECORDINGS = '8,7,5,6x4,3x3,6x2,10x1'           # places per recording, D107
ROAD, WALK = ('KITTI', 'DDAD', 'RELLIS-3D'), ('NYUv2', 'ETH3D', 'iBims-1', 'DIODE', 'HAMMER', 'ZEDD')      # exposed sets of each kind; FIORD: see above
ENDS = ('pass', 'M1 and M2 hold, half 1 not refuted, no pass', 'only M3 holds', 'anything else')      # the rows of section 8 for one set; a refuted half is counted beside them
SEED = 20261223


def redraw(g, e, p, n, q):
    """n places of an exposed set, drawn with replacement, up to q photos of each -> place means of the five models."""
    I = [np.flatnonzero(p == j) for j in range(p.max()+1)]; I = [i for i in I if len(i)]; return np.array([e[:, g.choice(I[j], min(q, len(I[j])), replace=False)].mean(1) for j in g.integers(len(I), size=n)])


def end(X, D, small, tau):
    """Row of section 8 and refuted or not, by the functions of the scoring script."""
    v = score.verdict(score.stats(X[:, :2].mean(1), X[:, 2:4].mean(1), score.draws(D, SEED), tau, small)); m = v['marks_held']; return 0 if v['verdict'] == 'pass' else 1 if {'M1', 'M2'} <= set(m) and 1 not in v['refuted_halves'] else 2 if m == ['M3'] else 3, bool(v['refuted_halves'])


def sizes(text):
    """Places per draw unit from '4,3,15x2,38x1' or from '75/55' (places/units). Two numbers do not say which units are large: the built-in cells if they fit, else as even as possible."""
    if '/' in text:
        p, u = map(int, text.split('/')); score.need(0 < u <= p, f'{text}: places/units'); return CELLS if (p, u) == (sum(CELLS), len(CELLS)) else [p//u+1]*(p % u)+[p//u]*(u-p % u)
    L = [int(k) for x in text.split(',') for n, k in [('1x'+x).split('x')[-2:]] for _ in range(int(n))]; score.need(L and min(L) > 0, f'{text}: places per unit'); return L


def runs(job, taus, kinds):
    """One exposed set, some of the runs: runs x taus x (row, refuted). The same draw of places serves every tau. kinds: places per draw unit, quarter-size groups, photos per place."""
    kind, s, R = job; units, quarter, q = kinds[kind]; D = np.repeat(np.arange(len(units)), units); O = []
    with gzip.open(ERRORS, 'rt') as f:
        Z = json.load(f)['sets'][s]; e, p = np.array(Z['e']), np.array(Z['place'])
    for r in R:
        g = np.random.default_rng([SEED, r, *map(ord, s)]); X = redraw(g, e, p, len(D), q); small = np.zeros(len(D), bool); small[g.choice(len(D), quarter, replace=False)] = True; O.append([end(X, D, small if quarter else None, t['foot' if kind == 'foot' else 'trucks']) for t in taus])
    return O


def tell(Z, view, taus, n):
    """Prints the odds of one view: kind -> (which results of Z, exposed sets)."""
    A = {k: np.stack([Z[key, s] for s in S]) for k, (key, S) in view.items()}; f = lambda m, s: f'{m:.2f} (+-{s:.3f})'      # A: exposed set x run x tau x (row, refuted)
    for i, t in enumerate(taus):
        P, V = {}, {}; print('\n'+' | '.join(f"tau {k}: total {x['tau_total']:.4f}, place {x['tau_place']:.4f}" for k, x in t.items()))
        for k, (_, S) in view.items():
            end_, ref = A[k][:, :, i, 0], A[k][:, :, i, 1] == 1; W = {'holds': (end_ == 0) & ~ref, 'refuted': ref, 'open': (end_ != 0) & ~ref, **{f'{ENDS[j]}, not refuted': (end_ == j) & ~ref for j in (1, 2, 3)}, 'M1 and M2 hold, half 1 not refuted, but c refuted': (end_ == 1) & ref, 'only M3 holds, and refuted': (end_ == 2) & ref, 'holds all marks and refuted': (end_ == 0) & ref}
            P[k] = {a: w.mean() for a, w in W.items()}; V[k] = {a: sum(w[j].var()/n for j in range(len(S)))/len(S)**2 for a, w in W.items()}; print(f'  {k}: '+', '.join(f'{a} {f(P[k][a], V[k][a]**.5)}' for a in ('holds', 'refuted', 'open'))); print('    by exposed set, holds / refuted:', ', '.join(f"{s} {W['holds'][j].mean():.2f} / {W['refuted'][j].mean():.2f}" for j, s in enumerate(S))); print('    rows of section 8:', '; '.join(f'{a} {f(P[k][a], V[k][a]**.5)}' for a in list(W)[3:]))
        (p, q), (v, w) = (P['trucks'], P['foot']), (V['trucks'], V['foot']); both = lambda a, b: (p[a]*q[b], v[a]*q[b]**2+w[b]*p[a]**2)

        def say(name, *ab):                    # disjoint pairs (trucks, foot); the error of a sum of products, both kinds independent
            m = sum(both(*x)[0] for x in ab); C = {}; [C.setdefault(('t', a), []).append(q[b]) or C.setdefault(('f', b), []).append(p[a]) for a, b in ab]; s = sum(sum(c)**2*(v if k == 't' else w)[a] for (k, a), c in C.items())**.5; print(f'  {name:58s} {f(m, s)}')
        H, O, R = 'holds', 'open', 'refuted'; say('both sets hold (PASS)', (H, H)); say('exactly one holds', (H, O), (H, R), (O, H), (R, H)); say('    one holds, the other is open', (H, O), (O, H)); say('    one holds, the other is refuted', (H, R), (R, H)); say('none holds', (O, O), (O, R), (R, O), (R, R)); say('    none holds, none refuted', (O, O)); say('    none holds, at least one refuted', (O, R), (R, O), (R, R)); say('at least one refuted (REFUTED)', (R, H), (R, O), (R, R), (H, R), (O, R))


def main(argc: int, *argv: str) -> int:
    o = dict(x.split('=') for x in argv[1:] if '=' in x); T = [float(x) for x in argv[1:] if '=' not in x]; score.need(set(o) <= {'runs', 'counts', 'trucks', 'foot', 'recordings', 'fiord'} and o.get('fiord', 'trucks') == 'trucks' and len(T) in (0, 2, 4) and int(o.get('runs', 9)) > 1, 'see the usage lines at the top of this file'); n = int(o.get('runs', 1000))
    pair = lambda a, b, c, d: dict(trucks=dict(tau_total=a, tau_place=c), foot=dict(tau_total=b, tau_place=d)); taus = [pair(*(T if len(T) == 4 else T*2))] if T else [pair(*[t]*4) for t in (.010, .015, .020, .025)]
    given = {}
    if 'counts' in o:
        x = json.load(open(o['counts']))['sets']; c, w = x['TruckScenes'], x['Wanderland']; given = dict(trucks=f"{c['places']}/{c['draw_units']}", foot=f"{w['places']}/{w['quarter_groups']}")
    source = {k: 'command line' if k in o else o['counts'] if given else 'BUILT IN, from before the truth rules' for k in ('trucks', 'foot')}
    cells = sizes(o.get('trucks', given.get('trucks', '75/55'))); foot = tuple(map(int, o.get('foot', given.get('foot', '104/29')).split('/'))); drives = sizes(o.get('recordings', RECORDINGS)); old, whole = 'fiord' in o, sum(drives) == sum(cells)
    score.need(len(foot) == 2 and 0 <= foot[1] <= foot[0] > 0, 'foot=groups/quarter-size groups'); score.need(not given or given == dict(trucks=f'{sum(cells)}/{len(cells)}', foot='%d/%d' % foot), 'the counts on the command line are not those of the file'); score.need(whole or 'recordings' not in o, 'recordings= has another number of places than the trucks'); assert score.MODELS[:4] == score.MARKED and (len(CELLS), sum(CELLS)) == (55, 75)
    kinds = {'trucks': (cells, 0, 2), 'foot': ([1]*foot[0], foot[1], 3), 'recordings': (drives, 0, 2)}; both = dict(trucks=('trucks', ROAD), foot=('foot', WALK+('FIORD',)))      # places per draw unit, quarter-size groups, photos per place
    views = [('', dict(trucks=('trucks', ROAD+('FIORD',)), foot=('foot', WALK)))] if old else [('FIORD ON FOOT', both), ('FIORD IN NEITHER KIND', dict(both, foot=('foot', WALK)))]+[(f'FOR COMPARISON ONLY: {len(drives)} whole recordings drawn on trucks instead of {len(cells)} map cells, FIORD on foot', dict(both, trucks=('recordings', ROAD)))]*whole
    J = [(k, s, range(i, min(i+10, n))) for k, s in dict.fromkeys((k, s) for _, v in views for k, S in v.values() for s in S) for i in range(0, n, 10)]
    with concurrent.futures.ProcessPoolExecutor(int(os.environ.get('X6_JOBS', min(32, os.cpu_count())))) as x:
        L = list(x.map(functools.partial(runs, taus=taus, kinds=kinds), J))
    Z = {}; [Z.setdefault(j[:2], []).extend(l) for j, l in zip(J, L)]; Z = {k: np.array(v) for k, v in Z.items()}
    if not old or (cells, foot) != (CELLS, (104, 29)):
        print(f"Trucks: {sum(cells)} places in {len(cells)} map cells ({', '.join(f'{cells.count(k)}x{k}' for k in sorted(set(cells), reverse=True))}). Counts: {source['trucks']}"); print(f"On foot: {foot[0]} groups, {foot[1]} of them with quarter-size photos only. Counts: {source['foot']}")
        for s, k in (('TruckScenes', len(cells)), ('Wanderland', foot[0])):
            k < score.LEAST[s] and print(f'UNDER THE MINIMUM: {s} has {k} draw units and needs {score.LEAST[s]}. The plan allows no run, so the odds below mean nothing')
        whole or print(f'Whole recordings: left out, the built-in sizes are for {sum(drives)} places. Give recordings=')
    print(f'{n} runs per exposed set, {score.DRAWS} draws each, seed {SEED}. In brackets: one standard error of the simulation')
    for name, v in views:
        name and print(f"\n{'='*20} {name}"); tell(Z, v, taus, n)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
