"""Three counts asked for by the review of 2026-12-24 (D139). Exposed photos, stored per-photo errors only; no model is run, no depth and no photo is opened. After the fact: no marks; a gain is "shown" if its 95% interval lies above 0.
usage: python code/x12/last_checks.py A|B|C            each part under a minute or two, prints to the screen, writes nothing
A. diode_width.py again with shares that fit together: MoGe-2 is one of the five models of the average, so the share of the average = (share of MoGe-2 + 4 x mean share of the four others)/5. Ten times 10,000 draws put together, because the lower end moves by about .6 between seeds.
B. One set left out at a time, for the gains of the abstract and of S2 that rest on all seven benchmarks.
C. DIODE with its 6 scenes as places instead of its 20 scans: which verdicts over MoGe-2, over MoGe-2 plus the constant (camera unknown) and over MoGe-2 (true camera) change?"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e28_without_diode as D
import e28_without_diode_2 as D2

FULL = float(np.log(1336.3/1321.38)); A = np.abs
verdict = lambda q: 'above 0' if q[1] > 0 else 'below 0' if q[2] < 0 else 'holds 0'


def part_a(E, ds, pl, own):
    d = (ds == 'DIODE')*FULL; K = lambda m: E[m+'_withK']; base = K(D.M2); five = np.mean([K(m) for m in D.FIVE], 0); S = np.linspace(0, 1, 5); n = len(S); cells = [(a, b) for a in S for b in S]; draws, one, first, low = {c: [] for c in cells}, {}, D.SEED, []
    X = np.stack([A(base+a*d) for a in S]+[A(five+(a+4*b)/5*d) for a, b in cells], 1)
    for seed in range(first, first+10):         # ten times 10,000 draws, put together
        D.SEED = seed; m = D.mean(D.means(X, ds, own, True), D.SEVEN)
        for q, (a, b) in enumerate(cells): g = 100*(1-m[:, n+q]/m[:, q//n]); one[a, b] = g[0]; draws[a, b].append(g[1:]); low.append(np.percentile(g[1:], 2.5))
    D.SEED = first; g = {c: (one[c], *np.percentile(np.concatenate(v), [2.5, 97.5])) for c, v in draws.items()}
    print('A. average of five over MoGe-2, true camera, counting F, ten seeds of 10,000 draws put together. Rows: share of MoGe-2; columns: mean share of the four others (0 .25 .5 .75 1)')
    for a in S: print(f'{a:.2f} | '+' | '.join(D.t(g[a, b], 2) for b in S))
    print(f'as stored {D.t(g[0, 0], 2)}; gain {min(q[0] for q in g.values()):.2f} to {max(q[0] for q in g.values()):.2f}; lower end {min(q[1] for q in g.values()):.2f} to {max(q[1] for q in g.values()):.2f}; lower end in single seeds of 10,000 draws {min(low):.2f} to {max(low):.2f}')


def part_b(E, ds, pl, own):
    K = lambda m: E[m+'_withK']; five = lambda f: np.mean([f(m) for m in D.FIVE], 0); U = lambda m: E[m]; sets = [D.SEVEN]+[[s for s in D.SEVEN if s != o] for o in D.SEVEN]; names = ['all seven']+['without '+s for s in D.SEVEN]
    F = D.means(np.stack([A(U(D.M2)), A(five(U)), A(K(D.M2)), A(five(K)), A(U(D.MA)), A(U(D.DPH))], 1), ds, own, True); runs = ['c']+D.OTHER; val = lambda f, m: f(D.M2)+D.CONST if m == 'c' else f(m)
    P = D.means(np.stack([A(U(D.M2))]+[A(val(U, m)) for m in runs], 1), ds, pl); T = D.means(np.stack([A(K(D.M2))]+[A(val(K, m)) for m in runs], 1), ds, pl); print('B. one set left out at a time')
    for title, M, new, old in (('average of five over MoGe-2, true camera (F)', F, 3, 2), ('average of five over MoGe-2, camera unknown (F)', F, 1, 0), ('average of five over MetricAnything, camera unknown (F)', F, 1, 4), ('average of five over the largest Depth Pro 2, camera unknown (F)', F, 1, 5), ('MoGe-2 plus .0407 over MoGe-2, camera unknown (P)', P, 1, 0), ('MoGe-2 plus .0407 over MoGe-2, true camera (P)', T, 1, 0)):
        print(title+': '+'; '.join(f'{n} {D.t(D.gain(M, new, old, S))}' for n, S in zip(names, sets)))
    out = []
    for n, S in zip(names, sets):
        x = D2.own_constant(E[D.M2], ds, pl, S, D.DRAWS); x = x[0] if isinstance(x, tuple) else x; b = D.mean(P, S)[:, 0][:len(x)]; g = 100*(1-x/b); out.append(f'{n} {D.t((g[0], *np.percentile(g[1:], [2.5, 97.5])))}')
    print('MoGe-2 plus a constant fitted on the other sets of the list over MoGe-2, camera unknown (P): '+'; '.join(out))
    for n, S in zip(names, sets): up = lambda M, old: [m for i, m in enumerate(runs) if m != 'c' and D.gain(M, 1+i, old, S)[1] > 0]; u0, uc, t0 = up(P, 0), up(P, 1), up(T, 0); print(f'   {n}: runs of the 18 shown above MoGe-2 {len(u0)} {u0}; above MoGe-2 plus .0407 {len(uc)} {uc}; true camera {len(t0)} {t0}')

    j = 1+runs.index('moge2_vitl_normal'); print('MoGe-2 with normals over MoGe-2, true camera, without HAMMER: '+D.t(D.gain(T, j, 0, [s for s in D.SEVEN if s != 'HAMMER'])))


def part_c(E, ds, pl, own):
    sc = np.array([[w for w in p.split('/') if w.startswith('scene')][0] if s == 'DIODE' else p for s, p in zip(ds, pl)]); k = ds == 'DIODE'; print(f'C. DIODE: {len(set(pl[k]))} scans, {len(set(sc[k]))} scenes'); K = lambda m: E[m+'_withK']; U = lambda m: E[m]; runs = ['c']+D.OTHER
    for title, f in (('camera unknown', U), ('true camera', K)):
        X = np.stack([A(f(D.M2)), A(f(D.M2)+D.CONST)]+[A(f(m)) for m in D.OTHER], 1); a, b = D.means(X, ds, pl), D.means(X, ds, sc)
        for old, w in ((0, 'over MoGe-2'), (1, 'over MoGe-2 plus .0407')):
            if old and f is K: continue
            q = [(m, D.gain(a, 1+i, old, D.SEVEN), D.gain(b, 1+i, old, D.SEVEN)) for i, m in enumerate(runs) if not (old and m == 'c')]; print(f'{title}, {w}: runs of the 18 shown above, scans {sum(x[1] > 0 for m, x, _ in q if m != "c")}, scenes {sum(y[1] > 0 for m, _, y in q if m != "c")}')
            for m, x, y in q: print(f'   {m}: scans {D.t(x, 2)} | scenes {D.t(y, 2)}'+('   <- '+verdict(x)+' becomes '+verdict(y) if verdict(x) != verdict(y) else '')) if verdict(x) != verdict(y) or m in D.NAMED+['c'] else None

    own_c = {w: D2.own_constant(E[D.M2], ds, q, D.SEVEN, D.DRAWS)[0] for w, q in (('scans', pl), ('scenes', sc))}; X = A(E[D.M2])[:, None]; out = []
    for w, q in (('scans', pl), ('scenes', sc)): g = 100*(1-own_c[w]/D.mean(D.means(X, ds, q), D.SEVEN)[:, 0]); out.append(f'{w} {D.t((g[0], *np.percentile(g[1:], [2.5, 97.5])), 2)}')
    print('a constant fitted on the other six sets over MoGe-2, camera unknown: '+' | '.join(out))


def main(argc: int, *argv: str) -> int:
    E, ds, pl, own, bad = D.read_public(); {'A': part_a, 'B': part_b, 'C': part_c}[argv[1]](E, ds, pl, own); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
