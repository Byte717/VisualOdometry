"""Diagnosis A1/G02_sec55_cut, rows L536.7 to L536.14 (DIODE width share, S6).
Re-runs the source's computations (code/x12/last_checks.py part A and code/x12/diode_width.py) with the source's own functions, seeds and draws, and then
reads the same draws the way the replicator did (one common share for all models; MoGe-2 held at 0 while the average moves; 1,000 draws per run).
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I check_width.py > check_width.out.txt"""
import sys
sys.dont_write_bytecode = True
ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, ROOT + '/code/x12')
import numpy as np  # noqa: E402
import e28_without_diode as D  # noqa: E402

FULL = float(np.log(1336.3 / 1321.38))
p = lambda x: np.percentile(x, 2.5)  # noqa: E731


def rng_(v): return f'{min(v):.2f} to {max(v):.2f}'


def main(argc: int, *argv: str) -> int:
    E, ds, pl, own, bad = D.read_public(); A = np.abs; d = (ds == 'DIODE') * FULL; K = lambda m: E[m + '_withK']
    base = K(D.M2); five = np.mean([K(m) for m in D.FIVE], 0); seed0 = D.SEED
    S = np.linspace(0, 1, 5); n = len(S); cells = [(a, b) for a in S for b in S]
    print(f'FULL = ln(1336.3/1321.38) = {FULL:+.5f}; replicator used ln(1336/1321) = {np.log(1336 / 1321):+.5f}')

    print('\nPART A (last_checks.py part A): rows a = share of MoGe-2, columns b = mean share of the other four; average moves by (a+4b)/5. Ten seeds 20261223.. of 10,000 draws.')
    X = np.stack([A(base + a * d) for a in S] + [A(five + (a + 4 * b) / 5 * d) for a, b in cells], 1)
    one, draws = {}, {c: [] for c in cells}; low10k = {c: [] for c in cells}; low1k = {c: [] for c in cells}
    for seed in range(seed0, seed0 + 10):
        D.SEED = seed; m = D.mean(D.means(X, ds, own, True), D.SEVEN)
        for q, (a, b) in enumerate(cells):
            g = 100 * (1 - m[:, n + q] / m[:, q // n]); one[a, b] = g[0]; draws[a, b].append(g[1:]); low10k[a, b].append(p(g[1:])); low1k[a, b].append(p(g[1:1001]))
    D.SEED = seed0
    pooled = {c: p(np.concatenate(v)) for c, v in draws.items()}
    allc, diag = cells, [(a, a) for a in S]
    for name, cs in (('2-D grid (source)', allc), ('diagonal a = b only (one common share, replicator primary)', diag), ('corners (0,1) and (1,0) only (one share per model, extremes)', [(0., 1.), (1., 0.)])):
        print(f'  {name}: gain {rng_([one[c] for c in cs])}; pooled lower end {rng_([pooled[c] for c in cs])}; '
              f'single seeds of 10,000: {rng_([x for c in cs for x in low10k[c]])}; single runs of the first 1,000 draws: {rng_([x for c in cs for x in low1k[c]])}')
    for c in ((0., 0.), (1., 1.), (0., 1.), (1., 0.)):
        print(f'    cell a={c[0]:.0f} b={c[1]:.0f}: gain {one[c]:.2f}; pooled lower {pooled[c]:.2f}; seeds of 10,000 {rng_(low10k[c])}; first 1,000 {rng_(low1k[c])}')
    am = min(cells, key=lambda c: one[c]); aM = max(cells, key=lambda c: one[c]); lm = min(cells, key=lambda c: pooled[c]); lM = max(cells, key=lambda c: pooled[c])
    print(f'  where: min gain at {am}, max gain at {aM}; min pooled lower at {lm}, max pooled lower at {lM}')
    print(f'  diagonal with steps of .1 (replicator grid), same draws: ', end='')
    L = np.round(np.linspace(0, 1, 11), 1); Xd = np.stack([A(base + a * d) for a in L] + [A(five + a * d) for a in L], 1); dd = {a: [] for a in L}; od = {}; ld = {a: [] for a in L}
    for seed in range(seed0, seed0 + 10):
        D.SEED = seed; m = D.mean(D.means(Xd, ds, own, True), D.SEVEN)
        for i, a in enumerate(L): g = 100 * (1 - m[:, 11 + i] / m[:, i]); od[a] = g[0]; dd[a].append(g[1:]); ld[a].append(p(g[1:]))
    D.SEED = seed0
    print(f'gain {rng_(od.values())}; pooled lower {rng_([p(np.concatenate(v)) for v in dd.values()])}; single seeds of 10,000 {rng_([x for v in ld.values() for x in v])}')

    print('\nPART B (diode_width.py, the first count): rows a = share of MoGe-2 alone, columns b = share of the whole average, independent. Seeds 20261223, 1, 2, 3, 4 of 10,000 draws.')
    X = np.stack([A(base + a * d) for a in S] + [A(five + b * d) for b in S], 1); low = {}; low1k = {}
    for seed in [20261223, 1, 2, 3, 4]:
        D.SEED = seed; m = D.mean(D.means(X, ds, own, True), D.SEVEN)
        for i, a in enumerate(S):
            for j, b in enumerate(S):
                g = 100 * (1 - m[:, n + j] / m[:, i]); low[seed, a, b] = p(g[1:]); low1k[seed, a, b] = p(g[1:1001])
    D.SEED = seed0
    kmin = min(low, key=low.get); kmax = max(low, key=low.get)
    print(f'  whole grid, all seeds: lower end {low[kmin]:.2f} at (seed, a, b) = {kmin}, {low[kmax]:.2f} at {kmax}  (source printed -0.02 to 1.17)')
    row0 = {k: v for k, v in low.items() if k[1] == 0}; k0n = min(row0, key=row0.get); k0x = max(row0, key=row0.get)
    print(f'  row a = 0 only (MoGe-2 held still, average scanned 0..1; replicator reading): {row0[k0n]:.2f} at {k0n} to {row0[k0x]:.2f} at {k0x}')
    c01 = {k: v for k, v in low.items() if k[1] == 0 and k[2] == 1}
    print(f'  cell a = 0, b = 1 only (MoGe-2 still, average fully): {rng_(c01.values())}')
    c10 = {k: v for k, v in low.items() if k[1] == 1 and k[2] == 0}
    print(f'  cell a = 1, b = 0 only (MoGe-2 fully, average still): {rng_(c10.values())}')
    r01k = [v for k, v in low1k.items() if k[1] == 0]
    print(f'  row a = 0, first 1,000 draws of each seed: {rng_(r01k)};  whole grid first 1,000: {rng_(low1k.values())}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
