"""Diagnosis A1/G02_sec55_cut, rows L291.w3, L374.w8 (without DIODE) and L291.w6, L374.w9 (own constants).
Uses the source's own functions (code/x12/e28_without_diode.py, e28_without_diode_2.py) unchanged; only the seeds and the number of draws vary.
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I check_border.py > check_border.out.txt"""
import sys
sys.dont_write_bytecode = True
ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, ROOT + '/code/x12')
import numpy as np  # noqa: E402
import e28_without_diode as D  # noqa: E402
import e28_without_diode_2 as D2  # noqa: E402


def main(argc: int, *argv: str) -> int:
    E, ds, pl, own, bad = D.read_public(); A = np.abs; seed0 = D.SEED
    runs = [D.DPH, D.MA, D.UK, D.FG, D.DP, D.UD]
    X = np.stack([A(E[D.M2])] + [A(E[m]) for m in runs], 1)
    print('PART 1. Unknown camera, counting P, six sets without DIODE (same draws as seven, as in the source). Gain over MoGe-2.')
    nseeds = 20; low = {m: [] for m in runs}; low1k = {m: [] for m in runs}; pool = {m: [] for m in runs}; point = {}
    for i in range(nseeds):
        D.SEED = seed0 + i; M = D.means(X, ds, pl); m6 = D.mean(M, D.SIX)
        for j, r in enumerate(runs, 1):
            g = 100 * (1 - m6[:, j] / m6[:, 0]); point[r] = g[0]; d = g[1:]
            low[r].append(np.percentile(d, 2.5)); low1k[r].append(np.percentile(d[:1000], 2.5)); pool[r].append(d)
    D.SEED = seed0
    for r in runs:
        d = np.concatenate(pool[r])
        print(f'  {r}: point {point[r]:.2f}; seed {seed0} (source run, 10,000 draws) lower end {low[r][0]:.2f}; '
              f'{nseeds} seeds x 10,000: lower end per seed {min(low[r]):.2f} to {max(low[r]):.2f}, above 0 in {sum(x > 0 for x in low[r])} of {nseeds}; '
              f'pooled {d.size:,} draws: [{np.percentile(d, 2.5):.3f}, {np.percentile(d, 97.5):.2f}], share of draws below 0 {100 * (d < 0).mean():.2f}%; '
              f'first 1,000 draws of each seed: mean lower end {np.mean(low1k[r]):.2f} (sd {np.std(low1k[r], ddof=1):.2f}), above 0 in {sum(x > 0 for x in low1k[r])} of {nseeds}')
    cnt = lambda f: sum(f(r) > 0 for r in runs)
    print(f'  count of the six named runs with lower end > 0: source seed {cnt(lambda r: low[r][0])}; pooled {nseeds}x10,000 {cnt(lambda r: np.percentile(np.concatenate(pool[r]), 2.5))}; '
          f'mean of 1,000-draw lower ends {cnt(lambda r: np.mean(low1k[r]))}')
    # The other 12 runs of the 18 cannot reach 0 here (checked below with the source seed only)
    other = [m for m in D.OTHER if m not in runs]; Xo = np.stack([A(E[D.M2])] + [A(E[m]) for m in other], 1); Mo = D.means(Xo, ds, pl)
    print('  other 12 runs, source seed, six sets: ' + ', '.join(f'{m} {D.t(D.gain(Mo, j, 0, D.SIX))}' for j, m in enumerate(other, 1)))

    print('\nPART 2. Own constants (each model and MoGe-2 with the constant fitted on the other benchmarks, refitted in every draw), unknown camera, counting P, seven sets.')
    print('  source function e28_without_diode_2.own_constant; 10 seeds x 10,000 draws')
    lows, pools = {}, {}
    for m in (D.UK, D.DPH, D.MA):
        lows[m], pools[m] = [], []
    for i in range(10):
        D.SEED = seed0 + i; b = D2.own_constant(E[D.M2], ds, pl, D.SEVEN, D.DRAWS)[0]
        for m in (D.UK, D.DPH, D.MA):
            x = D2.own_constant(E[m], ds, pl, D.SEVEN, D.DRAWS)[0]; g = 100 * (1 - x / b)
            lows[m].append(np.percentile(g[1:], 2.5)); pools[m].append(g[1:]); pt = g[0]
            if m == D.UK and i == 0: uk_pt = pt
    D.SEED = seed0
    for m in (D.UK, D.DPH, D.MA):
        d = np.concatenate(pools[m]); b4 = [np.percentile(q[:4000], 2.5) for q in pools[m]]; b1 = [np.percentile(q[:1000], 2.5) for q in pools[m]]
        print(f'  {m}: pooled {d.size:,} draws [{np.percentile(d, 2.5):.3f}, {np.percentile(d, 97.5):.2f}], below 0 {100 * (d < 0).mean():.2f}%; '
              f'per seed (10,000) {min(lows[m]):.2f} to {max(lows[m]):.2f}; first 4,000 per seed {min(b4):.2f} to {max(b4):.2f} (below 0 in {sum(x < 0 for x in b4)} of 10); '
              f'first 1,000 per seed mean {np.mean(b1):.2f} sd {np.std(b1, ddof=1):.2f}')
    print(f'  UniK3D-L point {uk_pt:.2f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
