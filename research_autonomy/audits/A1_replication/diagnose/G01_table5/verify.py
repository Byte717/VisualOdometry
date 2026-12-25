"""Diagnosis of A1 rows L279.3, L287.11, L287.13 (Table 5, own constants).
Runs the project's own source code paths (code/paper_numbers_2.py part B5, code/x12/e28_without_diode_2.py part 3)
on results/dimed_errors/errors_44runs.npz, and the same statistic with each constant fitted once (row 0) and held
fixed in the draws, on the very same draws. Reads only; writes nothing but its stdout.
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I verify.py <repo research_autonomy dir> > verify.out.txt"""
import functools
import hashlib
import sys

import numpy as np


def main(argc: int, *argv: str) -> int:
    ra = argv[1]; sys.path[:0] = [f'{ra}/code', f'{ra}/code/x12']
    import e28_without_diode as D
    import e28_without_diode_2 as N2
    import paper_numbers_2 as P2
    np.seterr(all='ignore')
    M2, MA, DP = D.M2, D.MA, D.DP
    pr = lambda q: f'{q[0]:.2f} [{q[1]:.2f}, {q[2]:.2f}]'

    # ---------- Part 1: e28_without_diode_2.py part 3 (source of L287.11, L287.13), refit in every draw, as the source
    E, ds, pl, _, _ = D.read_public()

    def fixed(e, sets, draws, k0):
        """Same weights and draws as N2.own_constant, but k = k0[s] (row-0 constant) in every draw."""
        out = np.zeros(draws+1)
        for i, s in enumerate(D.SEVEN):
            if s not in sets: continue
            m = ds == s; _, j, c = np.unique(pl[m], return_inverse=True, return_counts=True); n = len(c)
            w = np.vstack([np.ones(n), np.random.default_rng([D.SEED, i]).multinomial(n, np.full(n, 1/n), D.DRAWS)[:draws]])/n
            out += (w[:, j]*(1/c[j])*np.abs(e[m]+k0[s])).sum(1)/len(sets)
        return out

    ends = lambda x: (x[0], *np.percentile(x[1:], [2.5, 97.5]))
    print('PART 1. code/x12/e28_without_diode_2.py, part 3 (ND2), 4,000 draws, its own draws (seed [20261223, set index])')
    for S, tag in ((D.SIX, 'six sets without DIODE'), (D.SEVEN, 'seven sets')):
        bref, kref = N2.own_constant(E[M2], ds, pl, S, 4000)
        fref = fixed(E[M2], S, 4000, kref)
        assert abs(fref[0]-bref[0]) < 1e-12
        for m, name in ((MA, 'MetricAnything'), (DP, 'Depth Pro 2 L')):
            o, k = N2.own_constant(E[m], ds, pl, S, 4000); f = fixed(E[m], S, 4000, k)
            assert abs(f[0]-o[0]) < 1e-12
            print(f'{tag} | {name} | source method (refit in every draw): {pr(ends(100*(1-o/bref)))} | constants held fixed, same draws: {pr(ends(100*(1-f/fref)))}'
                  f' | constants of {name}: ' + ', '.join(f'{s} {v:+.4f}' for s, v in k.items()) + ' | MoGe-2: ' + ', '.join(f'{s} {v:+.4f}' for s, v in kref.items()))

    # ---------- Part 2: code/paper_numbers_2.py part B5 (source of L279.3), with its reader fed from the npz instead of an unpacked folder
    z = np.load(f'{ra}/results/dimed_errors/errors_44runs.npz'); assert hashlib.sha256(open(f'{ra}/results/dimed_errors/errors_44runs.npz', 'rb').read()).hexdigest().startswith('3a4c1fb53e95c176')
    zds, zfn, zE, runs = z['ds'].astype(str), z['fn'].astype(str), z['E'], [str(r) for r in z['runs']]

    @functools.lru_cache(None)
    def read(pub, run):
        """Same as paper_numbers.published: ETH3D hash split, metric_scale > 0; e taken straight from the npz (no exp/log round trip)."""
        out = {}; col = runs.index(run)
        for s in P2.SEVEN:
            for f, e in zip(zfn[zds == s], zE[zds == s, col]):
                if not np.isfinite(e): continue
                if s == 'ETH3D' and int(hashlib.sha256(f'v6split1:eth3d:{f.split("/")[0]}'.encode()).hexdigest(), 16) % 100 >= 80: continue
                out[s, f] = float(e)
        return out
    P2.READ = read

    print('\nPART 2a. code/paper_numbers_2.py part B5 as written (seed 20261223, 4,000 draws, constants fitted again in every draw)')
    P2.B5(None, np.random.default_rng(P2.SEED))

    print('PART 2b. the same draws (own() with [MoGe-2, MetricAnything]; the draws depend only on the places, no photo is missing), constants refit vs held fixed')
    g = np.random.default_rng(P2.SEED); runs2 = [P2.M2, P2.MA]
    T = P2.table(None, 'U', runs2, P2.SEVEN)
    idx = np.concatenate([np.full(sum(map(len, v)), j) for j, v in enumerate(T.values())])
    w = np.hstack([np.repeat(np.vstack([np.ones(len(v))/len(v), P2.draw(len(v), g, 4000)])/[len(p) for p in v], [len(p) for p in v], 1) for v in T.values()])
    X = np.concatenate([np.concatenate(v) for v in T.values()])
    print('places per set:', {s: len(v) for s, v in T.items()}, 'photos:', len(X))
    fit, kk = {}, {}
    for i in range(2): fit[i], kk[i] = P2.fitted(X[:, i], idx, w)
    fix = {i: sum((w[:, idx == j]*np.abs(X[idx == j, i]+kk[i][j])).sum(1) for j in range(7))/7 for i in range(2)}
    for i in range(2): assert abs(fix[i][0]-fit[i][0]) < 1e-12
    q = lambda a, b: (lambda x: (x[0], *P2.ends(x[1:])))(100*(1-a/b))
    print(f'MetricAnything over MoGe-2, both with own constants, seven sets | refit in every draw (B5): {pr(q(fit[1], fit[0]))} | held fixed, same draws: {pr(q(fix[1], fix[0]))}')
    print('constants (row 0), MoGe-2:', ', '.join(f'{s} {-0+v:+.4f}' for s, v in zip(T, kk[0])), '| MetricAnything:', ', '.join(f'{s} {v:+.4f}' for s, v in zip(T, kk[1])))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
