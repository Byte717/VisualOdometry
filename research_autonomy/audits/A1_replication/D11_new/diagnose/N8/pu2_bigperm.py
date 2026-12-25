"""Diagnosis N8 (M756.14): the permutation p of PU2 (a), MoGe line, with 1,000,000 permutations (values permuted; same eta2 as pu_lib.eta2),
to fix the long-run p that both 2,000-permutation estimates (.0035 registered; .0056 replicator) scatter around."""
import sys
HERE = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/reasonedIdeas/other_directions_checks/place_units/pu2'
sys.path.insert(0, HERE)
import numpy as np
import pu2 as P
L = P.L


def main(argc: int, *argv: str) -> int:
    N = int(argv[1]) if argc > 1 else 1_000_000
    idx, lines, t, room = P.load()
    n = P.check_inputs(idx, t, room)
    for line in ('MoGe line', 'Uni line'):
        m, rt = P.rooms_view(idx, lines[line], room, t)
        m = P.centre_units(m, rt, sorted(n))
        g = np.arange(len(m))//2
        obs = L.eta2(m, g)
        k = g.max()+1
        cnt = np.bincount(g, minlength=k).astype(float)
        G = np.zeros((k, len(m))); G[g, np.arange(len(m))] = 1
        mu = m.mean(); sst = ((m-mu)**2).sum()
        rng = np.random.default_rng(424242)
        hits, done = 0, 0
        while done < N:
            b = min(20000, N-done)
            X = np.stack([rng.permutation(m) for _ in range(b)], 1)
            gm = (G@X)/cnt[:, None]
            e = (cnt[:, None]*(gm-mu)**2).sum(0)/sst
            hits += int((e >= obs).sum()); done += b
        p = hits/N
        print(f'{line}: (a) eta2 {obs:.4f}; {N} permutations: k = {hits}, p = {p:.5f} (binomial se {np.sqrt(p*(1-p)/N):.5f}); '
              f'sd of a 2,000-permutation p at this p: {np.sqrt(p*(1-p)/2000):.4f}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
