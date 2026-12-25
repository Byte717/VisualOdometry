"""Diagnosis N8 (M756.14): the replicator's seeds (1, 2001..2009; values permuted) with the source's eta2 and inputs, then 300 more seeds of that
scheme (3001..3300), to tell chance from a method difference."""
import sys
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/reasonedIdeas/other_directions_checks/place_units/pu2')
import numpy as np
import pu2 as P
L = P.L


def main(argc: int, *argv: str) -> int:
    idx, lines, t, room = P.load()
    n = P.check_inputs(idx, t, room)
    m, rt = P.rooms_view(idx, lines['MoGe line'], room, t)
    m = P.centre_units(m, rt, sorted(n))
    g = np.arange(len(m))//2
    obs = L.eta2(m, g)
    def k_of(sd):
        rng = np.random.default_rng(sd)
        return sum(L.eta2(rng.permutation(m), g) >= obs for _ in range(2000))
    ks = [k_of(s) for s in [1] + list(range(2001, 2010))]
    print('replicator seeds 1, 2001..2009, k:', ks, 'mean p %.5f' % (np.mean(ks)/2000))
    more = np.array([k_of(s) for s in range(3001, 3301)])
    print('seeds 3001..3300 (values permuted): mean p %.5f, sd %.5f' % (more.mean()/2000, more.std(ddof=1)/2000))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
