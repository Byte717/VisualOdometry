"""Corrected tables: agent B's code against agent A's code with the same seed, and a slow loop of my own for the point values."""
import itertools, sys
sys.dont_write_bytecode = True
sys.path.insert(0, '/private/tmp/claude-501/s/926784174036/scratchpad/lines_A'); sys.path.append('/private/tmp/claude-501/s/926784174036/scratchpad/lines_B')
import numpy as np
import core, lines_lib as B
import final as F
from compare import fields


def loop(L, sets, places, k, eq):
    tot = []
    for s in F.SETS:
        gr = [np.flatnonzero(places == p) for p in sorted(set(places[sets == s]))]
        mu = [sum(L[g, j].mean() for g in gr)/len(gr) for j in range(L.shape[1])]
        X = L-np.array(mu)+np.mean(mu) if eq else L
        subs = list(itertools.combinations(range(L.shape[1]), k))
        tot.append(np.mean([np.mean([np.abs(sum(X[g, j] for j in q)/k).mean() for g in gr]) for q in subs]))
    return float(np.mean(tot))


def main(argc, *argv):
    E, sets, places, col = F.data(); W = core.Weights(sets, places, 2000, 77, F.SETS); D = B.Design(F.SETS, sets, places, 2000, 77)
    for c in ('K_corr_maker', 'K_corr_own', 'U_corr'):
        for n, (L, _) in F.matrices(c, col).items():
            a, b = core.analyse(L, W, core.all_subsets(L.shape[1])), B.analyse(D, L, [str(i) for i in range(L.shape[1])])
            f = list(fields(a, b)); m = L.shape[1]
            print(c, n, 'numbers', len(f), 'largest gap A - B %.1e' % max(abs(float(x)-float(y)) for _, _, x, y in f), 'flags differ', sum(x != y for _, _, x, y in f if isinstance(x, bool)),
                  '| own loop, gap at k=2 and k=%d: %s' % (m-1, ['%.1e' % abs(loop(L, sets, places, k, e)-a[q]['all_sets']['curve'][k-1]['value']) for k in (2, m-1) for e, q in ((False, '1_with_set_averages'), (True, '2_place_part_only'))]) if n == 'line_average' else '', flush=True)
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
