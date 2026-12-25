"""Many-draw limit (pooled seeds) of S5 'one set left out' run counts, true camera and camera unknown, ETH3D relief_2 merged or not."""
import sys, numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path[:0] = [RA+'/code/x12']
import e28_without_diode as D


def main(argc: int, *argv: str) -> int:
    ns = int(argv[1]); E, ds, pl, own, _ = D.read_public(); A = np.abs; runs = D.OTHER
    for merge in (0, 1):
        p = np.where((ds == 'ETH3D') & (pl == 'relief_2'), 'relief', pl) if merge else pl
        XT = np.stack([A(E[D.M2+'_withK'])]+[A(E[m+'_withK']) for m in runs], 1); XU = np.stack([A(E[D.M2]), A(E[D.M2]+D.CONST)]+[A(E[m]) for m in runs], 1)
        GT, GU = {}, {}
        for sd in range(ns):
            D.SEED = 20261223+sd
            MT, MU = D.means(XT, ds, p), D.means(XU, ds, p)
            for o in [None]+D.SEVEN:
                S = [s for s in D.SEVEN if s != o]; mt, mu = D.mean(MT, S), D.mean(MU, S)
                GT.setdefault(o, []).append(100*(1-mt[1:, 1:]/mt[1:, :1])); GU.setdefault(o, []).append(100*(1-mu[1:, 2:]/mu[1:, :1]))
        print('merge', merge, 'draws', ns*D.DRAWS)
        for o in [None]+D.SEVEN:
            lt = np.percentile(np.vstack(GT[o]), 2.5, 0); lu = np.percentile(np.vstack(GU[o]), 2.5, 0)
            print('  without', o, '| K above 0:', [(m, round(float(x), 2)) for m, x in zip(runs, lt) if x > -1.0], '| U above 0 (count):', int((lu > 0).sum()), [(m, round(float(x), 2)) for m, x in zip(runs, lu) if -1 < x < 1.5])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
