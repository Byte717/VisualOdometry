"""L08 check 4: Table 5, column 1, UniDepthV2-L over MoGe-2, camera unknown: -11.9 [-23.9, -.4] (K42 / CLAIM2_RULING, 2,000 draws) read as "a clear loss" (section 6, S6).
Upper end under other seeds: e28 counting with 10,000 draws (20 seeds) and K42's x4_constant.weights with 2,000 draws (20 seeds)."""
import sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code/x12'); sys.path.insert(0, RA+'/code'); sys.path.insert(0, RA+'/experiments/R1')
import e28_without_diode as D
import x4_constant as X


def main(argc: int, *argv: str) -> int:
    E, ds, pl, own, bad = D.read_public(); A = np.abs; seed0 = D.SEED; up10 = []
    for i in range(20):
        D.SEED = seed0+i; M = D.means(np.stack([A(E[D.M2]), A(E[D.UD])], 1), ds, pl); up10.append(D.gain(M, 1, 0, D.SEVEN)[2])
    D.SEED = seed0
    print('10,000 draws, e28 places: upper ends', np.round(up10, 2).tolist(), 'below 0 in', sum(u < 0 for u in up10), 'of 20')
    # K42 places (c1_score.site) and K42 weights, 2,000 draws
    fn = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str)
    import c1_score as c1
    sites = np.array([c1.site(s, dict(id=f, scene=f.split('/')[0])) for s, f in zip(ds, fn)]); print('same places as e28:', all(len(set(sites[ds == s])) == len(set(pl[ds == s])) for s in D.SEVEN))
    up2 = []
    for sd in range(20):
        W = X.weights(ds, sites, sd); r = X.total(E[D.M2], W, 0)/7; u = X.total(E[D.UD], W, 0)/7; g = X.gain(r, u); up2.append(g[2])
        if sd == 0: print('seed 0 (K42):', np.round(g, 1).tolist())
    print('2,000 draws, K42 weights: upper ends', np.round(up2, 2).tolist(), 'below 0 in', sum(u < 0 for u in up2), 'of 20')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
