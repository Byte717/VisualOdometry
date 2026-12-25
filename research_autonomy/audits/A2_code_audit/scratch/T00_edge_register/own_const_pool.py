"""T00: the S5 / abstract 'constant fitted on the other sets' gain (last_checks part B, own_constant) with many seeds, for all seven,
without KITTI and without DDAD. Same code as last_checks.part_b; only D.SEED changes. Writes nothing."""
import os, sys, time
import numpy as np
RA = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')); sys.path.insert(0, RA+'/code/x12')
import e28_without_diode as D
import e28_without_diode_2 as D2
def main(argc, *argv):
    ns = int(argv[1]); E, ds, pl, own, bad = D.read_public(); A = np.abs; seed0 = D.SEED; t0 = time.time()
    todo = [('all seven', D.SEVEN), ('without KITTI', [s for s in D.SEVEN if s != 'KITTI']), ('without DDAD', [s for s in D.SEVEN if s != 'DDAD'])]
    pool = {n: [] for n, _ in todo}; L = {n: [] for n, _ in todo}
    for j in range(ns):
        D.SEED = seed0 if j == 0 else 7000+j; D2.D.SEED = D.SEED
        P = D.means(np.stack([A(E[D.M2])], 1), ds, pl)
        for n, S in todo:
            x = D2.own_constant(E[D.M2], ds, pl, S, D.DRAWS)[0]; b = D.mean(P, S)[:, 0]; g = 100*(1-x/b)
            if j == 0: print(f'stored seed {n}: {g[0]:.1f} [{np.percentile(g[1:], 2.5):.2f}, {np.percentile(g[1:], 97.5):.2f}]', flush=True)
            pool[n].append(g[1:]); L[n].append(np.percentile(g[1:], 2.5))
    for n, _ in todo:
        x = np.concatenate(pool[n]); print(f'{n}: pooled {len(x)} draws [{np.percentile(x, 2.5):.2f}, {np.percentile(x, 97.5):.2f}]; share<=0 {np.mean(x<=0)*100:.3f}%; lower ends per seed {min(L[n]):.2f} to {max(L[n]):.2f}, <=0 in {sum(v<=0 for v in L[n])} of {ns}')
    print(f'{time.time()-t0:.0f}s'); D.SEED = seed0; return 0
if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
