# Seed stability of "a constant fitted on the other sets of the list over MoGe-2, camera unknown (P)" (last_checks.py part B), the lists with ends near 0.
import sys, time
import numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/x12')
import e28_without_diode as D
import e28_without_diode_2 as D2
t0 = time.time(); E, ds, pl, own, bad = D.read_public(); A = np.abs; X = A(E[D.M2])[:, None]
L = {'all seven': D.SEVEN, 'without NYUv2': [s for s in D.SEVEN if s != 'NYUv2'], 'without KITTI': [s for s in D.SEVEN if s != 'KITTI'], 'without DDAD': [s for s in D.SEVEN if s != 'DDAD']}
for seed in range(20261223, 20261229):
    D.SEED = seed; P = D.means(X, ds, pl); out = []
    for n, S in L.items():
        x = D2.own_constant(E[D.M2], ds, pl, S, D.DRAWS)[0]; g = 100*(1-x/D.mean(P, S)[:, 0]); out.append(f'{n} {D.t((g[0], *np.percentile(g[1:], [2.5, 97.5])), 2)}')
    print(seed, '; '.join(out), '%.0f s' % (time.time()-t0), flush=True)
