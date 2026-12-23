"""What the corrected ancestry changes: FoundationGeo apart from MoGe; MetricAnything depth map apart from Depth Pro."""
import itertools as it, sys
from pathlib import Path
import numpy as np
from nums import places, cosm, dev, share, boot
H = Path(__file__).parent; M5 = ['metricanything_pointmap', 'moge2', 'foundationgeo', 'unidepth_v2', 'unik3d']; F5 = ['moge2', 'foundationgeo', 'depthpro2', 'unidepth_v2', 'unik3d']

def main(argc, *argv):
    z = np.load(H/'dimed.npz'); g = np.load(H/'gate1.npz'); R, GR = list(z['runs']), list(g['runs']); rng = np.random.default_rng(3); ds, pl = z['ds'], z['pl']
    D = places(ds, pl, z['E'][:, [R.index(m) for m in M5]].astype(float)); G = places(g['ds'], g['pl'], g['E'][:, [GR.index(m+'/U') for m in M5]])
    T = {str(s): A[dev(u)] for s, (u, A) in D.items()} | {str(s): A for s, (u, A) in G.items()}; T = {s: A for s, A in T.items() if len(A) >= 5}
    LN = {'three lines': [0, 0, 1, 2, 2], 'two lines (driver)': [0, 0, 0, 1, 1]}
    for t, l in LN.items():
        ii = [p for p in it.combinations(range(5), 2) if l[p[0]] == l[p[1]]]; xx = [p for p in it.combinations(range(5), 2) if l[p[0]] != l[p[1]]]
        def f(S): m = np.mean([[np.mean([cosm(A)[p] for p in q]) for q in (ii, xx)] for A in S], 0); return [*m, m[0]-m[1]]
        b = np.percentile([f([A[rng.integers(0, len(A), len(A))] for A in T.values()]) for _ in range(1000)], [2.5, 97.5], axis=0); print(t, 'dev half, eight sets: inside, across, difference', np.round(f(list(T.values())), 2), np.round(b, 2).tolist())
    P = np.mean([cosm(A) for A in T.values()], 0); print('FoundationGeo to: MetricAnything %.2f, MoGe-2 %.2f, UniDepthV2 %.2f, UniK3D %.2f' % tuple(P[2, [0, 1, 3, 4]]))
    d = []
    for _ in range(1000): Q = np.mean([cosm(A[rng.integers(0, len(A), len(A))]) for A in T.values()], 0); d.append(Q[2, [0, 1]].mean()-Q[2, [3, 4]].mean())
    print('  FoundationGeo: to MoGe line minus to Uni line %.2f [%.2f, %.2f]' % (P[2, [0, 1]].mean()-P[2, [3, 4]].mean(), *np.percentile(d, [2.5, 97.5])))
    print('shared share of line averages, set: MoGe(MA,M2)-FG | FG-Uni | MoGe(MA,M2)-Uni')
    for s, A in T.items(): print('  %-10s' % s, ' | '.join('%.2f [%.2f %.2f]' % (share(A, a, b), *boot(A, lambda B: share(B, a, b), 1000, rng)) for a, b in (([0, 1], [2]), ([2], [3, 4]), ([0, 1], [3, 4]))))
    # power pool make-up
    print('driving pool, dev half: DDAD %d places, KITTI %d; KITTI alone share MoGe line(3)-Uni %.2f' % (len(T['DDAD']), len(T['KITTI']), share(T['KITTI'], [0, 1, 2], [3, 4])))
    # MetricAnything depth map: whose relative do its errors look like? place averages, seven sets, all exposed photos
    N = ['metricanything_depthmap', 'depth_pro_withK', 'depthpro2_withK', 'metricanything_pointmap_withK', 'moge2_withK', 'foundationgeo_withK', 'unidepth_v2_withK', 'unik3d_withK', 'metric3d_v2_vitg_withK', 'da3_metric_withK']; D2 = places(ds, pl, z['E'][:, [R.index(m) for m in N]].astype(float))
    for nm, c in (('cosine', 0), ('about set means', 1)):
        Q = np.mean([cosm(A, c) for u, A in D2.values()], 0); print('MetricAnything depth map,', nm, {m: round(float(q), 2) for m, q in zip(N[1:], Q[0, 1:])})
    bb = {'v2': [1, 3, 4, 6, 7, 8, 9], 'v3': [0, 2, 5]}; Q = np.mean([cosm(A, 1) for u, A in D2.values()], 0); same_line = {(3, 4), (6, 7), (1, 2)}
    for nm, ps in (('both DINOv2', it.combinations(bb['v2'], 2)), ('both DINOv3', it.combinations(bb['v3'], 2)), ('one of each', it.product(bb['v2'], bb['v3']))):
        v = [Q[min(p), max(p)] for p in ps if tuple(sorted(p)) not in same_line]; print('  image backbone,', nm, 'different lines only: mean correlation about set means %.2f over %d pairs' % (np.mean(v), len(v)))
    return 0
if __name__ == '__main__':
    a = sys.argv; exit(main(len(a), *a))
