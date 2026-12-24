"""Small checks: C's numbers on all exposed photos, set averages behind the KITTI flip, rehearsal of A3."""
import itertools, json, sys
sys.dont_write_bytecode = True
import numpy as np
import final as F
from extras import Places, show


def main(argc, *argv):
    E, sets, places, col = F.data(); P = Places(sets, places); rng = np.random.default_rng(36); out = {}
    ma, fg, m2 = 'metricanything_pointmap', 'foundationgeo', 'moge2'
    print('MA + FG against Uni, no camera, all photos (C: .62 .73 .48):', [round(float((lambda e: (e[:, 0]*e[:, 1]).mean()/((e**2).sum(1).mean()/2))(P.mean(s, np.stack([col([ma, fg]), col([*F.UNI])], 1)[P.i[s]]))), 2) for s in ('NYUv2', 'iBims-1', 'DDAD')])
    R = ['metricanything_depthmap', 'depth_pro_withK', 'depthpro2_withK', 'metricanything_pointmap_withK', 'moge2_withK', 'moge3_withK', 'da3_metric_withK']
    L = np.stack([col([r]) for r in R], 1); cs = []
    for s in F.SETS:
        e = P.mean(s, L[P.i[s]]); C = e.T@e/len(e); d = np.sqrt(np.diag(C)); cs.append((C/np.outer(d, d))[0, 1:])
    print('cosine of the MetricAnything depth map, mean of seven sets:', dict(zip(R[1:], np.mean(cs, 0).round(2))))
    for sfx in ('', '_withK'):
        for s in ('KITTI', 'HAMMER'):
            print(s, 'set averages', sfx or 'no camera', {m: round(float(P.mean(s, col([m+sfx])[P.i[s]]).mean()), 3) for m in (ma, fg, m2, 'unidepth_v2', 'unik3d')})
    T = {'plan, four lines (MoGe line with FG, Uni, Metric3D, DA3)': [F.w(ma, fg, m2), F.w(*F.UNI), ['metric3d_v2_vitg_withK'], ['da3_metric_withK']],
         'plan, five lines (+ Depth Pro 2)': [F.w(ma, fg, m2), F.w(*F.UNI), ['metric3d_v2_vitg_withK'], ['da3_metric_withK'], ['depthpro2_withK']]}
    for n, v in T.items():
        L = np.stack([col(q) for q in v], 1); m = L.shape[1]; un = 100*(1-np.sqrt((m-1)/m)); print(n, '; unrelated errors would give %.1f%%' % un)
        for s in F.SETS:
            e = P.mean(s, L[P.i[s]]); q = np.column_stack([e.mean(1)**2]+[np.delete(e, j, 1).mean(1)**2 for j in range(m)]); f = lambda z: 100*(1-np.sqrt(z[:, 0])/np.sqrt(z[:, 1:]).mean(1))
            x0, x = f(q.mean(0)[None]), f(P.draws(s, 4000, rng)@q); g, hi = show(x0, x); out[f'{n} | {s}'] = {'gain_rms_pct_of_last_line': g[0], 'half_of_unrelated': un/2, 'A3': bool(hi[0] <= un/2)}; print('  ', s, len(e), 'last line %', g[0], 'A3', bool(hi[0] <= un/2))
    json.dump(out, open('extra_a3.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
