"""L01 check: how much do intervals widen when NYUv2 and DDAD photos are grouped into the paper's blocks (8 / 80) instead of counting as their own places? Seven benchmarks, places equal (counting P); a few small and large gains."""
import sys
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA + '/code/x12')
import numpy as np
import e28_without_diode as D
E, ds, pl, own, _ = D.read_public(); A = np.abs
ens4 = np.mean([E[m] for m in ('metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d')], 0)
ens5 = np.mean([E[m] for m in D.FIVE], 0)
X = np.stack([A(ens4), A(ens5), A(E['metricanything_pointmap']), A(E['moge2']), A(E['moge2']+D.CONST), A(.75*ens4+.25*E['moge2_vitb'])], 1)
for name, places in (('NYUv2, DDAD photos as places', own), ('blocks (paper)', pl)):
    M = D.means(X, ds, places)
    print(name, '| ens4 over MA', D.t(D.gain(M, 0, 2, D.SEVEN)), '| ens5 over ens4', D.t(D.gain(M, 1, 0, D.SEVEN)), '| const over MoGe-2', D.t(D.gain(M, 4, 3, D.SEVEN)), '| ens4 tweak over ens4', D.t(D.gain(M, 5, 0, D.SEVEN)))
