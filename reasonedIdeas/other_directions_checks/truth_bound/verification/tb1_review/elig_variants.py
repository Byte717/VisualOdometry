"""Item 1/3: (a) KITTI with UniK3D treated like UniDepthV2 on ETH3D (shipped config names KITTI, train_overlap.md:44);
(b) 'verified five' read literally as 'in both camera forms' (U and K runs together);
(c) DDAD and the PASS sets with every run outside the five models dropped (already = verified five) and with all Depth Pro 2 runs dropped."""
import sys; sys.path.insert(0, '/private/tmp/claude-501/s/183973490038/scratchpad/tb1_review')
import numpy as np
from common import *
D, X = data()
def report(s, label, keep):
    P, place = D[s]; names, M = place_means(P, place); S, V, cp = S_V(names, M)
    sel = [i for i, nm in enumerate(names) if keep(nm)]
    sd = M[sel].std(axis=1); o = np.argsort(sd)
    g = np.random.default_rng(20261224)
    U, iu = U_place(M[sel], g, 20000)
    print(f'{s:8s} {label:55s} R={len(sel):2d} smallest {sd[o[0]]:.4f} ({names[sel[o[0]]]}), second {sd[o[1]]:.4f} ({names[sel[o[1]]]}), U {U:.4f} ({names[sel[iu]]}); S {S:.4f} -> {"PASS" if U < S else "no pass"}; U^2/V {min(U*U/V, cp):.2f} of {cp:.2f}')
noU3 = lambda nm: not (nm.startswith('unik3d') or nm in ('Uni line', 'four-model average'))
report('KITTI', 'camera unknown, as run', lambda nm: tb.camera(nm) == 'U' and not tb.excluded('KITTI', nm))
report('KITTI', 'camera unknown, UniK3D (and lines with it) also out', lambda nm: tb.camera(nm) == 'U' and not tb.excluded('KITTI', nm) and noU3(nm))
report('KITTI', 'true camera, as run', lambda nm: tb.camera(nm) == 'K' and not tb.excluded('KITTI', nm))
report('KITTI', 'true camera, UniK3D also out', lambda nm: tb.camera(nm) == 'K' and not tb.excluded('KITTI', nm) and noU3(nm))
report('KITTI', 'verified five CU, UniK3D also out', lambda nm: tb.camera(nm) == 'U' and tb.verified_five(nm) and not tb.excluded('KITTI', nm) and noU3(nm))
for s in ['DDAD', 'KITTI', 'NYUv2', 'iBims-1', 'ZEDD']:
    report(s, 'verified five, both camera forms (literal PREREG)', lambda nm, s=s: tb.verified_five(nm) and not tb.excluded(s, nm))
for s in ['DDAD', 'KITTI', 'NYUv2', 'iBims-1', 'ZEDD']:
    report(s, 'camera unknown without Depth Pro 2 and MoGe-3', lambda nm, s=s: tb.camera(nm) == 'U' and not tb.excluded(s, nm) and not nm.startswith(('depthpro2', 'moge3')))
