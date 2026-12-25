"""Item 3: does each PASS rest on one model family? Leave one family out (with the combinations that contain it)."""
import sys; sys.path.insert(0, '/private/tmp/claude-501/s/183973490038/scratchpad/tb1_review')
import numpy as np
from common import *
D, X = data()
FAM = {'foundationgeo': ('foundationgeo',), 'unidepth_v2': ('unidepth_v2', 'Uni line', 'four-model average'),
       'unik3d': ('unik3d', 'Uni line', 'four-model average'), 'moge2': ('moge2', 'MoGe line', 'four-model average'),
       'metricanything': ('metricanything', 'MoGe line', 'four-model average'), 'depthpro2': ('depthpro2',), 'moge3': ('moge3',)}
for s in ['KITTI', 'iBims-1', 'ZEDD', 'NYUv2', 'DDAD']:
    P, place = D[s]; names, M = place_means(P, place); S, V, cp = S_V(names, M)
    out = []
    for f, pre in FAM.items():
        sel = [i for i, nm in enumerate(names) if tb.camera(nm) == 'U' and not tb.excluded(s, nm) and not nm.startswith(pre)]
        g = np.random.default_rng(20261224)
        U, iu = U_place(M[sel], g, 20000)
        out.append(f'-{f}: U {U:.4f} {"PASS" if U < S else "no"}')
    print(f'{s} (S {S:.4f}): ' + '; '.join(out))
