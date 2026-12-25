"""Item 2: power of the registered positive control. Same plants as PREREG (delta iid N(0,S^2) per place, subtracted from every eligible camera-unknown row).
Would deliberately weak 'bounds' also pass it?  (a) B = smallest SD, no redraws;  (b) 0.8 x B;  (c) 0.7 x B."""
import sys; sys.path.insert(0, '/private/tmp/claude-501/s/183973490038/scratchpad/tb1_review')
import numpy as np
from common import *
D, X = data()
for s in ['DDAD', 'KITTI', 'NYUv2', 'iBims-1', 'HAMMER', 'ZEDD']:
    P, place = D[s]; names, M = place_means(P, place); S, V, cp = S_V(names, M)
    Ms = M[eligible(s, names, 'U')]; n = Ms.shape[1]
    g = np.random.default_rng(11)
    c = {1.0: 0, .8: 0, .7: 0}
    for _ in range(200):
        d = g.normal(0, S, n); B = (Ms - d).std(axis=1).min()
        for f in c: c[f] += f * B >= d.std()
    print(f'{s}: plants covered by B (no redraw) {c[1.0]}/200, by 0.8*B {c[.8]}/200, by 0.7*B {c[.7]}/200  (pass mark 190)')
