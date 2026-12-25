"""After the result: is the low slope the laser's roughness, or does the matching miss real changes of depth?"""
import os, sys, numpy as np
sys.path.insert(0, '/common/users/' + os.environ['USER'] + '/x20/v5')
import motion as M
P = np.load(os.path.expandvars('/freespace/local/$USER/x20/ddad/pixels.npy'))
k, h, b, l, lu, m, mu, ro, lo, hi, v, H, f = P.T
c, g = l - lu, m - mu
ok = np.isfinite(c) & np.isfinite(g) & (abs(c) <= .2) & (c != 0)
s = lambda i, x=None: round(M.weighted_median((g[i] / (c if x is None else x)[i]), abs((c if x is None else x)[i])), 3)
# 1. is the laser's change here a steady slope (up and down agree) or a jump back and forth?
up, dn = lo - l, l - hi                       # change over the 5.5 rows above and the 5.5 rows below
steady = ok & np.isfinite(up) & np.isfinite(dn) & (up * dn > 0) & (np.minimum(abs(up), abs(dn)) > .5 * np.maximum(abs(up), abs(dn)))
jump = ok & np.isfinite(up) & np.isfinite(dn) & ~steady
for n, i in (('steady slope of the laser', steady), ('not steady', jump)):
    print(n, 'pixels', int(i.sum()), 'slope', s(i), 'by fifth from the top', [(s(i & (b == q)), int((i & (b == q)).sum())) for q in range(5)])
# 2. the other way round: laser's change against the motion's change (noise in the laser cannot lower this one)
for n, i in (('all', ok), ('steady', steady), ('lower two fifths', ok & (b >= 3)), ('upper three', ok & (b < 3))):
    j = i & (abs(g) <= .2) & (g != 0); print('laser change per motion change,', n, round(M.weighted_median(c[j] / g[j], abs(g[j])), 3), '| typical size laser', np.median(abs(c[i])).round(4), 'motion', np.median(abs(g[i])).round(4))
# 3. scatter of single pixels' d on the road, and scenes from the road only
r = np.isfinite(l - m)
print('d by fifth: median, half the 16-84 range', [(round(float(np.median((l - m)[r & (b == q)])), 4), round(float(np.diff(np.percentile((l - m)[r & (b == q)], [16, 84]))[0] / 2), 4)) for q in range(5)])
