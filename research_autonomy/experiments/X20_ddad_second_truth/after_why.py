"""After the result: why does gate 5 fail? Uses the saved pixels only."""
import glob, json, os, sys, collections
import numpy as np
sys.path.insert(0, '/common/users/' + os.environ['USER'] + '/x20/v5')
import motion as M, run as R
from count import lines
D = os.path.expandvars('/freespace/local/$USER/x20/ddad')
rows = lines(sorted(glob.glob(D + '/out/rows_*.jsonl')))
A = lambda x: np.array([np.nan if v is None else v for v in x], float)
P = []
for k, r in enumerate(rows):
    p = r['pixels']; T = f"/common/users/{os.environ['USER']}/vo/data/moge_eval/DDAD/{r['id']}"
    rgb, d, K = R.filed(T); uv = np.c_[p['u'], p['v']].astype(float)
    l, lu = A(p['laser']), A(p['laser_up'])
    mid = np.log(R.laser_at(d, uv, 0, own=False)); rough = np.abs(l - mid)
    lo = np.log(R.laser_at(d, uv, -abs(5.5))); hi = np.log(R.laser_at(d, uv, 5.5))
    for h in ('before', 'after'):
        if f'motion_{h}' in p:
            m, mu = A(p[f'motion_{h}']), A(p[f'motion_up_{h}'])
            P.append(np.c_[np.full(len(l), k), np.full(len(l), h == 'after'), p['fifth'], l, lu, m, mu, rough, lo, hi, p['v'], np.full(len(l), rgb.shape[0]), np.full(len(l), K[0, 0])])
P = np.concatenate(P); np.save(D + '/pixels.npy', P)
k, h, b, l, lu, m, mu, ro, lo, hi, v, H, f = P.T
c, g = l - lu, m - mu
ok = np.isfinite(c) & np.isfinite(g) & (abs(c) <= .2) & (c != 0)
s = lambda i: (round(M.weighted_median(g[i] / c[i], abs(c[i])), 3), int(i.sum()), round(float(np.mean(np.sign(c[i]) == np.sign(g[i]))), 2))
print('all pixels: slope, number, same sign', s(ok))
for a, z in ((0, .002), (.002, .005), (.005, .01), (.01, .03), (.03, 1)): print('roughness', a, z, s(ok & (ro >= a) & (ro < z)))
for a, z in ((.001, .005), (.005, .01), (.01, .02), (.02, .04), (.04, .08), (.08, .2)): print('size of laser change', a, z, 'all', s(ok & (abs(c) >= a) & (abs(c) < z)), 'smooth (<.003)', s(ok & (abs(c) >= a) & (abs(c) < z) & (ro < .003)))
for q in range(5): print('fifth from the top', q, s(ok & (b == q)), 'smooth', s(ok & (b == q) & (ro < .003)))
print('front camera', s(ok & (f > 1500)), 'side', s(ok & (f < 1500)))
print('laser depth median of used pixels', np.exp(np.median(l[ok])), 'share of drawn pixels accepted', np.isfinite(m).mean())
d = l - m; e = np.isfinite(d); print('d: median', np.median(d[e]).round(4), 'quartiles', np.percentile(d[e], [5, 25, 75, 95]).round(4))
