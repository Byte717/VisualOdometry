"""Synthetic check of x6_truth.change(): a floor 1.2 m below the lens plus a back wall; the cloud as filed vs the cloud lifted by 46 mm. Expected ln ratio on floor cells = ln((1.2-.046)/1.2) = -.039."""
import sys
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code')
import numpy as np, x6_truth as T
g = np.random.default_rng(0)
f = 600.; r = T.photo_row(f); r['set'] = 'wanderland'
n = 400000
# floor y = 1.2 (down), z from .5 to 6, x from -4 to 4 ; wall z = 6
fl = np.c_[g.uniform(-4, 4, n), np.full(n, 1.2), g.uniform(.5, 6, n)]
wl = np.c_[g.uniform(-4, 4, n//2), g.uniform(-2, 1.2, n//2), np.full(n//2, 6.)]
P = np.r_[fl, wl].astype(np.float32)
bad = np.zeros(len(P), bool)
G0 = T.cells(P, bad, r)[0]
e0 = T.change(P, r, G0)
Ps = P.copy(); Ps[:, 1] -= .046          # lifted cloud
Gs = T.cells(Ps, bad, r)[0]
es = T.change(P, r, Gs)
floor = np.isfinite(G0[0]) & (np.abs(G0[0] - 6) > .05)
print('same cloud: median change', np.nanmedian(e0), 'abs max', np.nanmax(np.abs(e0)), 'cells', np.isfinite(e0).sum())
fs = np.isfinite(Gs[0]) & (Gs[0] < 5.9)
print('lifted 46 mm: median on floor cells', np.nanmedian(es[fs]), 'expected', np.log((1.2-.046)/1.2), 'photo median', np.nanmedian(es))
