"""Skeptic B04, k-series (fresh, independent of C09_x12_x14_x15_1.py and of the s*.py files here): shared loader.
Counting F of code/x12/last_checks.py part B: per set, places = the npz 'pl' field ('own'), photos equal within a set (ratio of sums), sets equal.
new = |mean of e over the five (moge2, foundationgeo, depthpro2, unidepth_v2, unik3d), camera unknown|, old = |e of depthpro2_h|.
Per set and place j: a_j = sum of new over its photos, b_j = sum of old, c_j = photo count. A draw w of places gives r = (w.a, w.b)/(w.c)."""
import hashlib

import numpy as np

NPZ = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz'
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']; SIX = [s for s in SEVEN if s != 'ETH3D']
FIVE = ['moge2', 'foundationgeo', 'depthpro2', 'unidepth_v2', 'unik3d']; OLD = 'depthpro2_h'; LOCKED = ('delivery_area', 'pipes', 'terrace')


def load():
    assert hashlib.sha256(open(NPZ, 'rb').read()).hexdigest().startswith('3a4c1fb53e95c176')
    z = np.load(NPZ); runs = [str(r) for r in z['runs']]; E = z['E']; ds = z['ds'].astype(str); pl = z['pl'].astype(str); fn = z['fn'].astype(str)
    assert not any(f.split('/')[0] in LOCKED for f in fn[ds == 'ETH3D'])
    ok = np.isfinite(E).all(1); E, ds, pl = E[ok], ds[ok], pl[ok]; col = lambda r: E[:, runs.index(r)]
    new = np.abs(np.mean([col(m) for m in FIVE], 0)); old = np.abs(col(OLD)); per = {}
    for s in SEVEN:
        k = ds == s; _, j = np.unique(pl[k], return_inverse=True); per[s] = (np.bincount(j, new[k]), np.bincount(j, old[k]), np.bincount(j).astype(float))
    return per
