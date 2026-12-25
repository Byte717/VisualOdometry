"""V8: HAMMER signed error of the published true-camera runs, with and without the two runs stored without suffix. Reads only the npz."""
import hashlib
import sys

import numpy as np


def main(argc: int, *argv: str) -> int:
    p = argv[1]; print('sha256', hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16])
    z = np.load(p); E = z['E']; runs = z['runs'].astype(str); ds = z['ds'].astype(str); pl = z['pl'].astype(str)
    print('runs', len(runs)); print(' '.join(runs))
    ok = np.isfinite(E).all(1); print('photos', len(ds), 'complete', ok.sum(), 'HAMMER', (ds == 'HAMMER').sum(), 'HAMMER complete', ((ds == 'HAMMER') & ok).sum())
    plain = [r for r in runs if not r.endswith('_withK')]; withK = [r for r in runs if r.endswith('_withK')]
    print('no suffix', len(plain), plain); print('without twin:', [r for r in plain if r+'_withK' not in runs]); print('withK without plain twin:', [r for r in withK if r[:-6] not in runs])
    for label, rows in (('complete photos (as read_public)', ok), ('all photos, nan-skipping', np.ones(len(ds), bool))):
        h = (ds == 'HAMMER') & rows; places = np.unique(pl[h]); print(f'\n== {label}: {h.sum()} HAMMER photos, {len(places)} places: {list(places)}')
        res = {}
        for j, r in enumerate(runs):
            v = E[h, j]; pe = np.nanmean([np.nanmean(v[pl[h] == u]) for u in places]); ph = np.nanmean(v); res[r] = (pe, ph, np.isfinite(v).sum())
        for name, sel in (('selector _withK', withK), ('paper set = _withK + metric3d_v2 + metricanything_depthmap', withK+['metric3d_v2', 'metricanything_depthmap'])):
            a = np.array([res[r][0] for r in sel]); b = np.array([res[r][1] for r in sel])
            print(f'{name}: n={len(sel)}, too far {(a > 0).sum()} (places equal) / {(b > 0).sum()} (photos equal); places-equal min {a.min():+.3f} median {np.median(a):+.3f}; photos-equal min {b.min():+.3f} median {np.median(b):+.3f}')
        for r in sorted(withK+['metric3d_v2', 'metricanything_depthmap', 'metricanything', 'metricanything_pointmap', 'moge2'] if 'moge2' in runs else withK+['metric3d_v2', 'metricanything_depthmap'], key=lambda r: res[r][0] if r in res else 9):
            if r in res: print(f'   {r:36s} places-equal {res[r][0]:+.3f} photos-equal {res[r][1]:+.3f} n={res[r][2]}')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
