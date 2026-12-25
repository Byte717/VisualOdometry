"""V8 data check of (1): does a run carry the focal-guess component? D = mean over the 19 twin pairs of (plain - withK), the part of the error that the camera guess adds.
Within each set the errors are centred; slope of a run's error on D (pooled over sets, photos equal). Plain runs should load on D, true-camera runs much less. Also the 23-run set of the paper on HAMMER."""
import sys

import numpy as np


def main(argc: int, *argv: str) -> int:
    z = np.load(argv[1]); E = z['E']; runs = list(z['runs'].astype(str)); ds = z['ds'].astype(str); pl = z['pl'].astype(str)
    twin = [r for r in runs if not r.endswith('_withK') and r+'_withK' in runs]; print(len(twin), 'twin pairs')
    col = lambda r: E[:, runs.index(r)]
    D = np.mean([col(r)-col(r+'_withK') for r in twin], 0)
    def c(x):
        y = x.copy()
        for s in np.unique(ds): y[ds == s] -= y[ds == s].mean()
        return y
    Dc = c(D)
    slope = {r: float(c(col(r)) @ Dc/(Dc @ Dc)) for r in runs}
    pu = [slope[r] for r in twin]; pk = [slope[r+'_withK'] for r in twin]
    print(f'slope on D: plain twins median {np.median(pu):+.2f} [{min(pu):+.2f}, {max(pu):+.2f}]; withK twins median {np.median(pk):+.2f} [{min(pk):+.2f}, {max(pk):+.2f}]')
    for r in ('metric3d_v2', 'metricanything_depthmap', 'metricanything_pointmap', 'metricanything_pointmap_withK', 'metric3d_v2_vitg_withK', 'metric3d_v2_vits_withK', 'da3_metric_withK', 'depthvlm_withK'): print(f'   {r:32s} {slope[r]:+.2f}')
    h = ds == 'HAMMER'; places = np.unique(pl[h])
    pe = {r: np.mean([col(r)[h & (pl == u)].mean() for u in places]) for r in runs}; ph = {r: col(r)[h].mean() for r in runs}
    paper = ['moge2_withK']+[r+'_withK' for r in twin if r != 'moge2']+['metric3d_v2', 'da3_metric_withK', 'depthvlm_withK', 'metricanything_depthmap']
    a = np.array([pe[r] for r in paper]); b = np.array([ph[r] for r in paper])
    print(f'paper set n={len(paper)}: too far {(a > 0).sum()} (places equal), {(b > 0).sum()} (photos equal); places equal: min {a.min():+.3f}, smallest positive {a[a > 0].min():+.3f}, median {np.median(a):+.3f}; photos equal: min {b.min():+.3f}, median {np.median(b):+.3f}')
    print('per place, metricanything_depthmap:', ' '.join(f'{u} {col("metricanything_depthmap")[h & (pl == u)].mean():+.3f}' for u in places))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
