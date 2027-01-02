"""Reads fields_main.npz.  Is any of the shape error systematic, so that something fitted once on training photos removes it from
development photos?  (a) one contrast factor on log depth, (b) one mean error map, (c) tilt.  Fitted per model on training photos,
rooms equal, the two sources equal; applied unchanged to development."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from a4_shape import rel  # noqa: E402


def main(argc, *argv):
    d = np.load(HERE / 'fields_main.npz')
    src, gt = d['source'], d['gt'].astype(np.float32)
    n, h, w = gt.shape
    v, u = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing='ij')
    fit = {s: src == s for s in ('arkit', 'hypersim')}
    dev = {s: src == s for s in ('arkit_dev', 'hypersim_dev')}
    ks = np.arange(.9, 1.41, .05)
    for m in ('s0', 's1', 's2', 't0', 't1', 'c0', 'c1'):
        z = d[m + '_z'].astype(np.float32)
        p = np.where(np.isfinite(gt), z, np.nan)
        p = p - np.nanmedian(p.reshape(n, -1), 1)[:, None, None]
        g = gt - np.nanmedian(gt.reshape(n, -1), 1)[:, None, None]
        curve = {s: np.array([rel(k * p[i] - g[i]).mean() for k in ks]) for s, i in {**fit, **dev}.items()}
        k = ks[int(np.argmin(curve['arkit'] + curve['hypersim']))]
        kd = ks[int(np.argmin(curve['arkit_dev'] + curve['hypersim_dev']))]
        at = lambda s, k: curve[s][int(np.argmin(np.abs(ks - k)))]
        e = p - g
        maps = [np.nan_to_num(np.nanmean(e[i], 0)) for i in fit.values()]
        mean_map = (maps[0] + maps[1]) / 2
        base = [rel(e[i]).mean() for i in dev.values()]
        mapped = [rel(e[i] - mean_map).mean() for i in dev.values()]
        tilt = []
        A = np.stack([np.ones(h * w), u.ravel(), v.ravel()], -1)
        for i in np.flatnonzero(dev['arkit_dev'] | dev['hypersim_dev']):
            y = e[i].ravel()
            ok = np.isfinite(y)
            tilt.append(np.linalg.lstsq(A[ok], y[ok], rcond=None)[0][1:])
        tilt = np.array(tilt)
        print('%s dev shape %.4f %.4f | contrast x%.2f from training: %.4f %.4f (best on dev itself x%.2f) | minus mean training map: %.4f %.4f | tilt u mean %+.3f sd %.3f, v mean %+.3f sd %.3f' % (
            m, *base, k, at('arkit_dev', k), at('hypersim_dev', k), kd, *mapped, tilt[:, 0].mean(), tilt[:, 0].std(), tilt[:, 1].mean(), tilt[:, 1].std()), flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
