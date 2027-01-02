"""Reads strong.npz and fields_main.npz: the strong MoGe-2 descendant against ours and the copy on the same photos, by scale."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from a4_shape import blocks, plane, rel  # noqa: E402


def main(argc, *argv):
    a, b = np.load(HERE / 'fields_main.npz'), np.load(HERE / 'strong.npz')
    where = {(s, i): k for k, (s, i) in enumerate(zip(a['source'], a['id']))}
    steps = (('photo', lambda x: x), ('plane', plane), ('3x4', lambda x: blocks(x, 3, 4)), ('6x8', lambda x: blocks(x, 6, 8)),
             ('15x20', lambda x: blocks(x, 15, 20)), ('30x40', lambda x: blocks(x, 30, 40)))
    print('shape error left after giving each block its true mean; same photos for every row')
    print('%-12s %-13s %4s ' % ('model', 'set', 'n'), ' '.join('%7s' % s for s, _ in steps), '| slope of predicted on true log depth')
    for s in ('arkit_dev', 'hypersim_dev', 'arkit', 'hypersim'):
        for tokens in (1200, 3600):
            i = np.flatnonzero((b['source'] == s) & (b['tokens'] == tokens))
            if not len(i):
                continue
            j = np.array([where.get((s, x), -1) for x in b['id'][i]])
            i, j = i[j >= 0], j[j >= 0]
            gt = b['gt'][i].astype(np.float32)
            assert np.allclose(np.nan_to_num(gt), np.nan_to_num(a['gt'][j].astype(np.float32)), atol=.01)
            names = [('strong %d' % tokens, b['z'][i].astype(np.float32))]
            if tokens == 1200 or s.endswith('_dev'):
                names += [(m, a[m + '_z'][j].astype(np.float32)) for m in ('t0', 's0', 'c0')]
            if tokens == 3600:
                k = [np.flatnonzero((b['source'] == s) & (b['tokens'] == 1200) & (b['id'] == x)) for x in b['id'][i]]
                if all(len(x) for x in k):
                    names.insert(1, ('strong 1200', b['z'][np.concatenate(k)].astype(np.float32)))
            for m, z in names:
                e = z - gt
                sl = []
                for p, g in zip(z, gt):
                    ok = np.isfinite(g)
                    x, y = g[ok] - g[ok].mean(), p[ok] - p[ok].mean()
                    if x.var() > 1e-3:
                        sl.append((x * y).sum() / (x * x).sum())
                print('%-12s %-13s %4d ' % (m, s, len(i)), ' '.join('%7.4f' % rel(f(e)).mean() for _, f in steps), '| %.3f' % np.mean(sl), flush=True)
    print('\nwould an average with the strong model or its shape help?  (size from ours, shape from the strong model)')
    for s in ('arkit_dev', 'hypersim_dev'):
        i = np.flatnonzero((b['source'] == s) & (b['tokens'] == 1200))
        j = np.array([where.get((s, x), -1) for x in b['id'][i]])
        i, j = i[j >= 0], j[j >= 0]
        gt = b['gt'][i].astype(np.float32)
        own, strong = a['t0_z'][j].astype(np.float32), b['z'][i].astype(np.float32)
        raw = lambda z: np.nanmean(np.abs(np.exp((z - gt).reshape(len(gt), -1)) - 1), 1).mean()
        med = lambda z: np.nanmedian(np.where(np.isfinite(gt), z, np.nan).reshape(len(gt), -1), 1)[:, None, None]
        print('%-13s raw ours %.4f, strong %.4f, strong shape with our size %.4f, our shape with strong size %.4f' % (s, raw(own), raw(strong), raw(strong - med(strong) + med(own)), raw(own - med(own) + med(strong))))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
