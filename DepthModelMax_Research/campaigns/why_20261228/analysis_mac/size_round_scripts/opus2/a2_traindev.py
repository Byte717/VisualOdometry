"""No model runs: shape and size error on training photos against development photos, from the earlier reviewer's caches.

clean.npz: our seeds 0-2 on the 4,342 cached training photos and 600 development photos, photos as they are.
copy_train.npz / copy_dev.npz: the copy's seeds 0-1, one photo per training room, and development.
shape = mean |exp(e - median e) - 1|; the scorer's median scale is 1 / median(pred/true) up to the interpolation of quantiles."""
import numpy as np
from pathlib import Path

O = Path('<home>/VisualOdometry/DepthModelMax_Research/.scratch/size_20261229/opus')


def shape(q):
    q = q.astype(np.float64)
    return np.abs(np.exp(q - np.median(q, 1, keepdims=True)) - 1).mean(1)


def rooms(v, g):
    return np.mean([v[g == x].mean() for x in np.unique(g)])


def main(argc, *argv):
    d = np.load(O / 'clean.npz')
    src, grp, true = d['source'], d['group'], d['true']
    print('ours: shape | |size with camera given| ; photos of training rooms against development rooms (room means)')
    for name in ('arkit', 'arkit_dev', 'hypersim', 'hypersim_dev'):
        i = src == name
        line = '%-13s n %4d rooms %3d median true depth %.2f' % (name, i.sum(), len(np.unique(grp[i])), np.median(true[i]))
        for m in ('s0', 's1', 's2'):
            q = d[m + '_q'][i]
            sh = shape(q)
            k = np.median(q, 1) - d[m + '_df'][i]
            line += ' | %s shape %.4f (rooms %.4f) size_K %.3f' % (m, sh.mean(), rooms(sh, grp[i]), np.abs(k).mean())
        print(line)
    ct, cd = np.load(O / 'copy_train.npz'), np.load(O / 'copy_dev.npz')
    for label, f in (('train', ct), ('dev', cd)):
        z = list(f['zooms']).index(1.0)
        for name in np.unique(f['source']):
            i = f['source'] == name
            line = 'copy %-5s %-13s n %4d' % (label, name, i.sum())
            for m in ('c0', 'c1'):
                q = f[m + '_fit_q'][i, z]
                ok = np.isfinite(q).all(1)
                line += ' | %s shape %.4f size_U %.3f' % (m, shape(q[ok]).mean(), np.abs(np.median(q[ok], 1)).mean())
            print(line)
    # same photos as the copy's training sample, for ours
    ids = set(ct['id'])
    for name in ('arkit', 'hypersim'):
        i = (src == name) & np.isin(d['id'], list(ids))
        print('ours on the copy\'s training sample', name, i.sum(), ' '.join('%.4f' % shape(d[m + '_q'][i]).mean() for m in ('s0', 's1', 's2')))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
