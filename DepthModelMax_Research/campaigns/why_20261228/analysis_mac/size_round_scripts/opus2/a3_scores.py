"""Records only: raw, shape and size on every set for our runs, the copy and the released models; and, for the sets whose size
error is stored unsigned, the sign that fits each photo's raw error (small shape error, so the two signs separate)."""
import csv
import json
from pathlib import Path

import numpy as np

R = Path('<home>/VisualOdometry/DepthModelMax_Research/campaigns')
OV = R / 'overnight_20261229/rtx4080/experiments'
ORIG = R / 'depthpro75_20261227/experiments'
SETS = ('arkit_dev', 'hypersim_dev', 'nyu', 'ibims', 'diode_in')
RUNS = {'ours s0': 'detail12_moge5_blur_all__long', 'ours s1': 'detail12_moge5_blur_all_s1__long', 'ours s2': 'detail12_moge5_blur_all_s2__long',
        'ours s3': 'detail12_moge5_blur_all_s3__long', 'still s0': 'detail12_moge5_blur_all_still__long', 'still s1': 'detail12_moge5_blur_all_still_s1__long',
        'copy s0': 'moge_s_blur_all__long', 'copy s1': 'moge_s_blur_all_s1__long', 'copy s2': 'moge_s_blur_all_s2__long',
        'copyfit s0': 'reference_fit_blur_all__long', 'copyfit s1': 'reference_fit_blur_all_s1__long', 'copyfit s2': 'reference_fit_blur_all_s2__long'}


def table(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {r['id']: {k: float(r[k]) for k in ('absrel', 'absrel_si', 'size')} for r in rows}


def signed(r):
    """+size or -size, whichever predicts the raw error better for a shape residual that is Laplace with this mean size."""
    s, b = r['size'], max(r['absrel_si'], 1e-3)
    e = np.array([np.log(2 * p) if p < .5 else -np.log(2 * (1 - p)) for p in (np.arange(400) + .5) / 400]) * b
    up, down = np.abs(np.exp(e + s) - 1).mean(), np.abs(np.exp(e - s) - 1).mean()
    return s if abs(up - r['absrel']) < abs(down - r['absrel']) else -s


def main(argc, *argv):
    print('shape (absrel after one scale per photo)')
    print('%-14s' % 'run', ' '.join('%12s' % s for s in SETS))
    all_ = {}
    for name, run in RUNS.items():
        all_[name] = {s: table(OV / run / ('per_image_%s_U.csv' % s)) for s in SETS}
    for size in ('vits', 'vitb', 'vitl'):
        all_['released ' + size] = {s: table(ORIG / ('ORIG_moge2_%s_U' % size) / ('per_image_%s.csv' % s)) for s in SETS}
    for name, t in all_.items():
        print('%-14s' % name, ' '.join('%12.4f' % np.mean([r['absrel_si'] for r in t[s].values()]) for s in SETS))
    print('\nraw / signed size (sign inferred) / unsigned size')
    for name, t in all_.items():
        print('%-14s' % name, ' '.join('%6.3f %+.3f %.3f' % (np.mean([r['absrel'] for r in t[s].values()]), np.mean([signed(r) for r in t[s].values()]), np.mean([r['size'] for r in t[s].values()])) for s in SETS))
    # how the shape gap to released ViT-S is spread over photos, and its correlation with ours
    print('\nper photo, ours s0 against released ViT-S: share of photos ours worse, correlation of shape error, gap carried by the worst tenth of gaps')
    for s in SETS:
        a, b = all_['ours s0'][s], all_['released vits'][s]
        ids = [i for i in a if i in b]
        x, y = np.array([a[i]['absrel_si'] for i in ids]), np.array([b[i]['absrel_si'] for i in ids])
        g = np.sort(x - y)[::-1]
        print(s, len(ids), 'worse on %.0f %%' % (100 * (x > y).mean()), 'corr %.2f' % np.corrcoef(x, y)[0, 1], 'gap %.4f, worst tenth carries %.0f %%' % (g.mean(), 100 * g[:len(g) // 10].sum() / g.sum()), 'median ratio %.2f' % np.median(x / y))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
