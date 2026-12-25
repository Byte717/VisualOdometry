"""Written by the agent of the blind recount (D144). Two differences between our older runs and the published ones, each taken alone on the SAME uncut photos: the rule of the score, and the number of tokens (size of the input inside the network). MoGe-2 only. From stored records of the V5 campaign (D001, D004). ETH3D lines are skipped unread (they mix in locked scenes)."""
import collections
import csv
import os

import numpy as np

B = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))+'/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/'


def read(p):
    L = open(p); head = next(L); return list(csv.DictReader([head]+[x for x in L if not x.startswith('eth3d,')]))


def f(x): x = np.array(x, float); return f'n {len(x)} mean {x.mean():+.4f} median |.| {np.median(np.abs(x)):.4f} max |.| {np.abs(x).max():.4f}'


def main(argc: int, *argv: str) -> int:
    a = read(B+'D001_main/per_image.csv'); b = read(B+'D004_tokens_per_image.csv')
    print('scoring rule: median of ln(d/g) minus ln(median d / median g), same map')
    for m in ('A.vitl', 'A.vitb'):
        for d in ('nyu', 'kitti', 'diode_indoor', 'diode_outdoor'):
            for c in ('unknown', 'known'):
                q = [r for r in a if r['model'] == m and r['domain'] == d and r['cam'] == c]
                if q: print(' ', m, d, c, f([float(r['log_ratio_median_px'])-float(r['log_scale']) for r in q]))
    print('token number: signed error at 3600 minus at 1800, same whole photo at short side 384', collections.Counter((r['tokens'], r['cam'], r['domain']) for r in b if r['model'] == 'A.vitl' and r['domain'] == 'kitti'))
    k = {(r['model'], r['domain'], r['index'], r['cam'], r['tokens']): float(r['log_scale']) for r in b}
    for m in ('A.vitl', 'A.vitb'):
        for d in ('nyu', 'kitti', 'diode_indoor', 'diode_outdoor'):
            for c in ('unknown', 'known'):
                x = [k[q[:4]+('3600',)]-v for q, v in k.items() if q[0] == m and q[1] == d and q[3] == c and q[4] == '1800' and q[:4]+('3600',) in k]
                if x: print(' ', m, d, c, f(x))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
