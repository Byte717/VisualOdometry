"""Diagnosis A1/G10_x17: L613.22/23. Constant .0407 on C36, true camera, by true depth, with the source's criterion
(code/x17/after.py: per photo, median of ln(pred/truth) over the points of a band; the constant 'helps' if |med+c| < |med|)
at the source's bands and at finer and cumulative bands. Read-only on the point files.
usage: python check_constant_by_depth.py <folder with NN.npz>"""
import glob

import numpy as np

C = .0407


def main(argc: int, *argv: str) -> int:
    files = sorted(glob.glob(f'{argv[1]}/*.npz')); assert len(files) == 40
    T, E, D = [], [], []
    for f in files:
        z = np.load(f); t = z['truth_C'].astype(np.float64); e = np.log(z['C36_K'].astype(np.float64)/t); T.append(t); E.append(e); D.append(str(z['id']).split('/')[0])
    u = sorted(set(D)); A = np.array([[d == k for d in D] for k in u], float); A /= A.sum(1, keepdims=True)

    def band(lo, hi):
        med = np.array([np.median(e[(t >= lo) & (t < hi)]) if ((t >= lo) & (t < hi)).any() else np.nan for t, e in zip(T, E)])
        ok = ~np.isnan(med); helps = int((np.abs(med[ok]+C) < np.abs(med[ok])).sum()); harm = np.abs(med+C)-np.abs(med)
        de = float((A[:, ok] @ harm[ok] / A[:, ok].sum(1)).mean()) if ok.all() else float('nan')
        return int(ok.sum()), helps, de, float(np.nanmean(med))
    print('source bands (after.py), photos with points / photos helped / drives-equal mean harm |m+c|-|m| (nan if a photo lacks points) / mean of photo medians')
    for lo, hi in ((0, 8), (8, 12), (12, 18), (18, 30), (30, 1e9)): print(f'  {lo}-{hi if hi < 1e9 else "..."} m: ', band(lo, hi))
    print('1-m bands, same criterion:')
    for lo in range(3, 25): print(f'  {lo}-{lo+1} m: ', band(lo, lo+1))
    print('2-m bands:')
    for lo in range(2, 24, 2): print(f'  {lo}-{lo+2} m: ', band(lo, lo+2))
    print('cumulative: points nearer than D (photos helped of those with points) | points beyond D')
    for d in range(4, 25): print(f'  D={d}: nearer {band(0, d)[:2]} | beyond {band(d, 1e9)[:2]}')
    sh = lambda d: np.mean([np.mean(t < d) for t in T])
    print('share of measured points nearer than D, mean over photos: ' + '; '.join(f'{d} m {sh(d):.3f}' for d in (12, 13, 14, 15, 18)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
