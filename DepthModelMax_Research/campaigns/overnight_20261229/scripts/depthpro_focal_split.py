"""How much of the Depth Pro copies' gap to the MoGe-2 copy is the focal estimate, and how much is shape?  (audit test 2; existing files only)

    python depthpro_focal_split.py EXPERIMENTS_FOLDER [--out FILE]

Per photo (paired by id) from the per-image tables of the 8,000-step first-round runs (seed 0, one run each):
    focal cost   = raw AbsRel with the camera guessed (U) minus with the camera given (K)       [what an oracle focal removes]
    shape gap    = scale-aligned AbsRel of the Depth Pro copy minus the MoGe-2 copy's           [no focal or scale error can enter]
    K gap        = raw AbsRel, camera given, copy minus MoGe-2 copy                              [what is left with an oracle focal]
    U gap        = the same with the camera guessed
Intervals: 2,000 resamples of scenes (the `group` column), 95 %.  Positive gaps mean the Depth Pro copy is worse.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

COPIES = ('depthpro_s__long', 'depthpro_s_nofov__long', 'depthpro_s_one__long')
REFERENCE = 'moge_s__long'
SETS = ('arkit_dev', 'hypersim_dev', 'nyu')                       # nyu is a diagnostic set (exposed), listed apart


def table(folder: Path, run: str, split: str, protocol: str) -> dict:
    with (folder / run / ('per_image_%s_%s.csv' % (split, protocol))).open() as f:
        return {r['id']: r for r in csv.DictReader(f)}


def interval(values: np.ndarray, groups: np.ndarray, draws: int = 2000, seed: int = 0) -> list:
    names = np.unique(groups)
    sums = np.array([values[groups == g].sum() for g in names])
    counts = np.array([(groups == g).sum() for g in names])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(names), size=(draws, len(names)))
    boot = sums[picks].sum(1) / counts[picks].sum(1)
    return [float(values.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('folder')
    ap.add_argument('--out', default='')
    a = ap.parse_args(argv[1:])
    folder = Path(a.folder)
    out = {}
    for split in SETS:
        ref = {p: table(folder, REFERENCE, split, p) for p in 'UK'}
        for run in COPIES:
            tab = {p: table(folder, run, split, p) for p in 'UK'}
            ids = sorted(set(tab['U']) & set(tab['K']) & set(ref['U']) & set(ref['K']))
            groups = np.array([tab['U'][i]['group'] for i in ids])
            v = lambda t, p, k: np.array([float(t[p][i][k]) for i in ids])
            row = {'photos': len(ids), 'scenes': int(len(np.unique(groups))),
                   'raw_U': float(v(tab, 'U', 'absrel').mean()), 'raw_K': float(v(tab, 'K', 'absrel').mean()),
                   'moge_raw_U': float(v(ref, 'U', 'absrel').mean()), 'moge_raw_K': float(v(ref, 'K', 'absrel').mean()),
                   'focal_cost_[mean,lo,hi]': interval(v(tab, 'U', 'absrel') - v(tab, 'K', 'absrel'), groups),
                   'U_gap_[mean,lo,hi]': interval(v(tab, 'U', 'absrel') - v(ref, 'U', 'absrel'), groups),
                   'K_gap_[mean,lo,hi]': interval(v(tab, 'K', 'absrel') - v(ref, 'K', 'absrel'), groups),
                   'shape_gap_[mean,lo,hi]': interval(v(tab, 'U', 'absrel_si') - v(ref, 'U', 'absrel_si'), groups),
                   'moge_focal_cost_[mean,lo,hi]': interval(v(ref, 'U', 'absrel') - v(ref, 'K', 'absrel'), groups)}
            row['share_of_U_gap_removed_by_oracle_focal'] = (row['U_gap_[mean,lo,hi]'][0] - row['K_gap_[mean,lo,hi]'][0]) / row['U_gap_[mean,lo,hi]'][0]
            out['%s/%s' % (split, run)] = row
    for key, r in out.items():
        f = lambda name: '%+.3f [%+.3f, %+.3f]' % tuple(r[name])
        print('%-34s n=%3d scenes=%3d  raw U %.3f K %.3f | focal cost %s | gap to MoGe: U %s, K %s | shape %s | removed by oracle focal %.0f %%'
              % (key, r['photos'], r['scenes'], r['raw_U'], r['raw_K'], f('focal_cost_[mean,lo,hi]'), f('U_gap_[mean,lo,hi]'),
                 f('K_gap_[mean,lo,hi]'), f('shape_gap_[mean,lo,hi]'), 100 * r['share_of_U_gap_removed_by_oracle_focal']))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
