"""Summarize metric range and camera coverage of the staged cohorts."""

import argparse
import json
from pathlib import Path

import numpy as np

from research_reset.architecture_v1.s9 import external
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.training import compat
from .analyze import OUT
from .data import Corpus, HERE, SCRATCH


def describe(sid, dataset, role, depth, normalized_fx):
    valid = np.isfinite(depth) & (depth > 0)
    z = depth[valid]
    q05, q50, q95 = np.quantile(z, [.05, .5, .95])
    return dict(id=sid, dataset=dataset, role=role, finite_pixels=int(valid.sum()), image_pixels=valid.size,
                min_m=float(z.min()), q05_m=q05, q50_m=q50, q95_m=q95, max_m=float(z.max()),
                fov_horizontal_deg=np.rad2deg(2*np.arctan(.5/normalized_fx)))


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-diagnostics', action='store_true')
    args = parser.parse_args(argv[1:])
    compat.install()
    corpus = Corpus(SCRATCH, views=1, seed=11117, expanded=True)
    extra = {row['id'] for row in json.loads((HERE/'extra_manifest.json').read_text())}
    values = []
    for role, cohort in (('dev', corpus.dev), ('fit', corpus.data)):
        for sid, f in cohort.items():
            subset = 'fit_extra' if sid in extra else role
            values.append(describe(sid, f.dataset, subset, f.depth, f.intrinsics[0, 0]))
    if args.include_diagnostics:
        for sid, row in external.scenes().items():
            rgb, depth, camera = external.load_frame(row)
            values.append(describe(sid, sid.split('_')[0], 'project_exposed', depth, camera[0]/rgb.shape[1]))
    OUT.mkdir(exist_ok=True)
    write_csv(OUT/'data_coverage.csv', values)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
