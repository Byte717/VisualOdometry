"""Measure whether adjacent normal evidence composes into useful longer ratios."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s12.analysis.diagnostics import masked_jumps
from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file
from .distribution_queue import verify_source
from .orthogonal_depth import registered_cache
from .reconstruct import JUMP, positive
from .replay import within
from .surface_decoder import HERE, SCRATCH
from .train_natural_depth import cached_tensor, frame_arrays, frozen_frames


STRIDES = (1, 4, 16, 32, 64)


def interval_sum(x, size, axis):
    if axis == 0:
        return interval_sum(x.T, size, 1).T
    prefix = np.pad(np.cumsum(x, axis=1, dtype=np.float64), ((0, 0), (1, 0)))
    return prefix[:, size:] - prefix[:, :-size]


def measure_paths(gt, anchor, diffs, known, case):
    gt_support = positive(gt)
    valid = gt_support & positive(anchor) & ~within(masked_jumps(gt, gt_support) > JUMP, 2)
    log_gt = np.log(np.where(gt_support, gt, 1)).astype(np.float64)
    log_anchor = np.log(np.where(positive(anchor), anchor, 1)).astype(np.float64)
    reports, loops = [], []
    for size in STRIDES:
        paths = []
        for direction, axis, src, support in (
                ('horizontal', 1, np.s_[:, :-1, 0], valid[:, :-1] & valid[:, 1:]),
                ('vertical', 0, np.s_[:-1, :, 1], valid[:-1] & valid[1:])):
            truth = np.diff(log_gt, axis=axis)
            eligible_edges = support & (abs(truth) <= .04)
            eligible = interval_sum(eligible_edges, size, axis) == size
            present = interval_sum(eligible_edges & known[src], size, axis) == size
            measured = interval_sum(truth, size, axis)
            total_normal = interval_sum(diffs[src], size, axis)
            total_anchor = interval_sum(np.diff(log_anchor, axis=axis), size, axis)
            n = int(present.sum())
            reports.append(dict(case, axis=direction, stride=size, paths=n, eligible_paths=int(eligible.sum()),
                                coverage=n/int(eligible.sum()) if eligible.any() else 0.,
                                normal_mae=float(np.abs(total_normal[present]-measured[present]).mean()) if n else None,
                                anchor_mae=float(np.abs(total_anchor[present]-measured[present]).mean()) if n else None))
            paths.append((total_normal, total_anchor, present))
        (nx, bx, mx), (ny, by, my) = paths
        square = mx[:-size] & mx[size:] & my[:, :-size] & my[:, size:]
        curl = np.abs(nx[:-size] + ny[:, size:] - nx[size:] - ny[:, :-size])[square]
        base = np.abs(bx[:-size] + by[:, size:] - bx[size:] - by[:, :-size])[square]
        loops.append(dict(case, stride=size, loops=len(curl),
                          normal_mean_absolute=float(curl.mean()) if len(curl) else None,
                          normal_p95_absolute=float(np.quantile(curl, .95)) if len(curl) else None,
                          anchor_max_absolute=float(base.max()) if len(base) else None))
    return reports, loops


def screen(rows):
    outcomes = []
    for stride in (16, 32):
        for axis in ('horizontal', 'vertical'):
            checks = [r for r in rows if r['stride'] == stride and r['axis'] == axis]
            differences = [r['normal_mae']-r['anchor_mae'] for r in checks if r['paths']]
            delta = float(np.mean(differences)) if differences else None
            wins = sum(d < 0 for d in differences)
            passed = len(differences) == 4 and min(r['coverage'] for r in checks) >= .90 and wins >= 3 and delta < 0
            outcomes.append(dict(stride=stride, axis=axis, wins=wins, delta=delta, passed=bool(passed)))
    return dict(passed=all(r['passed'] for r in outcomes), comparisons=outcomes)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E056'
    if (out/'done.json').exists():
        raise FileExistsError('E056 already completed')
    parent = HERE/'experiments'/'E053'/'done.json'
    receipt = json.loads(parent.read_text())
    if receipt['rows'] != 64 or (HERE/'logs'/'E053.exit').read_text().strip() != '0':
        raise ValueError('E056 requires the complete E053 cache')
    records = [r for r in frozen_frames() if r['role'] == 'dev' and r['family'] == 'ARKitScenes']
    cache, identity, _ = registered_cache(records)
    rows, curls = [], []
    for record in records:
        path = SCRATCH/f'{record["id"]}.pt'
        if sha256_file(path) != receipt['cache_sha256'][record['id']]:
            raise ValueError(f'Changed E053 normal relations: {path}')
        normal = torch.load(path, weights_only=True, map_location='cpu')
        _, gt, _ = frame_arrays(record)
        anchor = cached_tensor(cache/f'adapted_{record["id"]}.pt', record, identity)['baseline'].numpy()
        observations, loops = measure_paths(gt, anchor, normal['normal_diffs'].numpy(),
                                            normal['normal_valid'].numpy(),
                                            dict(id=record['id'], group=record['group'], regime='U', tokens=1200))
        rows.extend(observations)
        curls.extend(loops)
    decision = screen(rows)
    write_csv(out/'paths.csv', rows)
    write_csv(out/'loops.csv', curls)
    save(out/'done.json', dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                              parent_sha256=sha256_file(parent), observations=len(rows), fit=False, **decision))
    print(f'E056: {len(rows)} path observations; multiscale normal gate={decision["passed"]}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
