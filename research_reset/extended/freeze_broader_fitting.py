"""Freeze pre-existing real fitting groups and describe their measured depth support."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s12.data import read_rows
from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.common import v6_locked
from research_reset.prep.net import sha256_file
from .distribution_queue import verify_source
from .freeze_architecture_fitting import HERE, verified_record


GROUPS = {'ARKitScenes': 65, 'Argoverse2': 65, 'AV2Side': 12, 'Taskonomy': 16}


def describe(record):
    with np.load(record['path'], allow_pickle=False) as arrays:
        depth, camera = arrays['z'], arrays['intrinsics']
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any() or not np.isfinite(camera).all() or min(camera[0, 0], camera[1, 1]) <= 0:
        raise ValueError(f'Invalid measured calibration or empty reference: {record["id"]}')
    near, middle, far = np.quantile(depth[valid], (.05, .50, .95))
    fx, fy, cx, cy = camera[0, 0], camera[1, 1], camera[0, 2], camera[1, 2]
    hfov = np.rad2deg(np.arctan2(cx, fx) + np.arctan2(1-cx, fx))
    vfov = np.rad2deg(np.arctan2(cy, fy) + np.arctan2(1-cy, fy))
    return dict(id=record['id'], stream=record['stream'], family=record['family'], group=record['group'],
                role=record['role'], p05_m=float(near), median_m=float(middle), p95_m=float(far),
                positive_pixels=int(valid.sum()), total_pixels=valid.size, hfov_deg=float(hfov), vfov_deg=float(vfov),
                x_pairs=int((valid[:, :-1] & valid[:, 1:]).sum()),
                y_pairs=int((valid[:-1] & valid[1:]).sum()))


def collect(prior):
    known = {(r['family'], r['group']): r for r in prior['records']}
    fit = defaultdict(list)
    development = {}
    for row, root in read_rows('R158'):
        group = row['dataset'], row['scene']
        if v6_locked(row['dataset'], row['scene'], row['info'].get('video')):
            raise ValueError(f'Locked row unexpectedly present in S12 R158 roles: {row["id"]}')
        if row['role'] == 'train':
            fit[group].append((row, root))
        elif row['role'] == 'dev':
            development[group] = row, root
        else:
            raise ValueError('Unexpected role in the existing fitting universe')
    if set(development) != {k for k,r in known.items() if r['role'] == 'dev'} or fit.keys() & development.keys():
        raise ValueError('Development groups differ from E026 or overlap fitting')
    expected_fit = {k for k,r in known.items() if r['role'] == 'train'}
    if not expected_fit <= fit.keys():
        raise ValueError('E026 fit groups missing in the broader original R158 fitting set')

    chosen = list(development.values())
    for group, options in sorted(fit.items()):
        if len({row['stream'] for row, _ in options}) != 1:
            raise ValueError(f'Physical fitting group appears in multiple streams: {group}')
        if group in known:
            row, root = next(pair for pair in options if pair[0]['id'] == known[group]['id'])
        else:
            row, root = min(options, key=lambda pair: pair[0]['id'])
        chosen.append((row, root))
    if len({r['id'] for r,_ in chosen}) != len(chosen) or len({r['rgb_sha256'] for r,_ in chosen}) != len(chosen):
        raise ValueError('Duplicate sample identity or exact RGB in the broader corpus')
    if Counter(row['stream'] for row,_ in chosen if row['role'] == 'train') != GROUPS:
        raise ValueError('Unexpected stream counts in the broader corpus')
    records = []
    for row, root in chosen:
        record = verified_record(row, root)
        key = record['family'], record['group']
        if key in known and record != known[key]:
            raise ValueError(f'Previously frozen sample changed: {record["id"]}')
        records.append(dict(record, stream=row['stream'], rgb_sha256=row['rgb_sha256']))
    return records


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E055'
    if (out/'inputs.json').exists():
        raise FileExistsError('E055 inputs already frozen')
    prior_path = HERE/'experiments'/'E026'/'inputs.json'
    records = collect(json.loads(prior_path.read_text()))
    stats = [describe(record) for record in records]
    write_csv(out/'coverage.csv', stats)
    save(out/'inputs.json', dict(status='frozen_broader_fit', code_identity=code_identity(),
                                source_sha256=sha256_file(args.snapshot), prior_sha256=sha256_file(prior_path),
                                fitting_groups=GROUPS, development_groups=8, model_outputs=0, records=records))
    print(f'E055 froze {len(records)-8} original fit groups and eight unchanged development groups', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
